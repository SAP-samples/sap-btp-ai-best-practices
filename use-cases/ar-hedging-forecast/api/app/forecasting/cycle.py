"""The whole forecast of one cycle, without database: A + F(B + C) + U per currency and month.

``compute_cycle`` takes the tables of ``CycleInputs`` and a SAP-RPT-1 function and returns a ``CycleResult``
with the forecast, its standard deviation and every intermediate table. Reading the tables, calibrating the
ranges on past forecasts and storing the result are the job of ``engine``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .cash_uncertainty import F_SD_COLUMNS, propagate_f_uncertainty
from .invoice_uncertainty import INV_SD_COLUMNS, propagate_invoice_uncertainty
from .config import ForecastConfig
from .cutoffs import CutoffPlan
from .layer_a import predict_layer_a_cycle
from .layer_b import layer_b_to_invoice_cohorts, predict_layer_b_cycle
from .layer_b_panel import build_snapshot_panel_and_billing
from .layer_c import LayerCResult, compute_layer_c_cycle
from .model_f import billed_to_cut_eur, combine_cohorts, invoices_to_cash, predict_curve_at_cut
from .segments import segment_currencies, segment_rows
from .uncertainty import combine_total_sd, compute_invoice_variance_shares, compute_variance_shares
from .unlinked import estimate_unlinked_cash, estimate_unlinked_eur_sd
from .volume_uncertainty import (
    build_layer_b_line_sd,
    c0_uncertainty_by_org,
    plan_active_keys,
    plan_billing_uncertainty_by_org,
)

RptFunction = Callable[[pd.DataFrame, pd.DataFrame, Sequence[str], str], pd.DataFrame]
Progress = Callable[[str, int], None]


@dataclass
class CycleInputs:
    """Tables of one company code.

    Attributes:
        roots: ``ARCF_DP_INVOICE``.
        events: ``ARCF_DP_PAYMENT_EVENT``.
        credits: ``ARCF_DP_CREDIT_ALLOCATION``.
        open_snapshots: ``ARCF_DP_OPEN_ORDER_SNAPSHOT``.
        invoice_order_links: ``ARCF_DP_INVOICE_ORDER_LINK``.
        demand_plan: ``ARCF_DP_DEMAND_PLAN`` of the plan version.
        bank_actuals: ``ARCF_DP_BANK_ACTUALS_MONTHLY``.
        customer_terms: ``ARCF_DP_CUSTOMER_TERMS``.
        payment_terms: ``ARCF_DP_PAYMENT_TERMS``.
    """

    roots: pd.DataFrame
    events: pd.DataFrame
    credits: pd.DataFrame
    open_snapshots: pd.DataFrame
    invoice_order_links: pd.DataFrame
    demand_plan: pd.DataFrame
    bank_actuals: pd.DataFrame
    customer_terms: pd.DataFrame
    payment_terms: pd.DataFrame


@dataclass
class CycleResult:
    """Forecast of one cycle and the tables behind it.

    Attributes:
        lines: one row per month ahead and currency: A_DC, B_DC, C_DC, U_DC, TOTAL_DC, TOTAL_EUR, FX,
            INVOICES_DC, the deviations SD_* and IND_SD, and the variance shares; for the invoice postings
            also INV_IND_SD (deviation in document currency) and INV_SHARES (variance shares).
        segments: one row per month ahead and total (``segments.SEGMENT_COLUMNS``).
        layer_a: cash of the open invoices per currency and month.
        drilldown: largest open accounts.
        panel, payer_weights, open_items, cycle_billing: layer B inputs.
        b_preds, b_cohorts: layer B predictions per line and per payer.
        layer_c: layer C and its tables.
        cohorts, payer_map, curve, cash: model F inputs and outputs.
        f_sd: deviation of the future cash.
        inv_sd: deviation of the AI invoice postings (``invoice_uncertainty.INV_SD_COLUMNS``).
        unlinked: {currency: (mean, deviation)}.
        warnings: plain messages for the audit trail.
    """

    lines: pd.DataFrame
    segments: pd.DataFrame
    layer_a: pd.DataFrame
    drilldown: List[Dict[str, Any]]
    panel: pd.DataFrame
    payer_weights: pd.DataFrame
    open_items: pd.DataFrame
    cycle_billing: pd.DataFrame
    b_preds: pd.DataFrame
    b_cohorts: pd.DataFrame
    layer_c: LayerCResult
    cohorts: pd.DataFrame
    payer_map: Dict[Tuple[str, str, pd.Period], str]
    curve: pd.DataFrame
    cash: pd.DataFrame
    f_sd: pd.DataFrame
    inv_sd: pd.DataFrame
    unlinked: Dict[str, Tuple[float, float]]
    warnings: List[str] = field(default_factory=list)


def compute_cycle(
    inputs: CycleInputs,
    plan: CutoffPlan,
    *,
    origin_cycle: str,
    variant: str,
    config: ForecastConfig,
    rpt_regress_fn: RptFunction,
    fx_rate: Callable[[str], float],
    currencies: Sequence[str],
    hedged: Sequence[str],
    with_unlinked: bool = True,
    progress: Optional[Progress] = None,
) -> CycleResult:
    """Compute the forecast of one cycle.

    Args:
        inputs: tables of the company code.
        plan: cut-offs.
        origin_cycle: cycle month ``YYYY-MM``.
        variant: ``PLAN_ORG`` or ``C0``.
        config: forecasting configuration.
        rpt_regress_fn: SAP-RPT-1 regression.
        fx_rate: EUR per unit of a currency in the cycle month.
        currencies: currencies the application shows, in their order.
        hedged: hedged currencies.
        with_unlinked: add the unlinked bank receipts.
        progress: called with a message and a percentage.

    Returns:
        The forecast.
    """
    report = progress or (lambda message, percent: None)
    month, cutoff = pd.Period(origin_cycle, "M"), plan.cutoff
    cash_horizons = [h for h in config.cash_horizons if h <= plan.max_horizon]
    billing_horizons = [k for k in config.billing_horizons_cut if k <= plan.max_horizon]

    report("2/6 Predicting Layer A (Open Invoices) via SAP-RPT-1.6", 25)
    layer_a, drilldown = predict_layer_a_cycle(
        inputs.roots, inputs.events, inputs.credits, plan.cutoff_map, origin_cycle,
        config=config, rpt_regress_fn=rpt_regress_fn, horizons=cash_horizons,
    )
    report("3/6 Predicting Layer B (Open Sales Orders) via SAP-RPT-1.6", 45)
    panel, payer_weights, open_items, cycle_billing = build_snapshot_panel_and_billing(
        inputs.open_snapshots, inputs.roots, inputs.invoice_order_links, inputs.events, plan.cutoff_map,
        horizons=billing_horizons, min_payer_eur=config.layer_b_min_payer_eur, as_of_lag_days=config.as_of_lag_days,
    )
    b_preds = predict_layer_b_cycle(panel, cutoff, horizons=billing_horizons, config=config, rpt_regress_fn=rpt_regress_fn)
    b_cohorts = layer_b_to_invoice_cohorts(b_preds, payer_weights)

    report("4/6 Computing Layer C, Model F cash curves, & Unlinked receipts U", 68)
    layer_c = compute_layer_c_cycle(
        variant=variant, cycle_month=origin_cycle, cutoff=cutoff, horizons=billing_horizons, cycle_billing=cycle_billing,
        demand_plan=inputs.demand_plan, invoices=inputs.roots, events=inputs.events, b_preds=b_preds,
        payer_weights=payer_weights, open_items=open_items, plan_version=config.demand_plan_version,
        alpha_weight=config.layer_c_alpha_weight, default_w=config.layer_c_alpha_weight_default,
        window_cycles=config.layer_c_window_cycles,
    )
    billed = billed_to_cut_eur(inputs.roots, cutoff)
    cohorts, payer_map = combine_cohorts(b_cohorts, layer_c.c_rows, cutoff, billed, config.cohort_min_payer_eur)
    curve = predict_curve_at_cut(
        inputs.roots, inputs.events, cohorts, cutoff, knb1=inputs.customer_terms, t052=inputs.payment_terms,
        config=config, rpt_regress_fn=rpt_regress_fn,
    )
    cash = invoices_to_cash(cohorts, curve)

    present = set(layer_a["CCY"]) | set(b_cohorts["WAERS"]) | set(inputs.roots["WAERS"].astype(str).str.upper())
    ccys = [c for c in currencies if c in present] or list(currencies)
    fx = {c: float(fx_rate(c)) for c in ccys}
    u_args = dict(origin_cycle=origin_cycle, cutoff=cutoff, window_months=config.unlinked_window_months)
    unlinked = {c: (0.0, 0.0) for c in ccys}
    if with_unlinked:
        unlinked = estimate_unlinked_cash(inputs.bank_actuals, inputs.events, inputs.roots, currencies=ccys, **u_args)

    report("5/6 Propagating uncertainty & calibrating P10/P33/P50/P90 bands", 85)
    f_sd, inv_sd = _future_cash_sd(
        origin_cycle, cutoff, cash_horizons, billing_horizons, config, ccys,
        cohorts, curve, layer_c, b_preds, payer_weights, open_items, cycle_billing, payer_map,
    )
    lines = _assemble_lines(month, cash_horizons, ccys, fx, layer_a, cash, f_sd, inv_sd, unlinked, cohorts)
    parts = segment_currencies(ccys, hedged)
    u_eur_sd = {
        name: estimate_unlinked_eur_sd(
            inputs.bank_actuals, inputs.events, inputs.roots, fx_eur_per_dc=fx, currencies=members, **u_args
        ) if with_unlinked and members else 0.0
        for name, members in parts.items()
    }
    return CycleResult(
        lines=lines, segments=segment_rows(lines, parts, u_eur_sd), layer_a=layer_a, drilldown=drilldown, panel=panel,
        payer_weights=payer_weights, open_items=open_items, cycle_billing=cycle_billing, b_preds=b_preds, b_cohorts=b_cohorts,
        layer_c=layer_c, cohorts=cohorts, payer_map=payer_map, curve=curve, cash=cash, f_sd=f_sd, inv_sd=inv_sd, unlinked=unlinked,
        warnings=[*plan.warnings, *layer_c.warnings],
    )


def _future_cash_sd(
    origin_cycle: str, cutoff: pd.Timestamp, cash_horizons: Sequence[int], billing_horizons: Sequence[int], config: ForecastConfig,
    currencies: Sequence[str], cohorts: pd.DataFrame, curve: pd.DataFrame, layer_c: LayerCResult, b_preds: pd.DataFrame,
    payer_weights: pd.DataFrame, open_items: pd.DataFrame, cycle_billing: pd.DataFrame,
    payer_map: Dict[Tuple[str, str, pd.Period], str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Standard deviation of the cash from future invoices and of the invoice postings themselves.

    Both use the same volume blocks (open orders, sales plan, recent average), built once here: the cash
    version multiplies them by the payment shares (``cash_uncertainty``), the invoice version keeps them in
    their issue month (``invoice_uncertainty``).

    Args:
        origin_cycle: cycle month.
        cutoff: cut-off day.
        cash_horizons: months of cash.
        billing_horizons: months of invoices.
        config: forecasting configuration.
        currencies: currencies of the output.
        cohorts, curve, layer_c, b_preds, payer_weights, open_items, cycle_billing, payer_map: tables of
            the cycle.

    Returns:
        (DataFrame ``F_SD_COLUMNS``, DataFrame ``INV_SD_COLUMNS``); both empty when there are no cohorts.
    """
    if cohorts.empty:
        return pd.DataFrame(columns=F_SD_COLUMNS), pd.DataFrame(columns=INV_SD_COLUMNS)
    plan_sd = plan_billing_uncertainty_by_org(layer_c.c_org, layer_c.plan_vs_real, layer_c.alpha, layer_c.weight_info)
    month = pd.Period(origin_cycle, "M")
    targets = [month + h for h in cash_horizons]
    b_line_sd = build_layer_b_line_sd(b_preds, payer_weights, open_items, cutoff, plan_active_keys(plan_sd), payer_map)
    c0_sd = c0_uncertainty_by_org(cycle_billing, origin_cycle, cutoff, horizons=billing_horizons, mean_window=config.layer_c_window_cycles)
    volume = dict(b_line_sd=b_line_sd, c_rows=layer_c.c_rows, b_org=layer_c.b_org, c0_sd=c0_sd, plan_sd=plan_sd, currencies=currencies)
    f_sd = propagate_f_uncertainty(cohorts, curve, cut_cycle=origin_cycle, target_months=targets, **volume)
    inv_sd = propagate_invoice_uncertainty(cut_cycle=origin_cycle, target_months=targets, **volume)
    return f_sd, inv_sd


def _assemble_lines(
    month: pd.Period, horizons: Sequence[int], currencies: Sequence[str], fx: Dict[str, float], layer_a: pd.DataFrame,
    cash: pd.DataFrame, f_sd: pd.DataFrame, inv_sd: pd.DataFrame, unlinked: Dict[str, Tuple[float, float]], cohorts: pd.DataFrame,
) -> pd.DataFrame:
    """Forecast lines per month ahead and currency.

    Args:
        month: cycle month.
        horizons: months ahead.
        currencies: currencies.
        fx: EUR per unit.
        layer_a: layer A totals.
        cash: model F cash.
        f_sd: deviation of the future cash.
        inv_sd: deviation of the invoice postings.
        unlinked: unlinked receipts.
        cohorts: invoices of layers B and C.

    Returns:
        See ``CycleResult.lines``.
    """
    a_of = {(int(r.H), str(r.CCY)): (float(r.A_DC), float(r.A_IND_SD_DC)) for r in layer_a.itertuples(index=False)}
    f_of = cash.groupby(["LAYER", "TARGET_MONTH", "WAERS"])["CASH_DC"].sum().to_dict() if not cash.empty else {}
    sd_of = {(int(r.H), str(r.CCY)): r for r in f_sd.itertuples(index=False)}
    inv_of = {(int(r.H), str(r.CCY)): r for r in inv_sd.itertuples(index=False)}
    invoices = cohorts.assign(IM=cohorts["ISSUE_MONTH"].astype(str)).groupby(["IM", "WAERS"])["AMOUNT_DC"].sum().to_dict() if not cohorts.empty else {}
    rows = []
    for h in horizons:
        target = str(month + int(h))
        for ccy in currencies:
            a_dc, sd_a = a_of.get((h, ccy), (0.0, 0.0))
            b_dc, c_dc = (float(f_of.get((layer, target, ccy), 0.0)) for layer in ("LAYER_B", "LAYER_C"))
            u_dc, sd_u = unlinked[ccy]
            sd = sd_of.get((h, ccy))
            f_parts = {p: float(getattr(sd, f"F_{p}_SD_DC")) if sd is not None else 0.0 for p in ("RATE", "VOL_B", "VOL_C", "TOT")}
            total = round(a_dc + b_dc + c_dc + u_dc, 2)
            inv = inv_of.get((h, ccy))
            inv_parts = {p: float(getattr(inv, f"INV_{p}_SD_DC")) if inv is not None else 0.0 for p in ("VOL_B", "PLAN", "C0", "TOT")}
            rows.append(
                {
                    "H": int(h), "TARGET_MONTH": target, "CCY": ccy, "FX": fx[ccy],
                    "A_DC": round(a_dc, 2), "B_DC": round(b_dc, 2), "C_DC": round(c_dc, 2), "U_DC": round(u_dc, 2),
                    "TOTAL_DC": total, "TOTAL_EUR": round(total * fx[ccy], 2), "INVOICES_DC": invoices.get((target, ccy)),
                    "SD_A": sd_a, **{f"SD_F_{p}": f_parts[p] for p in ("RATE", "VOL_B", "VOL_C", "TOT")}, "SD_U": sd_u,
                    "IND_SD": round(float(combine_total_sd(sd_a, f_parts["TOT"], sd_u)), 2),
                    "SHARES": compute_variance_shares(sd_a, f_parts["RATE"], f_parts["VOL_B"], f_parts["VOL_C"], sd_u),
                    # Invoice postings: no deviation when there is no invoice forecast for the cell.
                    "INV_IND_SD": round(inv_parts["TOT"], 2) if invoices.get((target, ccy)) is not None else None,
                    "INV_SHARES": compute_invoice_variance_shares(inv_parts["VOL_B"], inv_parts["PLAN"], inv_parts["C0"]),
                }
            )
    return pd.DataFrame(rows)
