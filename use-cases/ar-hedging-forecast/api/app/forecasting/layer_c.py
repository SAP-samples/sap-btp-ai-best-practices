"""Layer C: invoices of orders that do not exist yet, from the sales plan or a recent average.

Two ways of forecasting them, per sales organisation and month k after the cut-off month:
* ``C0``: average of the last 3 complete cycles of the invoices that did not come from an open order.
* ``PLAN_ORG``: plan of the organisation times its plan-to-invoice factor, minus what layer B already
  expects (``layer_c_plan``). The rest of the cut-off month (k = 0) and the organisations without a
  plan keep C0.

``compute_layer_c_cycle`` puts both together and returns a ``LayerCResult``, whose tables the
uncertainty step and the audit screens reuse.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .layer_c_history import (
    billed_by_org_month,
    fx_eur_per_dc,
    history_amounts_at_cut,
    invoice_frame,
    own_month_plan,
    plan_by_org,
    plan_role,
    plan_vs_real,
    planned_orgs_without_invoices,
)
from .layer_c_plan import (
    ALPHA_COLUMNS,
    C_ORG_COLUMNS,
    C_ROW_COLUMNS,
    UNSPLIT_COLUMNS,
    alpha_by_org,
    assemble_layer_c,
    empty_c_rows,
    plan_based_layer_c,
    plan_for_cut,
    resolve_weight_w,
    split_plan_c,
)
from .sales_org import NO_SALES_ORG, normalize_sales_org

logger = logging.getLogger(__name__)


@dataclass
class LayerCResult:
    """Layer C of one cycle and the tables behind it.

    Attributes:
        c_rows: invoices per organisation, payer, currency and month (``C_ROW_COLUMNS``).
        c0: recent average used for the split and for the organisations without plan.
        b_org: layer B forecast per organisation.
        c_org: plan, factor and layer C per organisation and month (``C_ORG_COLUMNS``).
        alpha: factor per organisation (``ALPHA_COLUMNS``).
        plan_vs_real: monthly plan and invoices the factor was learned from.
        weight_w: weight of the total ratio.
        weight_info: how ``weight_w`` was obtained (SIGMA2, TAU2, W_SOURCE, ...).
        unsplit: amounts left out because the organisation has no invoices to split them with.
        plan_role: HEADLINE (plan of the cut-off month), FLAGGED (older plan) or BACKFILL (no plan).
        plan_snapshot_date: snapshot used, or None.
        org_detail: rows for ``ARCF_ORG_DETAIL``.
        warnings: plain messages for the audit trail.
    """

    c_rows: pd.DataFrame
    c0: pd.DataFrame
    b_org: pd.DataFrame
    c_org: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=C_ORG_COLUMNS))
    alpha: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=ALPHA_COLUMNS))
    plan_vs_real: pd.DataFrame = field(default_factory=pd.DataFrame)
    weight_w: Optional[float] = None
    weight_info: Dict[str, object] = field(default_factory=dict)
    unsplit: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=UNSPLIT_COLUMNS))
    plan_role: str = "BACKFILL"
    plan_snapshot_date: Optional[str] = None
    org_detail: List[Dict[str, object]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def c0_by_org(
    cycle_billing: pd.DataFrame,
    cycle_month: str,
    cutoff: pd.Timestamp,
    *,
    window: int = 3,
    horizons: Sequence[int] = (0, 1, 2, 3, 4),
) -> pd.DataFrame:
    """Recent average (C0) of the invoices that did not come from an open order, strictly ex-ante.

    Args:
        cycle_billing: billing rows of past cycles (``layer_b.build_snapshot_panel_and_billing``).
        cycle_month: cycle month s.
        cutoff: cut-off date of the cycle.
        window: number of past cycles averaged.
        horizons: months k after the cut-off month.

    Returns:
        DataFrame ``C_ROW_COLUMNS`` with SOURCE = C0.
    """
    if cycle_billing.empty:
        return empty_c_rows()
    s_p = pd.Period(cycle_month, "M")
    nb = cycle_billing[~cycle_billing["IN_B"].astype(bool)].copy()
    if nb.empty:
        return empty_c_rows()
    known, nb["AMOUNT_DC"], nb["AMOUNT_EUR"] = history_amounts_at_cut(nb, pd.Timestamp(cutoff))
    parts = []
    for k in horizons:
        k_int = int(k)
        issue = s_p + k_int
        elig = nb[
            (nb["HORIZON_K"].astype(int) == k_int)
            & (nb["TARGET_MONTH"].astype(str) <= str(s_p - 1))
            & (pd.to_datetime(nb["ORIGIN"]) < pd.Timestamp(cutoff))
            & known
        ]
        cycles = sorted(elig["CYCLE_MONTH"].astype(str).unique())[-int(window) :]
        if not cycles:
            continue
        sub = elig[elig["CYCLE_MONTH"].astype(str).isin(cycles)]
        agg = sub.groupby(["SALES_ORG", "PAYER", "WAERS"], as_index=False)[["AMOUNT_DC", "AMOUNT_EUR"]].sum()
        agg[["AMOUNT_DC", "AMOUNT_EUR"]] = agg[["AMOUNT_DC", "AMOUNT_EUR"]] / float(len(cycles))
        agg["HORIZON_K"] = k_int
        agg["ISSUE_MONTH"] = str(issue)
        agg["SOURCE"] = "C0"
        parts.append(agg[C_ROW_COLUMNS])
    return pd.concat(parts, ignore_index=True) if parts else empty_c_rows()


def layer_b_by_org(
    b_preds: pd.DataFrame,
    payer_weights: pd.DataFrame,
    open_items: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    """Split the layer B forecast by sales organisation, in proportion to the open order value.

    Args:
        b_preds: layer B predictions per line, currency, status and month.
        payer_weights: share of each payer inside a line.
        open_items: order items open at each cut-off, with VKORG.
        cutoff: cut-off date.

    Returns:
        DataFrame [SALES_ORG, PAYER, WAERS, HORIZON_K, ISSUE_MONTH, B_DC, B_EUR]; totals unchanged.
    """
    cols = ["SALES_ORG", "PAYER", "WAERS", "HORIZON_K", "ISSUE_MONTH", "B_DC", "B_EUR"]
    if b_preds.empty:
        return pd.DataFrame(columns=cols)

    ts = pd.Timestamp(cutoff).normalize()
    pr = b_preds[pd.to_datetime(b_preds["ORIGIN"]).dt.normalize() == ts].copy()
    if pr.empty:
        return pd.DataFrame(columns=cols)
    pw = payer_weights[pd.to_datetime(payer_weights["ORIGIN"]).dt.normalize() == ts] if not payer_weights.empty else pd.DataFrame()
    if not pw.empty:
        m = pr.merge(pw[["LINE", "PAYER", "WAERK", "STATUS", "WEIGHT_DC", "WEIGHT_EUR"]], on=["LINE", "WAERK", "STATUS"], how="left")
        m["PAYER"] = m["PAYER"].fillna(m["LINE"]).astype(str)
        m["WEIGHT_DC"] = m["WEIGHT_DC"].fillna(1.0)
        m["WEIGHT_EUR"] = m["WEIGHT_EUR"].fillna(1.0)
    else:
        m = pr.copy()
        m["PAYER"] = m["LINE"].astype(str)
        m["WEIGHT_DC"] = 1.0
        m["WEIGHT_EUR"] = 1.0
    m["B_DC"] = m["PRED_DC"].astype(float) * m["WEIGHT_DC"].astype(float)
    m["B_EUR"] = m["PRED_EUR"].astype(float) * m["WEIGHT_EUR"].astype(float)

    oi = open_items[pd.to_datetime(open_items["ORIGIN"]).dt.normalize() == ts].copy() if not open_items.empty else pd.DataFrame()
    if not oi.empty:
        oi["SALES_ORG"] = normalize_sales_org(oi["VKORG"])
        sh = oi.groupby(["PAYER", "WAERK", "STATUS", "SALES_ORG"], as_index=False)["OPEN_EUR"].sum()
        tot = sh.groupby(["PAYER", "WAERK", "STATUS"])["OPEN_EUR"].transform("sum")
        sh["ORG_SHARE"] = np.where(tot > 0, sh["OPEN_EUR"] / tot.where(tot > 0, 1.0), 0.0)
        m = m.merge(sh[["PAYER", "WAERK", "STATUS", "SALES_ORG", "ORG_SHARE"]], on=["PAYER", "WAERK", "STATUS"], how="left")
    else:
        m["SALES_ORG"] = NO_SALES_ORG
        m["ORG_SHARE"] = 1.0

    m["SALES_ORG"] = m["SALES_ORG"].fillna(NO_SALES_ORG)
    m["ORG_SHARE"] = m["ORG_SHARE"].fillna(1.0)
    m["B_DC"] *= m["ORG_SHARE"]
    m["B_EUR"] *= m["ORG_SHARE"]
    m["ISSUE_MONTH"] = m["ISSUE_MONTH"].astype(str).str[:7]
    out = m.groupby(["SALES_ORG", "PAYER", "WAERK", "HORIZON_K", "ISSUE_MONTH"], as_index=False)[["B_DC", "B_EUR"]].sum()
    return out.rename(columns={"WAERK": "WAERS"})[cols]


def _number(value: object) -> Optional[float]:
    """Plain float for the database, or None when the value is missing."""
    return None if value is None or pd.isna(value) else float(value)


def _org_detail_records(result: LayerCResult) -> List[Dict[str, object]]:
    """Rows of ``ARCF_ORG_DETAIL`` with plain Python types.

    Args:
        result: layer C of the cycle.

    Returns:
        One record per organisation and month. ``c_eur`` is the expected layer C; ``unsplit_eur`` is
        the part of it that is not in the forecast.
    """
    detail = result.c_org.merge(
        result.alpha[["SALES_ORG", "N_MONTHS", "R_ORG", "R_TOTAL", "RATIO_SD"]], on="SALES_ORG", how="left"
    ).merge(
        result.unsplit.rename(columns={"C_EUR": "UNSPLIT_EUR"}), on=["SALES_ORG", "HORIZON_K"], how="left"
    )
    return [
        {
            "sales_org": str(r.SALES_ORG),
            "horizon_k": int(r.HORIZON_K),
            "issue_month": str(r.ISSUE_MONTH),
            "plan_eur": float(r.PLAN_EUR),
            "alpha": float(r.ALPHA),
            "alpha_source": str(r.ALPHA_SOURCE),
            "expected_eur": float(r.EXPECTED_EUR),
            "billed_eur": float(r.BILLED_EUR),
            "b_eur": float(r.B_EUR),
            "raw_c_eur": float(r.RAW_C_EUR),
            "c_eur": float(r.C_EUR),
            "is_negative": bool(r.NEGATIVE),
            "unsplit_eur": _number(r.UNSPLIT_EUR) or 0.0,
            "snapshot_date": str(r.SNAPSHOT_DATE),
            "snapshot_age_days": int(r.SNAPSHOT_AGE_DAYS),
            "plan_version": str(r.PLAN_VERSION),
            "n_months": int(r.N_MONTHS) if pd.notna(r.N_MONTHS) else 0,
            "r_org": _number(r.R_ORG),
            "r_total": _number(r.R_TOTAL),
            "w": _number(result.weight_w),
            "ratio_sd": _number(r.RATIO_SD),
        }
        for r in detail.itertuples(index=False)
    ]


def compute_layer_c_cycle(
    *,
    variant: str,
    cycle_month: str,
    cutoff: pd.Timestamp,
    horizons: Sequence[int],
    cycle_billing: pd.DataFrame,
    demand_plan: pd.DataFrame,
    invoices: pd.DataFrame,
    events: pd.DataFrame,
    b_preds: pd.DataFrame,
    payer_weights: pd.DataFrame,
    open_items: pd.DataFrame,
    plan_version: str,
    alpha_weight: str = "auto",
    default_w: float = 3.0,
    window_cycles: int = 3,
) -> LayerCResult:
    """Compute layer C of one cycle.

    Args:
        variant: ``PLAN_ORG`` or ``C0``.
        cycle_month: cycle month s.
        cutoff: cut-off date.
        horizons: months k after the cut-off month.
        cycle_billing: billing rows of past cycles.
        demand_plan: ``ARCF_DP_DEMAND_PLAN`` rows.
        invoices: ``ARCF_DP_INVOICE`` rows.
        events: payment events.
        b_preds: layer B predictions.
        payer_weights: share of each payer inside a layer B line.
        open_items: order items open at each cut-off.
        plan_version: sales plan version.
        alpha_weight: ``auto`` or a fixed weight w.
        default_w: weight used when it cannot be estimated.
        window_cycles: cycles averaged by C0.

    Returns:
        The layer C of the cycle.

    Raises:
        ValueError: ``PLAN_ORG`` without a plan snapshot published by the cut-off.
    """
    s_p = pd.Period(cycle_month, "M")
    ks = [int(k) for k in horizons]
    c0 = c0_by_org(cycle_billing, cycle_month, cutoff, window=window_cycles, horizons=ks)
    b_org = layer_b_by_org(b_preds, payer_weights, open_items, cutoff)
    plan_org = plan_by_org(demand_plan)
    role, snapshot = plan_role(plan_org, cutoff, cycle_month, plan_version)
    if variant == "C0":
        return LayerCResult(c_rows=c0, c0=c0, b_org=b_org, plan_role=role, plan_snapshot_date=snapshot)
    if snapshot is None:
        raise ValueError(f"No sales plan snapshot published by {pd.Timestamp(cutoff).date()} for cycle {cycle_month}.")

    inv = invoice_frame(invoices, events)
    table = plan_vs_real(own_month_plan(plan_org, plan_version), inv, cutoff)
    w, w_info = resolve_weight_w(table, alpha_weight, default_w)
    plan_cut = plan_for_cut(plan_org, cutoff, cycle_month, plan_version, [k for k in ks if k >= 1])
    alpha = alpha_by_org(table, sorted(plan_cut["SALES_ORG"].unique()), w=w, mode="org")
    billed = billed_by_org_month(inv, cutoff)
    billed_s = billed[billed["MONTH"] == str(s_p)][["SALES_ORG", "BILLED_EUR"]]
    c_org = plan_based_layer_c(plan_cut, alpha, billed_s, b_org)
    plan_rows, unsplit = split_plan_c(c_org, c0, fx_eur_per_dc(inv, cutoff))

    result = LayerCResult(
        c_rows=assemble_layer_c(c0, plan_rows, c_org), c0=c0, b_org=b_org, c_org=c_org, alpha=alpha,
        plan_vs_real=table, weight_w=w, weight_info=w_info, unsplit=unsplit, plan_role=role,
        plan_snapshot_date=snapshot,
    )
    result.org_detail = _org_detail_records(result)
    missing = planned_orgs_without_invoices(plan_org, inv)
    if missing:
        result.warnings.append("Sales organisations with a plan and no invoice: " + ", ".join(missing))
    if not unsplit.empty:
        result.warnings.append(
            f"Sales plan left out of the forecast because the organisation has no recent invoices to split it: "
            f"{unsplit['C_EUR'].sum():,.0f} EUR ({', '.join(sorted(unsplit['SALES_ORG'].unique()))})"
        )
    for message in result.warnings:
        logger.warning("%s", message)
    return result
