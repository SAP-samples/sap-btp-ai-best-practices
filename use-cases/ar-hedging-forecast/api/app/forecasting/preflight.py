"""Checks before a forecast: stop with a clear message when the data is not complete.

A missing table does not make a calculation fail; it makes it wrong. Without order snapshots layer B is 0;
without payment terms every invoice is paid on the same day; without a plan the recent average would be
stored as if it were the plan. The checks run before the first call to SAP-RPT-1.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import pandas as pd

from .cohort_rules import layer_a_mask, original_invoices
from .config import ForecastConfig
from .cutoffs import CutoffPlan
from .cycle import CycleInputs
from .layer_b_panel import item_features, require_snapshots
from .layer_c_history import plan_by_org, plan_role
from .payment_terms import prepare_payment_terms
from .unlinked import closed_bank_matrix

MIN_TERMS_COVERAGE = 0.95

# Load steps that only feed the screens (customer names): not a forecast input, so their state never blocks a
# forecast and their loads do not count as "the data load the run was made with". Same names as
# bdc_etl_reference/steps.py DISPLAY_ONLY_STEPS.
DISPLAY_ONLY_STEPS = ("customers",)


class DataNotReadyError(RuntimeError):
    """The data of the cycle is incomplete; the message says what is missing."""


def check_load(log: pd.DataFrame) -> Tuple[Optional[str], List[str]]:
    """Check that the last data load of every step finished.

    Args:
        log: rows of ``ARCF_DP_LOAD_LOG`` of the company code, oldest first. Loads that were rejected before
            writing anything (REJECTED) changed nothing and are ignored. Display-only steps
            (``DISPLAY_ONLY_STEPS``) give a warning when their last load did not finish, never an error.

    Returns:
        (identifier of the last load, warnings). Without a log the identifier is None.

    Raises:
        DataNotReadyError: the last load of a step is running or failed.
    """
    log = log[log["STATUS"] != "REJECTED"] if not log.empty else log
    warnings: List[str] = []
    if not log.empty:
        display = log[log["STEP"].isin(DISPLAY_ONLY_STEPS)]
        last_display = display.sort_values("STARTED_AT", kind="mergesort").groupby("STEP", sort=True).tail(1)
        for r in last_display.itertuples(index=False):
            if r.STATUS != "COMPLETED":
                warnings.append(f"The last load of the display-only step {r.STEP!r} ({r.STARTED_AT}) has status {r.STATUS}.")
        log = log[~log["STEP"].isin(DISPLAY_ONLY_STEPS)]
    if log.empty:
        return None, [*warnings, "No data load is recorded in ARCF_DP_LOAD_LOG: the last month with bank lines counts as open."]
    last = log.sort_values("STARTED_AT", kind="mergesort").groupby("STEP", sort=True).tail(1)
    for r in last.itertuples(index=False):
        if r.STATUS != "COMPLETED":
            raise DataNotReadyError(
                f"The last data load of step {r.STEP!r} ({r.STARTED_AT}) has status {r.STATUS}: the tables may hold half of it. Load that step again."
            )
    return str(log.sort_values("STARTED_AT", kind="mergesort").iloc[-1]["LOAD_ID"]), warnings


def terms_coverage(inputs: CycleInputs, cutoff: pd.Timestamp) -> float:
    """Part of the last 12 months of invoices (EUR) whose payment term is in the master table.

    Args:
        inputs: tables of the company code.
        cutoff: cut-off day.

    Returns:
        Share between 0 and 1; 0 without invoices.
    """
    inv = original_invoices(inputs.roots)
    known = inv[layer_a_mask(inv["BUDAT"], inv["CPUDT"], cutoff)]
    recent = known[pd.to_datetime(known["BUDAT"]) > pd.Timestamp(cutoff) - pd.DateOffset(months=12)]
    amount = pd.to_numeric(recent["DMBTR"], errors="coerce").fillna(0.0)
    total = float(amount.sum())
    rules = set(prepare_payment_terms(inputs.payment_terms)["ZTERM"])
    covered = recent["ZTERM"].fillna("").astype(str).str.strip().isin(rules)
    return float(amount[covered].sum()) / total if total > 0 else 0.0


def check_inputs(
    inputs: CycleInputs,
    plan: CutoffPlan,
    *,
    origin_cycle: str,
    variant: str,
    allow_c0: bool,
    config: ForecastConfig,
    currencies: Sequence[str],
    fx_rate: Callable[[str], float],
) -> Tuple[str, List[str]]:
    """Check that the data of a cycle is complete.

    Args:
        inputs: tables of the company code.
        plan: cut-offs.
        origin_cycle: cycle month.
        variant: wanted variant.
        allow_c0: without a sales plan, go on with the recent average and store the variant C0.
        config: forecasting configuration.
        currencies: currencies of the forecast.
        fx_rate: exchange rate of a currency; it raises when there is none.

    Returns:
        (variant to use, warnings).

    Raises:
        DataNotReadyError: something required is missing.
    """
    warnings: List[str] = []
    snaps = inputs.open_snapshots
    days = set(pd.to_datetime(snaps["ORIGIN"]).dt.normalize()) if not snaps.empty else set()
    try:
        require_snapshots(sorted(plan.cutoff_map.items()), days)
        wanted = set(plan.cutoff_map.values())
        item_features(snaps[pd.to_datetime(snaps["ORIGIN"]).dt.normalize().isin(wanted)])
    except (RuntimeError, ValueError) as exc:
        raise DataNotReadyError(str(exc)) from exc
    missing = [f"{m} ({ts.date()})" for m, ts in plan.cutoff_map.items() if ts not in days]
    if missing:
        warnings.append("Past cut-offs without an open-order snapshot, skipped: " + ", ".join(missing))
    if inputs.invoice_order_links.empty:
        raise DataNotReadyError("ARCF_DP_INVOICE_ORDER_LINK has no rows: the invoices of past orders are unknown.")

    _, snapshot = plan_role(plan_by_org(inputs.demand_plan), plan.cutoff, origin_cycle, config.demand_plan_version)
    if variant == "PLAN_ORG" and snapshot is None:
        if not allow_c0:
            raise DataNotReadyError(
                f"No sales plan (version {config.demand_plan_version}) published by {plan.cutoff.date()} for cycle {origin_cycle}. "
                "Load it, or allow the recent average (variant C0)."
            )
        variant = "C0"
        warnings.append("No sales plan at the cut-off: the recent average was used (variant C0).")

    coverage = terms_coverage(inputs, plan.cutoff)
    if coverage < MIN_TERMS_COVERAGE:
        raise DataNotReadyError(
            f"ARCF_DP_PAYMENT_TERMS covers only {coverage:.1%} of the last 12 months of invoices (at least {MIN_TERMS_COVERAGE:.0%} is needed)."
        )
    present = set(original_invoices(inputs.roots)["WAERS"].astype(str).str.strip().str.upper())
    for ccy in (c for c in currencies if c in present):
        try:
            fx_rate(ccy)
        except Exception as exc:
            raise DataNotReadyError(f"No exchange rate of {ccy} for cycle {origin_cycle}: {exc}") from exc

    month = pd.Period(origin_cycle, "M")
    wanted_months = [str(month - k) for k in range(config.unlinked_window_months, 0, -1)]
    with_data = len(closed_bank_matrix(inputs.bank_actuals, wanted_months, list(currencies)))
    if with_data < len(wanted_months):
        warnings.append(f"Bank receipts of {with_data} of the last {len(wanted_months)} months: the unlinked receipts use only those.")
    return variant, warnings
