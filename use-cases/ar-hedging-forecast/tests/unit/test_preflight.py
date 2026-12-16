"""Checks before a forecast: each missing datum stops the cycle or leaves a warning.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_preflight.py -q
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from app.forecasting.config import ForecastConfig
from app.forecasting.cutoffs import CutoffPlan
from app.forecasting.cycle import CycleInputs
from app.forecasting.preflight import DataNotReadyError, check_inputs, check_load, terms_coverage

from tests.unit.test_forecasting_pipeline import _synthetic_dataset

ORIGIN = "2026-06"


@pytest.fixture()
def inputs() -> CycleInputs:
    """Complete synthetic tables of one company."""
    roots, events, credits, snaps, links, plan, bank, knb1, t052, _ = _synthetic_dataset()
    bank = bank.rename(columns={"VALUE_MONTH": "value_month", "CURRENCY": "currency", "ACTUAL_BANK_DC": "actual_febep_dc"})
    return CycleInputs(roots, events, credits, snaps, links, plan, bank, knb1, t052)


def _check(inputs: CycleInputs, *, variant: str = "PLAN_ORG", allow_c0: bool = False, fx_rate=lambda ccy: 1.0):
    """Run the checks of cycle 2026-06."""
    cuts = {m: pd.Timestamp(f"{m}-25") for m in pd.period_range("2025-07", ORIGIN, freq="M")}
    plan = CutoffPlan(cuts, cuts[pd.Period(ORIGIN, "M")], "2026-06-26", 4)
    return check_inputs(
        inputs, plan, origin_cycle=ORIGIN, variant=variant, allow_c0=allow_c0, config=ForecastConfig(), currencies=("EUR", "GBP"), fx_rate=fx_rate
    )


def test_complete_data_passes(inputs):
    """Nothing missing: the wanted variant; only the bank history of 11 months is reported."""
    variant, warnings = _check(inputs)
    assert variant == "PLAN_ORG" and len(warnings) == 1 and "11 of the last 12 months" in warnings[0]


def test_missing_order_snapshot_stops(inputs):
    """Without the snapshot of the cut-off day layer B would be 0."""
    day = pd.Timestamp("2026-06-25")
    with pytest.raises(DataNotReadyError, match="2026-06-25"):
        _check(replace(inputs, open_snapshots=inputs.open_snapshots[inputs.open_snapshots["ORIGIN"] != day]))


def test_missing_past_order_snapshot_warns(inputs):
    """A past cut-off without snapshot is skipped and reported."""
    day = pd.Timestamp("2025-10-25")
    _, warnings = _check(replace(inputs, open_snapshots=inputs.open_snapshots[inputs.open_snapshots["ORIGIN"] != day]))
    assert any("2025-10 (2025-10-25)" in w for w in warnings)


def test_missing_invoice_order_links_stop(inputs):
    """Without links the past rates of layer B are unknown."""
    with pytest.raises(DataNotReadyError, match="ARCF_DP_INVOICE_ORDER_LINK"):
        _check(replace(inputs, invoice_order_links=inputs.invoice_order_links.iloc[0:0]))


def test_missing_plan_stops_or_becomes_c0(inputs):
    """No plan is an error; with permission the run is stored as C0, never as PLAN_ORG."""
    no_plan = replace(inputs, demand_plan=inputs.demand_plan.iloc[0:0])
    with pytest.raises(DataNotReadyError, match="No sales plan"):
        _check(no_plan)
    variant, warnings = _check(no_plan, allow_c0=True)
    assert variant == "C0" and any("variant C0" in w for w in warnings)


def test_payment_terms_must_cover_the_invoices(inputs):
    """A damaged table of payment terms stops the cycle."""
    other = pd.DataFrame([{"ZTERM": "X999", "ZTAG1": "30", "ZTAG2": "0", "ZTAG3": "0"}])
    assert terms_coverage(inputs, pd.Timestamp("2026-06-25")) == 1.0
    with pytest.raises(DataNotReadyError, match="covers only 0.0%"):
        _check(replace(inputs, payment_terms=other))


def test_missing_exchange_rate_stops(inputs):
    """A currency with invoices needs an exchange rate."""

    def rate(ccy: str) -> float:
        if ccy == "GBP":
            raise KeyError("no rate")
        return 1.0

    with pytest.raises(DataNotReadyError, match="No exchange rate of GBP"):
        _check(inputs, fx_rate=rate)


def _log(*rows) -> pd.DataFrame:
    """Load log rows (load, step, status, start)."""
    return pd.DataFrame([dict(LOAD_ID=i, STEP=s, STATUS=st, STARTED_AT=at) for i, s, st, at in rows])


def test_a_load_that_did_not_finish_blocks_the_forecast():
    """Running or failed steps block it, also when another step was loaded afterwards."""
    ok = _log(("L1", "fi", "COMPLETED", "2026-09-01 06:00"), ("L1", "sd", "COMPLETED", "2026-09-01 07:00"))
    assert check_load(ok) == ("L1", [])
    for status in ("PENDING", "RUNNING", "FAILED", "NOT_RUN"):
        broken = _log(("L1", "fi", "COMPLETED", "2026-09-01 06:00"), ("L2", "fi", status, "2026-09-02 06:00"), ("L3", "sd", "COMPLETED", "2026-09-03 06:00"))
        with pytest.raises(DataNotReadyError, match=f"step 'fi' .* status {status}"):
            check_load(broken)
    repaired = _log(("L2", "fi", "FAILED", "2026-09-02 06:00"), ("L3", "fi", "COMPLETED", "2026-09-03 06:00"))
    assert check_load(repaired) == ("L3", [])
    rejected = _log(("L1", "fi", "COMPLETED", "2026-09-01 06:00"), ("L2", "fi", "REJECTED", "2026-09-02 06:00"))
    assert check_load(rejected) == ("L1", [])


def test_a_failed_customer_names_load_only_warns():
    """The customer names are display only: their failed load warns and does not become the run's load."""
    log = _log(("L1", "fi", "COMPLETED", "2026-09-01 06:00"), ("L2", "customers", "FAILED", "2026-09-02 06:00"))
    load_id, warnings = check_load(log)
    assert load_id == "L1"
    assert len(warnings) == 1 and "'customers'" in warnings[0] and "FAILED" in warnings[0]
    done = _log(("L1", "fi", "COMPLETED", "2026-09-01 06:00"), ("L2", "customers", "COMPLETED", "2026-09-02 06:00"))
    assert check_load(done) == ("L1", [])


def test_without_a_load_log_the_run_goes_on_with_a_warning():
    """Schemas loaded before the log existed still work."""
    load_id, warnings = check_load(pd.DataFrame())
    assert load_id is None and "ARCF_DP_LOAD_LOG" in warnings[0]
