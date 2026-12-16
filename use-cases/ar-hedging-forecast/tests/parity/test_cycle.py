"""The whole cycle: every line, total and range of the published forecast, without database.

The order panel is the stored one (its own test rebuilds it from the raw sales tables), because a sum in
another order changes the last digit of a double and with it the hash of the request.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from app.forecasting import cycle as cycle_module
from app.forecasting.calibration import calibrate_cycle
from app.forecasting.config import load_forecast_config
from app.forecasting.cutoffs import CutoffPlan, max_feasible_horizon
from app.forecasting.cycle import CycleInputs, CycleResult, compute_cycle
from tests.parity import research_cache as rc
from tests.parity import test_layer_b as layer_b_parity
from tests.parity import test_layer_c as layer_c_parity
from tests.parity import test_unlinked as unlinked_parity

CURRENCIES = ("EUR", "CHF", "DKK", "GBP", "NOK", "SEK", "USD")


@lru_cache(maxsize=None)
def _expected(cycle: str) -> pd.DataFrame:
    """Stored lines of a cycle (sales plan)."""
    panel = pd.read_csv(rc.MULTI / "cash_panel.csv", dtype={"CYCLE": str})
    return panel[(panel["CYCLE"] == cycle) & (panel["VARIANT"] == "PLAN_ORG")].rename(columns={"RATE": "FX"})


@lru_cache(maxsize=None)
def _result(cycle: str) -> CycleResult:
    """Cycle computed by ``api/`` on the research inputs."""
    c = layer_c_parity._inputs()
    cuts = rc.cuts_up_to(cycle)
    month = pd.Period(cycle, "M")
    # The research code did not forecast months after the end of its data.
    horizon = min(max_feasible_horizon(cuts, month), int(_expected(cycle)["H"].max()))
    plan = CutoffPlan(cuts, cuts[month], "", horizon)
    rates = _expected(cycle).groupby("CCY")["FX"].first().to_dict()
    client = rc.ReplayClient()
    inputs = CycleInputs(
        roots=c["invoices"], events=rc.events(), credits=rc.credits(), open_snapshots=pd.DataFrame(), invoice_order_links=pd.DataFrame(),
        demand_plan=c["demand_plan"], bank_actuals=unlinked_parity._bank(), customer_terms=rc.customer_terms(), payment_terms=rc.payment_terms(),
    )
    stored = (layer_b_parity._panel(), c["payer_weights"], c["open_items"], c["cycle_billing"])
    original = cycle_module.build_snapshot_panel_and_billing
    cycle_module.build_snapshot_panel_and_billing = lambda *args, **kwargs: stored
    try:
        result = compute_cycle(
            inputs, plan, origin_cycle=cycle, variant="PLAN_ORG", config=load_forecast_config(), rpt_regress_fn=client.regress,
            fx_rate=rates.get, currencies=CURRENCIES, hedged=CURRENCIES[1:],
        )
    finally:
        cycle_module.build_snapshot_panel_and_billing = original
    assert client.missing == []
    return result


@pytest.mark.parametrize("cycle", rc.PLAN_CYCLES)
def test_lines_match_research(cycle):
    """Forecast per layer, total and deviation of every currency and month."""
    both = _expected(cycle).merge(_result(cycle).lines, on=["H", "CCY", "TARGET_MONTH"], how="outer", suffixes=("_REF", ""), indicator=True)
    assert (both["_merge"] == "both").all()
    for ref, got in (("A_DC_REF", "A_DC"), ("F_B", "B_DC"), ("F_C", "C_DC"), ("U_HAT_DC", "U_DC"), ("FORECAST_U_DC", "TOTAL_DC"), ("IND_SD_U_DC", "IND_SD")):
        np.testing.assert_allclose(both[got], both[ref], rtol=1e-9, atol=0.02, err_msg=got)


@pytest.mark.parametrize("cycle", rc.PLAN_CYCLES)
def test_totals_and_ranges_match_research(cycle):
    """Totals in EUR and P10-P90 of every currency and total, calibrated on the stored past forecasts."""
    bands = pd.read_csv(rc.MULTI / "cash_bands_panel.csv", dtype={"ORIGIN_CYCLE": str})
    bands = bands[(bands["VARIANT"] == "PLAN_ORG_U") & (bands["BAND_METHOD"] == "rms_student_t")]
    result = _result(cycle)
    current = pd.concat([
        result.lines.rename(columns={"CCY": "SEGMENT", "TOTAL_DC": "FORECAST"})[["H", "TARGET_MONTH", "SEGMENT", "FORECAST", "IND_SD"]],
        result.segments[["H", "TARGET_MONTH", "SEGMENT", "FORECAST", "IND_SD"]],
    ])
    got = calibrate_cycle(current, bands[bands["ORIGIN_CYCLE"] < cycle], origin_cycle=cycle, method="rms_student_t")
    for r in bands[bands["ORIGIN_CYCLE"] == cycle].itertuples(index=False):
        band = got[(int(r.H), r.SEGMENT)]
        for col in ("P10", "P33", "P50", "P90"):
            assert band[col] == pytest.approx(getattr(r, col), rel=1e-6, abs=0.1), (r.SEGMENT, r.H, col)
        assert band["K_FACTOR"] == pytest.approx(r.K_FACTOR, abs=1e-4)
