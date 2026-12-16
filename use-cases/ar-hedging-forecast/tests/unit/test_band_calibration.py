"""Ranges: which past forecasts calibrate them, recovered deviations, totals and recalibration.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_band_calibration.py -q
"""

from __future__ import annotations

import pandas as pd
import pytest

from app.db import repository as repo
from app.db.connection import get_engine
from app.db.schema import ensure_schema
from app.forecasting.calibration import actual_receipts, build_past_frame, calibrate_cycle, closed_months, select_calibration_runs
from app.forecasting.engine import band_fields, past_forecasts, segment_record
from app.forecasting.recalibrate import run_recalibrate
from app.forecasting.segments import segment_rows
from app.forecasting.uncertainty import calibration_quantiles, invert_ind_sd
from app.forecasting.unlinked import estimate_unlinked_cash

BANK = pd.DataFrame(
    [dict(value_month=m, currency=c, actual_febep_dc=v) for m, c, v in (
        ("2026-01", "EUR", 100.0), ("2026-02", "EUR", 110.0), ("2026-02", "USD", 30.0), ("2026-03", "EUR", 90.0))]
)


def test_stored_range_gives_back_its_deviation():
    """Example of the plan: half-width 737,728 with k 1.25 and 4 degrees of freedom is a deviation of 384,933."""
    assert invert_ind_sd(737_727.91, 1.25, "rms_student_t", n_obs=0) == pytest.approx(384_933, abs=1)
    shape = invert_ind_sd(737_727.91, 1.25, "rms_student_t", p33=2_708_622.93, p50=2_931_963.49, p90=3_669_691.40)
    assert shape == pytest.approx(384_933, abs=40)
    assert invert_ind_sd(737_727.91, 1.25, "rms_student_t", recount=0) == pytest.approx(384_933, abs=1)
    assert invert_ind_sd(737_727.91, 1.25, "rms_student_t") is None
    assert invert_ind_sd(0.0, 1.25, "rms_student_t", n_obs=0) is None
    assert calibration_quantiles("rms_normal", 0) != calibration_quantiles("rms_student_t", 0)


def test_closed_month_without_lines_is_a_receipt_of_zero():
    """March is still open (last month with lines); USD had no lines in January: 0."""
    assert closed_months(BANK) == ["2026-01", "2026-02"]
    assert actual_receipts(BANK) == {("2026-01", "EUR"): 100.0, ("2026-01", "USD"): 0.0, ("2026-02", "EUR"): 110.0, ("2026-02", "USD"): 30.0}


def test_unlinked_receipts_count_empty_months_as_zero():
    """USD had receipts in one of two months: the mean is 15, not 30 (which would overestimate)."""
    u = estimate_unlinked_cash(BANK, pd.DataFrame(), pd.DataFrame(), origin_cycle="2026-03", cutoff=pd.Timestamp("2026-03-25"), currencies=("EUR", "USD"))
    assert u["USD"][0] == 15.0 and u["EUR"][0] == 105.0
    one = estimate_unlinked_cash(BANK[BANK["value_month"] == "2026-02"], pd.DataFrame(), pd.DataFrame(), origin_cycle="2026-03",
                                 cutoff=pd.Timestamp("2026-03-25"), currencies=("USD",))
    assert one["USD"] == (30.0, 0.0)


def _run(run_id, cycle="2026-01", **over) -> dict:
    """One stored run."""
    return {**dict(run_id=run_id, origin_cycle=cycle, variant="PLAN_ORG", run_type="FULL_PIPELINE", with_unlinked=True,
                   plan_snapshot_date=f"{cycle}-05", cutoff_date=f"{cycle}-25", created_at=f"{cycle}-26T08:00:00"), **over}


def test_only_comparable_past_runs_calibrate():
    """Other variants, recalibrations, month-end runs, runs without plan or of another cut-off stay out; the latest wins."""
    runs = [
        _run("old"), _run("new", created_at="2026-09-01T08:00:00"), _run("c0", variant="C0", created_at="2026-09-02"),
        _run("recal", run_type="RECALIBRATE", created_at="2026-09-03"), _run("eom", run_type="MODEL_F_EOM", created_at="2026-09-04"),
        _run("noplan", plan_snapshot_date=None, created_at="2026-09-05"), _run("cut", cutoff_date="2026-01-31", created_at="2026-09-06"),
        _run("nou", with_unlinked=False, created_at="2026-09-07"), _run("seed", "2026-02", run_type="INITIAL_SEED"), _run("now", "2026-03"),
    ]
    cutoffs = {c: f"{c}-25" for c in ("2026-01", "2026-02", "2026-03")}
    assert select_calibration_runs(runs, variant="PLAN_ORG", cutoffs=cutoffs, origin_cycle="2026-03") == ["new", "seed"]


def _line(cycle, target, horizon=1, ccy="EUR", forecast=100.0, sd=10.0, run_type="FULL_PIPELINE", n_obs=0, **over) -> dict:
    """One stored forecast line."""
    return {**dict(run_id=f"r-{cycle}", origin_cycle=cycle, target_month=target, horizon=horizon, currency=ccy, ai_total_dc=forecast,
                   ai_unlinked_cash=20.0, ind_sd_dc=sd, band_n_past_obs=n_obs, band_k_source="PRIOR", band_k_factor=1.25, half_width_80_dc=None,
                   p33_dc=None, p50_dc=forecast, p90_dc=None, share_var_u=0.36, is_hedged_fx=ccy != "EUR", fx_rate_to_eur=1.0,
                   band_method="rms_student_t", run_type=run_type), **over}


def test_lines_of_the_old_calculation_are_left_out_and_reported():
    """A full run without BAND_N_PAST_OBS was made before this correction; an initial-seed line is recovered."""
    lines = [_line("2025-12", "2026-01"), _line("2026-01", "2026-02", n_obs=None),
             _line("2025-11", "2026-01", horizon=2, sd=None, run_type="INITIAL_SEED", n_obs=None, half_width_80_dc=19.17, p33_dc=94.2, p90_dc=119.17)]
    past, warnings = build_past_frame(lines, [], BANK)
    assert past["ORIGIN_CYCLE"].tolist() == ["2025-12", "2025-11"] and len(warnings) == 1 and "2026-01" in warnings[0]
    assert past["IND_SD"].iloc[1] == pytest.approx(10.0, rel=0.01)


def test_totals_use_the_rate_of_their_run_and_can_drop_the_unlinked_receipts():
    """Past total of two currencies: forecast, real receipts at the rate of the run and deviation without U."""
    lines = [_line("2026-01", "2026-02"), _line("2026-01", "2026-02", ccy="USD", forecast=50.0, fx_rate_to_eur=0.9)]
    segs = [dict(run_id="r-2026-01", origin_cycle="2026-01", target_month="2026-02", horizon=1, segment="ALL_INCL_EUR", forecast_eur=145.0, ind_sd_eur=10.0, share_var_u=0.36)]
    with_u = build_past_frame(lines, segs, BANK)[0].set_index("SEGMENT").loc["ALL_INCL_EUR"]
    assert with_u["FORECAST"] == 145.0 and with_u["ACTUAL"] == pytest.approx(110.0 + 30.0 * 0.9) and with_u["IND_SD"] == 10.0
    without = build_past_frame(lines, segs, BANK, with_unlinked=False)[0].set_index("SEGMENT").loc["ALL_INCL_EUR"]
    assert without["FORECAST"] == pytest.approx(145.0 - 20.0 - 18.0) and without["IND_SD"] == pytest.approx(8.0)


def test_total_deviation_is_smaller_than_the_sum():
    """Two currencies with deviations 30 and 40 that do not move together: 50, not 70."""
    lines = pd.DataFrame([dict(TARGET_MONTH="2026-02", H=1, CCY=c, FX=1.0, TOTAL_EUR=100.0, SD_A=sd, SD_F_RATE=0.0, SD_F_VOL_B=0.0, SD_F_VOL_C=0.0, SD_F_TOT=0.0)
                          for c, sd in (("GBP", 30.0), ("USD", 40.0))])
    total = segment_rows(lines, {"TOTAL_FX_EUR": ["GBP", "USD"]}, {}).iloc[0]
    assert total["IND_SD"] == 50.0 and total["FORECAST"] == 200.0


def _store(cycle, variant="PLAN_ORG", forecast=1000.0, sd=100.0, target=None, with_unlinked=True) -> str:
    """Store a complete run with one EUR and one GBP line and its totals, calibrated like the pipeline does."""
    target = target or str(pd.Period(cycle, "M") + 1)
    past, _ = past_forecasts("DEMO", variant=variant, origin_cycle=cycle, calendar=_calendar(), bank_actuals=_bank(), with_unlinked=with_unlinked)
    rows = [dict(H=1, TARGET_MONTH=target, SEGMENT=s, FORECAST=f, IND_SD=sd) for s, f in (("EUR", forecast), ("GBP", forecast), ("ALL_INCL_EUR", 2 * forecast), ("TOTAL_FX_EUR", forecast))]
    bands = calibrate_cycle(pd.DataFrame(rows), past, origin_cycle=cycle, method="rms_student_t")
    line = lambda c: dict(target_month=target, horizon=1, bg="BG", currency=c, is_hedged_fx=c != "EUR", ai_open_invoices=forecast - 100, ai_open_orders=0.0,
                          ai_sales_plan=0.0, ai_unlinked_cash=100.0, ai_total_dc=forecast, ai_total_eur=forecast, fx_rate_to_eur=1.0, ind_sd_dc=sd,
                          share_var_a=0.64, share_var_f_rate=0.0, share_var_f_vol_b=0.0, share_var_f_vol_c=0.0, share_var_u=0.36,
                          confidence_tier="High", confidence_reason="-", **band_fields(bands[(1, c)]))
    return repo.save_new_forecast_run(
        run_meta=dict(origin_cycle=cycle, company_code="DEMO", bg="BG", variant=variant, band_method="rms_student_t", with_unlinked=with_unlinked,
                      cutoff_date=f"{cycle}-25", download_date=f"{cycle}-26", plan_role="HEADLINE", plan_snapshot_date=f"{cycle}-05", run_type="FULL_PIPELINE"),
        lines=[line("EUR"), line("GBP")], actor_user="t", actor_role="hedge_manager", sync_open_draft=False,
        segments=[segment_record(target, 1, s, sd, 0.36, bands[(1, s)]) for s in ("ALL_INCL_EUR", "TOTAL_FX_EUR")],
    )


def _calendar() -> pd.DataFrame:
    """Calendar of the synthetic cycles."""
    return pd.DataFrame([dict(ORIGIN_CYCLE=f"2026-{m:02d}", CUTOFF_DATE=pd.Timestamp(f"2026-{m:02d}-25"), DOWNLOAD_DATE=pd.NaT, CUTOFF_MODE="cut") for m in range(1, 8)])


def _bank() -> pd.DataFrame:
    """Receipts of both currencies, 20 % below the forecast."""
    return pd.DataFrame([dict(value_month=f"2026-{m:02d}", currency=c, actual_febep_dc=800.0) for m in range(1, 8) for c in ("EUR", "GBP")])


@pytest.fixture
def stored_cycles(monkeypatch):
    """Five consecutive cycles in an empty schema."""
    with get_engine().begin() as conn:
        ensure_schema(conn)
    from app.forecasting import recalibrate

    monkeypatch.setattr(recalibrate, "fetch_dp_cycle_calendar", lambda co: _calendar())
    monkeypatch.setattr(recalibrate, "fetch_dp_bank_actuals_monthly", lambda co: _bank())
    return [_store(f"2026-{m:02d}") for m in range(1, 6)]


def test_second_cycle_learns_from_the_first_in_an_empty_schema(stored_cycles):
    """The real receipts come from the bank table, so k leaves the default as soon as a cycle is closed."""
    sources = [repo.get_lines_of_runs([r])[0]["band_k_source"] for r in stored_cycles]
    assert sources[0] == "PRIOR" and sources[-1] != "PRIOR"


def test_recalibrating_gives_the_range_of_the_complete_run(stored_cycles):
    """Same past errors, same range: lines and totals."""
    result = run_recalibrate(origin_cycle="2026-05", company_code="DEMO")
    for read, cols in ((repo.get_lines_of_runs, ("p10_dc", "p33_dc", "p90_dc", "band_k_factor", "band_n_past_obs", "ind_sd_dc")),
                       (repo.get_segment_bands, ("p10_eur", "p33_eur", "p90_eur", "k_factor", "n_past_obs"))):
        for before, after in zip(read([stored_cycles[-1]]), read([result["run_id"]])):
            assert [after[c] for c in cols] == pytest.approx([before[c] for c in cols])


def test_recalibrating_without_unlinked_takes_them_out(stored_cycles):
    """Forecast 100 lower and 64 % of the variance."""
    result = run_recalibrate(origin_cycle="2026-05", company_code="DEMO", with_unlinked=False)
    line = repo.get_lines_of_runs([result["run_id"]])[0]
    assert line["ai_total_dc"] == 900.0 and line["ind_sd_dc"] == pytest.approx(80.0) and line["share_var_u"] == 0.0


def test_changing_the_variant_needs_a_complete_run(stored_cycles):
    """C0 cannot be rebuilt from stored totals."""
    with pytest.raises(ValueError, match="no complete run with variant C0"):
        run_recalibrate(origin_cycle="2026-05", company_code="DEMO", variant="C0")
    with pytest.raises(KeyError):
        run_recalibrate(origin_cycle="2027-01", company_code="DEMO")


def test_total_on_screen_uses_the_stored_range_or_says_it_is_approximate():
    """A P10 of 0 is a value; two runs or a run without totals add up the currencies."""
    from app.services.total_bands import bound, total_band

    line = lambda run, p10, p90: dict(run_id=run, horizon=1, ai_total_dc=100.0, p10_dc=p10, p90_dc=p90, fx_rate_to_eur=2.0)
    assert bound(line("a", 0.0, 150.0), "p10_dc") == 0.0 and bound(line("a", None, None), "p10_dc") == 100.0
    rows = [line("a", 0.0, 150.0), line("a", 50.0, 120.0)]
    assert total_band(rows, {}) == {"p10": 100.0, "p90": 540.0, "is_approximate": True}
    stored = {("a", 1): dict(p10_eur=250.0, p90_eur=450.0)}
    assert total_band(rows, stored) == {"p10": 250.0, "p90": 450.0, "is_approximate": False}
    assert total_band([*rows, line("b", 1.0, 2.0)], stored)["is_approximate"]
