"""Errors of the AI and of the current process: same months, with and without netting the currencies.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_metrics.py -q
"""

from __future__ import annotations

import pytest

from app.forecasting.cutoffs import is_month_end_cutoff
from app.services.alerts_service import build_risk_alerts
from app.services.metrics_service import compare_forecasts


def _cell(month, actual, ai, other):
    """One month and currency."""
    return {"month": month, "actual": actual, "ai": ai, "other": other}


def test_errors_of_opposite_sign_do_not_hide_each_other():
    """+10 and -10 in two currencies: 0 % netted, 10 % by currency; too much cash counts double."""
    ai, other = compare_forecasts([_cell("2026-01", 100.0, 110.0, 120.0), _cell("2026-01", 100.0, 90.0, 120.0)])
    assert (ai["wape_pct"], ai["wape_by_currency_pct"]) == (0.0, 10.0)
    assert ai["asym_cost_by_currency"] == pytest.approx((2 * 10 + 10) / 200)
    assert (other["wape_pct"], other["wape_by_currency_pct"]) == (20.0, 20.0)
    assert (ai["accuracy_band"], ai["accuracy_band_by_currency"], other["accuracy_band_by_currency"]) == ("good", "good", "watch")


def test_only_months_with_both_forecasts_count():
    """A month without the current process, or with one of its currencies missing, counts for neither."""
    cells = [
        _cell("2026-01", 100.0, 110.0, 130.0),
        _cell("2026-02", 100.0, 500.0, None),
        _cell("2026-03", 100.0, 500.0, 100.0),
        _cell("2026-03", 100.0, 500.0, None),
        _cell("2026-04", None, 100.0, 100.0),
    ]
    ai, other = compare_forecasts(cells)
    assert ai["matched_months"] == other["matched_months"] == 1
    assert (ai["n_months"], ai["wape_by_currency_pct"], other["wape_by_currency_pct"]) == (1, 10.0, 30.0)


def test_a_currency_without_receipts_still_has_an_error():
    """The bank received nothing in one currency: its forecast counts in full."""
    ai, _ = compare_forecasts([_cell("2026-01", 100.0, 100.0, 100.0), _cell("2026-01", 0.0, 20.0, 0.0)])
    assert ai["wape_by_currency_pct"] == 20.0


def test_without_the_current_process_the_ai_is_measured_alone():
    """No month has the other forecast: all the closed months, and no figures of the other one."""
    ai, other = compare_forecasts([_cell("2026-01", 100.0, 110.0, None), _cell("2026-02", 100.0, 120.0, None)])
    assert (ai["matched_months"], ai["n_months"], ai["wape_by_currency_pct"]) == (0, 2, 15.0)
    assert (other["n_months"], other["wape_pct"], other["wape_by_currency_pct"]) == (0, None, None)


@pytest.mark.parametrize(("day", "expected"), [("2026-07-31", True), ("2026-08-24", False), ("2026-02-28", True)])
def test_month_end_cut_offs(day, expected):
    """The last day of a month is the older model."""
    assert is_month_end_cutoff(day) is expected


def test_alerts_ignore_the_month_end_model_and_other_companies():
    """Three bad months raise the drift alert only when they belong to this company and to the compared model."""

    def history(**extra):
        row = {"currency": "GBP", "company_code": "DEMO", "actual_febep_dc": 100.0, "ai_total_dc": 200.0, "is_month_end_model": False}
        return [{**row, **extra} for _ in range(3)]

    run = {"origin_cycle": "2026-08", "company_code": "DEMO", "plan_role": "HEADLINE", "cutoff_date": "2026-08-24"}
    line = {
        "currency": "GBP", "ai_total_dc": 100.0, "ai_total_eur": 120.0, "fx_rate_to_eur": 1.2, "p10_dc": 95.0, "p90_dc": 105.0,
        "half_width_80_dc": 5.0, "is_hedged_fx": True, "confidence_tier": "High", "confidence_reason": "",
    }

    def categories(rows):
        return [a["category"] for a in build_risk_alerts(run=run, h1_lines=[line], submission=None, all_h1_history=rows)]

    assert "OVERHEDGING_DRIFT" in categories(history())
    assert "OVERHEDGING_DRIFT" not in categories(history(is_month_end_model=True))
    assert "OVERHEDGING_DRIFT" not in categories(history(company_code="OTHR"))
