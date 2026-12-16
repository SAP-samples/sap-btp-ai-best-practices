"""Cut-off dates: only calendar cycles count, the default rule and the refused cases.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_cutoffs.py -q
"""

from __future__ import annotations

import pandas as pd
import pytest

from app.forecasting.config import ForecastConfig, load_forecast_config
from app.forecasting.cutoffs import default_download_date, max_feasible_horizon, resolve_cutoffs

D = pd.Timestamp


def _calendar(*rows) -> pd.DataFrame:
    """Calendar rows (cycle, cut-off date, mode)."""
    return pd.DataFrame([dict(ORIGIN_CYCLE=c, CUTOFF_DATE=D(d), DOWNLOAD_DATE=pd.NaT, CUTOFF_MODE=m) for c, d, m in rows],
                        columns=["ORIGIN_CYCLE", "CUTOFF_DATE", "DOWNLOAD_DATE", "CUTOFF_MODE"])


CALENDAR = _calendar(("2025-01", "2025-01-27", "cut"), ("2026-05", "2026-05-26", "cut"), ("2026-06", "2026-06-25", "cut"), ("2026-08", "2026-08-24", "cut"))


def test_months_without_a_calendar_row_are_not_cut_offs():
    """July 2026 is not in the calendar: it must not appear as the last day of July."""
    plan = resolve_cutoffs(CALENDAR, "2026-08")
    assert pd.Period("2026-07", "M") not in plan.cutoff_map
    assert plan.cutoff == D("2026-08-24") and plan.download_date == "2026-08-25" and plan.warnings == []


def test_first_usable_cut_off():
    """Cut-offs before the first usable one are ignored; the frozen value is January 2025."""
    plan = resolve_cutoffs(CALENDAR, "2026-08", first_cut_month="2026-05")
    assert min(plan.cutoff_map) == pd.Period("2026-05", "M") and plan.max_horizon == 2
    assert load_forecast_config().first_cut_month == "2025-01" and ForecastConfig().first_cut_month is None


def test_horizon_limited_by_the_history():
    """Forecasting h months ahead needs a past cut-off whose month m + h is complete."""
    cuts = {pd.Period(m, "M"): D(f"{m}-25") for m in ("2025-01", "2025-02", "2025-03", "2025-04")}
    assert [max_feasible_horizon(cuts, pd.Period(m, "M")) for m in ("2025-01", "2025-02", "2025-03", "2025-04")] == [0, 0, 1, 2]
    with pytest.raises(RuntimeError, match="No past cut-off early enough"):
        resolve_cutoffs(CALENDAR, "2025-01")


@pytest.mark.parametrize(("cycle", "day"), [("2024-01", "2024-01-29"), ("2024-02", "2024-02-27"), ("2026-05", "2026-05-27")])
def test_default_download_is_two_working_days_before_the_close(cycle, day):
    """The rule gives the real download days of past cycles."""
    assert default_download_date(pd.Period(cycle, "M")) == D(day)


def test_new_cycle_without_row_uses_the_rule_and_says_so():
    """September 2026 is after the calendar: download on the 28th, cut-off on the 27th."""
    plan = resolve_cutoffs(CALENDAR, "2026-09")
    assert (plan.cutoff, plan.download_date) == (D("2026-09-27"), "2026-09-28") and "default rule" in plan.warnings[0]


def test_past_cycle_without_row_is_an_error_unless_the_date_is_given():
    """July 2026 is before the end of the calendar."""
    with pytest.raises(ValueError, match="not in the cycle calendar"):
        resolve_cutoffs(CALENDAR, "2026-07")
    assert resolve_cutoffs(CALENDAR, "2026-07", cutoff_date="2026-07-27").cutoff == D("2026-07-27")


def test_refused_cut_offs():
    """Last day of the month, month-end mode and a date of another month."""
    with pytest.raises(RuntimeError, match="last day of the month"):
        resolve_cutoffs(CALENDAR, "2026-07", cutoff_date="2026-07-31")
    with pytest.raises(RuntimeError, match="last day of the month"):
        resolve_cutoffs(_calendar(("2026-05", "2026-05-26", "cut"), ("2026-06", "2026-06-25", "eom")), "2026-06")
    with pytest.raises(ValueError, match="not in cycle month"):
        resolve_cutoffs(CALENDAR, "2026-07", cutoff_date="2026-08-02")
