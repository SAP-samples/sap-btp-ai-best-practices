"""Cut-off dates: which day a cycle is forecast on and which past days the models learn from.

Only the cycles of the calendar (``ARCF_DP_CYCLE_CALENDAR``) are cut-offs. A month without a calendar row is
not filled in: its data was never read on a day of that month, so it is not a cut-off.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

WORKING_DAYS_BEFORE_CLOSE = 2  # days between the download and the last working day of the month


@dataclass(frozen=True)
class CutoffPlan:
    """Cut-offs of one forecast.

    Attributes:
        cutoff_map: cut-off per cycle, from the first usable one to the current one.
        cutoff: cut-off day of the current cycle.
        download_date: day the data was downloaded (``YYYY-MM-DD``).
        max_horizon: months ahead that the past cut-offs can teach.
        warnings: plain messages for the audit trail.
    """

    cutoff_map: Dict[pd.Period, pd.Timestamp]
    cutoff: pd.Timestamp
    download_date: str
    max_horizon: int
    warnings: List[str] = field(default_factory=list)


def default_download_date(cycle: pd.Period) -> pd.Timestamp:
    """Download day of a cycle without a calendar row: two working days before the month closes.

    Args:
        cycle: cycle month.

    Returns:
        The day.
    """
    last_working_day = cycle.end_time.normalize() + pd.Timedelta(days=1) - pd.offsets.BDay(1)
    return last_working_day - pd.offsets.BDay(WORKING_DAYS_BEFORE_CLOSE)


def max_feasible_horizon(cutoff_map: Dict[pd.Period, pd.Timestamp], cycle: pd.Period) -> int:
    """Largest number of months ahead that the cut-off history can teach.

    Forecasting month s + h needs a past cut-off m whose month m + h is already complete, that is
    ``m <= s - h - 1``.

    Args:
        cutoff_map: usable cut-offs, the current one included.
        cycle: cycle month s.

    Returns:
        0 when there is no usable past cut-off.
    """
    past = [m for m in cutoff_map if m < cycle]
    return max(0, cycle.ordinal - min(past).ordinal - 1) if past else 0


def resolve_cutoffs(
    calendar: pd.DataFrame, origin_cycle: str, cutoff_date: Optional[str] = None, first_cut_month: Optional[str] = None
) -> CutoffPlan:
    """Cut-offs of one forecast from the cycle calendar.

    Args:
        calendar: rows with ORIGIN_CYCLE, CUTOFF_DATE, DOWNLOAD_DATE, CUTOFF_MODE.
        origin_cycle: cycle month ``YYYY-MM``.
        cutoff_date: explicit cut-off day, which wins over the calendar.
        first_cut_month: first cycle the models may learn from.

    Returns:
        The cut-offs.

    Raises:
        ValueError: no calendar row for an already past cycle, or a cut-off outside its month.
        RuntimeError: cut-off on the last day of the month, or no past cut-off early enough.
    """
    cycle = pd.Period(origin_cycle, "M")
    cuts: Dict[pd.Period, pd.Timestamp] = {}
    downloads: Dict[pd.Period, pd.Timestamp] = {}
    modes: Dict[pd.Period, str] = {}
    for r in calendar.itertuples(index=False):
        if pd.notna(r.CUTOFF_DATE):
            month = pd.Period(str(r.ORIGIN_CYCLE)[:7], "M")
            cuts[month] = pd.Timestamp(r.CUTOFF_DATE).normalize()
            downloads[month] = pd.Timestamp(r.DOWNLOAD_DATE) if pd.notna(r.DOWNLOAD_DATE) else cuts[month] + pd.Timedelta(days=1)
            modes[month] = str(r.CUTOFF_MODE or "cut").lower()

    warnings: List[str] = []
    if cutoff_date:
        cutoff, download, mode = pd.Timestamp(cutoff_date).normalize(), None, "cut"
    elif cycle in cuts:
        cutoff, download, mode = cuts[cycle], downloads[cycle], modes[cycle]
    elif cuts and cycle < max(cuts):
        raise ValueError(f"Cycle {origin_cycle} is not in the cycle calendar. Add it or give its cut-off date.")
    else:
        download, mode = default_download_date(cycle), "cut"
        cutoff = download - pd.Timedelta(days=1)
        warnings.append(f"Cycle {origin_cycle} is not in the calendar; cut-off {cutoff.date()} taken from the default rule.")
    if pd.Period(cutoff, "M") != cycle:
        raise ValueError(f"Cut-off {cutoff.date()} is not in cycle month {origin_cycle}.")
    if mode == "eom" or cutoff == cycle.end_time.normalize():
        raise RuntimeError(
            f"The cut-off of cycle {origin_cycle} is the last day of the month ({cutoff.date()}). "
            "The models are only validated for a cut-off before month end."
        )
    first = pd.Period(first_cut_month, "M") if first_cut_month else None
    usable = {m: ts for m, ts in sorted(cuts.items()) if m < cycle and (first is None or m >= first)}
    usable[cycle] = cutoff
    horizon = max_feasible_horizon(usable, cycle)
    if horizon < 1:
        raise RuntimeError(f"No past cut-off early enough to forecast cycle {origin_cycle}.")
    download_date = (download if download is not None else cutoff + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return CutoffPlan(usable, cutoff, download_date, horizon, warnings)


def is_month_end_cutoff(cutoff_date: object) -> bool:
    """Whether a cut-off is the last day of a month: the older month-end model, which is not compared with the rest.

    Args:
        cutoff_date: cut-off day of a run.

    Returns:
        True for the last day of a month; the cut-off rule (two working days before the close) never gives it.
    """
    day = pd.Timestamp(cutoff_date)
    return bool(day.is_month_end)
