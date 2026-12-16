"""Range of the totals over several currencies, for the screens and the audit.

The range of a total is stored with its run (``ARCF_FORECAST_SEGMENT_BANDS``). Runs made before that table
existed only have the ranges of each currency; their total range is the sum of those, which is too wide, so
it is marked as approximate.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence, Tuple

from ..db import repository as repo
from ..forecasting.segments import SEGMENT_ALL, SEGMENT_HEDGED

SEGMENT_OF_VIEW = {"hedged_fx": SEGMENT_HEDGED, "ALL_FX": SEGMENT_HEDGED, "all_incl_eur": SEGMENT_ALL, "ALL_INCL_EUR": SEGMENT_ALL}


def stored_total_bands(run_ids: Iterable[str], view: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Stored ranges of one total.

    Args:
        run_ids: runs on screen.
        view: ``hedged_fx`` / ``ALL_FX`` or ``all_incl_eur`` / ``ALL_INCL_EUR``.

    Returns:
        {(run id, months ahead): row of ``ARCF_FORECAST_SEGMENT_BANDS``}.
    """
    segment = SEGMENT_OF_VIEW[view]
    rows = repo.get_segment_bands(sorted(set(run_ids)))
    return {(r["run_id"], int(r["horizon"])): r for r in rows if r["segment"] == segment}


def bound(line: Dict[str, Any], name: str) -> float:
    """Bound of a line's range in document currency; the forecast when the line has no range.

    Args:
        line: forecast line.
        name: ``p10_dc`` or ``p90_dc``.

    Returns:
        The bound. A bound of 0 is a value, not a missing one.
    """
    value = line.get(name)
    return float(line["ai_total_dc"] if value is None else value)


def total_band(lines: Sequence[Dict[str, Any]], stored: Dict[Tuple[str, int], Dict[str, Any]]) -> Dict[str, Any]:
    """Range of a total in EUR.

    Args:
        lines: lines of the total, all of the same month ahead.
        stored: ``stored_total_bands`` output.

    Returns:
        ``p10``, ``p90`` and ``is_approximate``. The stored range is used when all the lines belong to one
        run that has it; otherwise the ranges of the currencies are added up.
    """
    runs = {(ln["run_id"], int(ln["horizon"])) for ln in lines}
    own = stored.get(next(iter(runs))) if len(runs) == 1 else None
    if own is not None:
        return {"p10": float(own["p10_eur"]), "p90": float(own["p90_eur"]), "is_approximate": False}
    sums: List[float] = [
        round(sum(bound(ln, name) * float(ln["fx_rate_to_eur"]) for ln in lines), 2) for name in ("p10_dc", "p90_dc")
    ]
    return {"p10": sums[0], "p90": sums[1], "is_approximate": True}
