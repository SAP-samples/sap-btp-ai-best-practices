"""Which forecast cycles are closed.

A cycle forecasts the next month. It is closed when that month is closed in the bank: its receipts are complete,
so there is nothing left to forecast or to hedge. The submission that was never sent stays in the database as it
is; it is shown as ``CLOSED_NOT_SUBMITTED`` and can no longer be changed. Nothing is written to close a cycle.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Set

import pandas as pd

from ..forecasting.calibration import closed_months
from ..forecasting.hana_sources import fetch_data_until, fetch_dp_bank_actuals_monthly

CLOSED_NOT_SUBMITTED = "CLOSED_NOT_SUBMITTED"
CLOSED_STATUSES = ("CLOSED_HISTORICAL", "CLOSED_AI_ONLY", CLOSED_NOT_SUBMITTED)
UNSENT_STATUSES = ("DRAFT", "CHANGES_REQUESTED")


class CycleClosedError(ValueError):
    """A submission of a closed cycle cannot be changed."""


def closed_cycles(company_code: str) -> Set[str]:
    """Cycles of a company code whose next month is closed in the bank.

    Args:
        company_code: company code.

    Returns:
        Cycles ``YYYY-MM``.
    """
    months = closed_months(fetch_dp_bank_actuals_monthly(company_code), fetch_data_until(company_code))
    return {str(pd.Period(m, "M") - 1) for m in months}


def refuse_closed_cycle(submission: Dict[str, Any]) -> None:
    """Stop a change of a submission whose cycle is closed.

    Args:
        submission: row of ``ARCF_SUBMISSIONS``.

    Raises:
        CycleClosedError: the cycle is closed.
    """
    cycle = str(submission["origin_cycle"])
    if cycle in closed_cycles(str(submission["company_code"])):
        raise CycleClosedError(f"Cycle {cycle} is closed: the bank receipts of {pd.Period(cycle, 'M') + 1} are complete.")


def with_cycle_state(submissions: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Add the state of the cycle to submissions that were just read.

    Args:
        submissions: rows of ``ARCF_SUBMISSIONS``; they are changed in place.

    Returns:
        The same rows with ``cycle_closed`` and ``stored_status``. The ``status`` of an unsent submission of a
        closed cycle is ``CLOSED_NOT_SUBMITTED``.
    """
    rows = list(submissions)
    closed = {co: closed_cycles(co) for co in {str(s["company_code"]) for s in rows}}
    for s in rows:
        s["cycle_closed"] = str(s["origin_cycle"]) in closed[str(s["company_code"])]
        s["stored_status"] = s["status"]
        if s["cycle_closed"] and s["status"] in UNSENT_STATUSES:
            s["status"] = CLOSED_NOT_SUBMITTED
    return rows
