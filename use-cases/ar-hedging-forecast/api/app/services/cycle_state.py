"""Whether a cycle is open for work, shared by the screens, the alerts and the assistant."""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..db.cycle_state import CLOSED_NOT_SUBMITTED, CLOSED_STATUSES


def is_cycle_open(run: Dict[str, Any], submission: Optional[Dict[str, Any]]) -> bool:
    """Whether the month a cycle forecasts is still to come.

    Args:
        run: run of the cycle.
        submission: current submission as the repository returns it, if any.

    Returns:
        False when the cycle is closed in the bank or by its status.
    """
    if submission is not None:
        return not submission["cycle_closed"] and submission["status"] not in CLOSED_STATUSES
    return run.get("run_type") != "HISTORICAL_AI_ONLY"


def sent_lines(submission: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Lines of a submission by currency, for comparisons with the bank.

    A draft that was never sent before its month closed is not a forecast of the Business Partner.

    Args:
        submission: current submission, if any.

    Returns:
        {currency: line}; empty without submission or when it was never sent.
    """
    if submission is None or submission["status"] == CLOSED_NOT_SUBMITTED:
        return {}
    return {ln["currency"]: ln for ln in submission["lines"]}
