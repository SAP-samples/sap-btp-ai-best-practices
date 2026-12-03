"""Solver deadline shared by the run worker and the frontier paths.

A run has a total wall time (``ExecutionBudget.wall_time_seconds``). The
supervisor kills the solve process when it is exceeded, which used to lose all
the work done so far. The solve process now receives a *deadline*: a
``time.monotonic()`` value, earlier than the wall time by a publication
reserve. When the deadline passes, the frontier paths stop searching, finish
their cheap steps (portfolio masters) and return what they found, marked
``time_limited``. The run is then published as a completed, partial result.

Phases that cannot be cut (candidate generation, the joint model build) are not
interrupted. If no usable result exists when the deadline passes,
``TimeLimitReached`` is raised and the run fails with the failure type
``wall_time_limit``.

Example::

    deadline = deadline_after(1800)        # 30 minutes from now
    if passed(deadline):
        ...
    limit = clamp_seconds(120.0, deadline)  # at most the remaining time
"""

from __future__ import annotations

import time

# Publication reserve: building the result bundle (point validation) and writing
# it to HANA. Measured publication on Cloud Foundry: 20-32 s for 30 points; the
# reserve also covers bundle validation and slower landscapes.
PUBLICATION_RESERVE_MIN_SECONDS = 300.0
PUBLICATION_RESERVE_MAX_SECONDS = 900.0
PUBLICATION_RESERVE_SHARE = 0.10


class TimeLimitReached(RuntimeError):
    """The run deadline passed before any publishable result existed."""


def _clock() -> float:
    """Monotonic clock (a function so tests can replace it)."""
    return time.monotonic()


def now() -> float:
    """Current time on the deadline clock (``time.monotonic()`` in production)."""
    return _clock()


def deadline_after(seconds: float) -> float:
    """Return the deadline ``seconds`` from now on the monotonic clock."""
    return _clock() + seconds


def remaining(deadline: float | None) -> float:
    """Seconds left before ``deadline`` (infinite without a deadline, never negative)."""
    if deadline is None:
        return float("inf")
    return max(deadline - _clock(), 0.0)


def passed(deadline: float | None) -> bool:
    """Whether ``deadline`` is set and already reached."""
    return deadline is not None and _clock() >= deadline


def clamp_seconds(seconds: float, deadline: float | None, floor: float = 1.0) -> float:
    """Limit a solver time limit to the time left, keeping at least ``floor`` seconds.

    The floor lets a solve that must run (an anchor) still return its MIP start.
    """
    return max(min(seconds, remaining(deadline)), floor)


def publication_reserve_seconds(wall_time_seconds: float) -> float:
    """Time kept free at the end of a run to build and publish its results.

    10 % of the wall time, between 5 and 15 minutes, and never more than half the
    wall time (short test budgets).

    Args:
        wall_time_seconds: The run's total wall time.

    Returns:
        Reserve in seconds.
    """
    reserve = min(max(PUBLICATION_RESERVE_SHARE * wall_time_seconds, PUBLICATION_RESERVE_MIN_SECONDS),
                  PUBLICATION_RESERVE_MAX_SECONDS)
    return min(reserve, 0.5 * wall_time_seconds)
