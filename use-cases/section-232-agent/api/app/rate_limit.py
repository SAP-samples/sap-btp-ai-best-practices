"""Per-user rate limits for expensive API routes (LLM jobs and uploads).

Without limits, one signed-in user (or the shared anonymous user ``public`` in
the showcase) could start an unbounded number of LLM analyses and spend AI
Core budget or exhaust the API. Two FastAPI dependencies enforce sliding
windows keyed on the **validated** user id from :func:`app.security.require_user`
(never on client headers):

* :data:`limit_llm_calls` - calls that start LLM work or classification jobs:
  ``rate_limit_llm_per_minute`` and ``rate_limit_llm_per_day``.
* :data:`limit_uploads` - file uploads and document assignments:
  ``rate_limit_uploads_per_minute``.

Limits come from :mod:`app.services.metal_composition.limits` and answer 429
with ``Retry-After``. Counters live in memory, which is exact for the single
API instance of each deployment; running several API instances would need a
shared (HANA-backed) counter.

Example:
    >>> @router.post("/items/predict", dependencies=[Depends(limit_llm_calls)])  # doctest: +SKIP
    ... def predict_item(...): ...
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from typing import Callable, Deque, Dict, Sequence, Tuple

from fastapi import Depends, HTTPException, Request, status

from .security import AuthenticatedUser, require_user
from .services.metal_composition.limits import ResourceLimits, get_resource_limits

logger = logging.getLogger(__name__)

MINUTE = 60.0
DAY = 24 * 60 * 60.0


class SlidingWindowLimiter:
    """Thread-safe sliding-window counters per (bucket, user, window).

    Args:
        clock: Time source in seconds (tests pass a fake clock).
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        """Create empty counters."""
        self._clock = clock
        self._lock = threading.Lock()
        self._events: Dict[Tuple[str, str, float], Deque[float]] = {}

    def hit(self, bucket: str, user_id: str, windows: Sequence[Tuple[float, int]]) -> float | None:
        """Record one call if every window still has room.

        Args:
            bucket: Name of the limited route group.
            user_id: Validated user id.
            windows: ``(window_seconds, max_calls)`` pairs.

        Returns:
            None when the call is allowed (and counted), otherwise the number
            of seconds until the fullest window frees a slot.
        """
        now = self._clock()
        with self._lock:
            queues = []
            for window_seconds, max_calls in windows:
                queue = self._events.setdefault((bucket, user_id, window_seconds), deque())
                while queue and queue[0] <= now - window_seconds:
                    queue.popleft()
                if len(queue) >= max_calls:
                    return max(1.0, queue[0] + window_seconds - now)
                queues.append(queue)
            for queue in queues:
                queue.append(now)
            return None

    def reset(self) -> None:
        """Forget every counter (tests)."""
        with self._lock:
            self._events.clear()


LIMITER = SlidingWindowLimiter()


def _enforce(request: Request, user: AuthenticatedUser, bucket: str, windows: Sequence[Tuple[float, int]]) -> None:
    """Raise 429 when ``user`` exceeded a window of ``bucket``.

    Args:
        request: Incoming request (method and path are logged).
        user: Validated caller.
        bucket: Route group name.
        windows: ``(window_seconds, max_calls)`` pairs.

    Raises:
        HTTPException: 429 with ``Retry-After``.
    """
    retry_after = LIMITER.hit(bucket, user.user_id, windows)
    if retry_after is None:
        return
    logger.warning(
        "security_event action=rate_limited bucket=%s user=%s method=%s path=%s",
        bucket,
        user.user_id,
        request.method,
        request.url.path,
    )
    raise HTTPException(
        status.HTTP_429_TOO_MANY_REQUESTS,
        "Too many requests. Please wait before trying again.",
        headers={"Retry-After": str(int(math.ceil(retry_after)))},
    )


def _llm_windows(limits: ResourceLimits) -> Sequence[Tuple[float, int]]:
    """Return the LLM windows (per minute and per day)."""
    return ((MINUTE, limits.rate_limit_llm_per_minute), (DAY, limits.rate_limit_llm_per_day))


async def limit_llm_calls(request: Request, user: AuthenticatedUser = Depends(require_user)) -> None:
    """Dependency for routes that start LLM work or classification jobs."""
    _enforce(request, user, "llm", _llm_windows(get_resource_limits()))


async def limit_uploads(request: Request, user: AuthenticatedUser = Depends(require_user)) -> None:
    """Dependency for upload and document-assignment routes."""
    _enforce(request, user, "uploads", ((MINUTE, get_resource_limits().rate_limit_uploads_per_minute),))
