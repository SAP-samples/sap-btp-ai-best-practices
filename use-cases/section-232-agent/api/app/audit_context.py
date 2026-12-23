"""Request-scoped identity of the caller, for audit columns in the data stores.

:func:`app.security.require_user` validates the caller (XSUAA JWT, the fixed
``local-developer`` in local mode, or ``public`` in the public showcase) and
records the user id here with :func:`set_current_actor`. Stores that write
audit columns (for example ``REVIEWED_BY`` on Section 232 draft rules or
``SUBMITTED_BY`` on classification jobs) read it with
:func:`current_actor_id`, so the identity never comes from client input and
does not have to be threaded through every service method.

The value lives in a :class:`contextvars.ContextVar`: each request has its own
value, and it is copied into ``asyncio.to_thread`` / threadpool calls made by
that request. Background workers (the classification job loop) have no
actor, so :func:`current_actor_id` returns ``None`` there.

Example:
    >>> token = set_current_actor("jane.doe@example.com")
    >>> current_actor_id()
    'jane.doe@example.com'
    >>> reset_current_actor(token)
"""

from __future__ import annotations

from contextvars import ContextVar, Token

# Maximum stored length of an actor id (matches the NVARCHAR(256) audit columns).
ACTOR_ID_MAX_LENGTH = 256

_current_actor: ContextVar[str | None] = ContextVar("current_actor", default=None)


def set_current_actor(user_id: str | None) -> Token:
    """Record the validated caller for the current request.

    Args:
        user_id: Validated user id, or None to clear it.

    Returns:
        Token for :func:`reset_current_actor`.
    """
    value = (user_id or "").strip()[:ACTOR_ID_MAX_LENGTH] or None
    return _current_actor.set(value)


def reset_current_actor(token: Token) -> None:
    """Restore the previous actor (used by tests and scoped helpers).

    Args:
        token: Token returned by :func:`set_current_actor`.
    """
    _current_actor.reset(token)


def current_actor_id() -> str | None:
    """Return the validated caller of the current request, if any.

    Returns:
        The user id, or None outside a request (background jobs, scripts).
    """
    return _current_actor.get()
