"""Domain errors raised by service functions.

Services do not know about HTTP. They raise these errors and each caller maps
them to its own channel: routers turn ``NotFoundError`` into HTTP 404, and the
AI agent tools turn it into an ``{"error": ...}`` tool payload.
"""

from __future__ import annotations


class NotFoundError(LookupError):
    """The requested cycle, currency, submission or entity does not exist."""
