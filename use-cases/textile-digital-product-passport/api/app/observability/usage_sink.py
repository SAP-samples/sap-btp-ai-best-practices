"""Optional sink for persisting LLM usage events beyond stdout.

``emit_llm_usage_event`` always prints its event to stdout (the stable schema
that SAP Cloud Logging consumes). This module lets the application *also* route
each event to a durable store — a HANA table, in our case — without coupling the
logging function to a database.

The contract is deliberately minimal and defensive:

- A single process-wide sink callable is registered at startup
  (``register_usage_sink``) and invoked after the event is printed
  (``dispatch_usage_event``).
- Dispatch is best-effort: any exception the sink raises is swallowed and
  logged, so a database hiccup can never break an LLM request or corrupt the
  stdout event that dashboards depend on.

Keeping this in its own module (rather than inside ``llm_usage_logging``) means
the logging module stays free of any repository/database import.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Mapping, Optional

logger = logging.getLogger(__name__)

UsageSink = Callable[[Mapping[str, Any]], None]

_sink: Optional[UsageSink] = None


def register_usage_sink(sink: Optional[UsageSink]) -> None:
    """Register (or clear) the process-wide LLM usage sink.

    Args:
        sink: Callable invoked with each emitted usage event mapping, or None to
            disable persistence (stdout logging continues regardless).
    """

    global _sink
    _sink = sink


def dispatch_usage_event(event: Mapping[str, Any]) -> None:
    """Send one usage event to the registered sink, best-effort.

    Never raises: a failing sink is logged and ignored so logging and the
    request path are unaffected.

    Args:
        event: The event mapping produced by ``emit_llm_usage_event``.
    """

    sink = _sink
    if sink is None:
        return
    try:
        sink(event)
    except Exception:  # pragma: no cover - defensive, exercised via logging
        logger.exception("LLM usage sink failed; event persisted to stdout only")
