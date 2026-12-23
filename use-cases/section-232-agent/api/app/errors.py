"""Client-safe error messages with correlation ids (finding #59, CWE-209).

Exception text from libraries (HANA driver, LLM SDKs, pandas, PDF parsers)
can contain SQL, server paths, host names or provider response bodies. Such
text must not reach API clients or be stored where the UI shows it. This
module turns an exception into a message that is safe to return:

- Validation errors raised by this application's own code (``ValueError`` or
  ``LookupError`` whose innermost frame lies inside the ``app`` package) keep
  their message: those texts are written for users ("Item X was not found").
- Anything else becomes a fixed text with the exception class and a short
  random error id. The full exception, with traceback, is logged once with
  that id, so support can find it from what the user reports.

Example:
    >>> message = client_error_message(exc, action="Classification", log=logger)
    'Classification failed (TimeoutError, error id 3f9c1a2b7d4e). Details are in the server log.'
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Optional

# Root folder of the application package; exceptions raised by files below it
# are this application's own.
_APP_ROOT = Path(__file__).resolve().parent
# Upper bound for messages returned as-is, so a huge message cannot bloat
# responses or stored job rows.
MAX_CLIENT_MESSAGE_CHARS = 500


def new_error_id() -> str:
    """Return a short random id that links a client message to a log entry."""
    return uuid.uuid4().hex[:12]


def _raised_by_application(exc: BaseException) -> bool:
    """Return whether the innermost traceback frame of ``exc`` is in ``app/``.

    Input: an exception that was raised (it has a traceback). Returns False
    for exceptions without a traceback or raised inside a library.
    """
    traceback = exc.__traceback__
    if traceback is None:
        return False
    while traceback.tb_next is not None:
        traceback = traceback.tb_next
    try:
        return Path(traceback.tb_frame.f_code.co_filename).resolve().is_relative_to(_APP_ROOT)
    except (OSError, ValueError):
        return False


def _message_text(exc: BaseException) -> str:
    """Return the readable message of ``exc`` (``KeyError`` without quotes)."""
    if isinstance(exc, KeyError) and exc.args:
        return str(exc.args[0])
    return str(exc)


def is_client_safe(exc: BaseException) -> bool:
    """Return whether the message of ``exc`` may be shown to clients.

    True only for ``ValueError``/``LookupError`` raised by this application.
    """
    return isinstance(exc, (ValueError, LookupError)) and _raised_by_application(exc)


def client_error_message(
    exc: BaseException,
    *,
    action: str,
    log: Optional[logging.Logger] = None,
) -> str:
    """Return a message about ``exc`` that is safe to return or store.

    Inputs:
        exc: The exception that was caught.
        action: What failed, for the generic text (e.g. "Classification").
        log: Logger for the full exception; defaults to this module's logger.

    Returns:
        The application's own validation message (truncated to
        ``MAX_CLIENT_MESSAGE_CHARS``), or a fixed text with the exception
        class and an error id. In the second case the exception is logged
        with its traceback and the same id.
    """
    if is_client_safe(exc):
        return _message_text(exc)[:MAX_CLIENT_MESSAGE_CHARS]
    error_id = new_error_id()
    (log or logger).error(
        "%s failed (error_id=%s): %s", action, error_id, type(exc).__name__, exc_info=exc
    )
    return (
        f"{action} failed ({type(exc).__name__}, error id {error_id}). "
        "Details are in the server log."
    )


logger = logging.getLogger(__name__)
