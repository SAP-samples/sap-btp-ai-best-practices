"""Caller-safe error messages for background jobs.

Import, quality-report and batch-export jobs store an ``error_message`` that
the job-status endpoints return to the caller. Before, that was
``str(error)``: database driver errors, SDK errors and stack details (host
names, SQL, file paths, provider responses) could reach the browser.

:func:`public_error_message` keeps the message only for errors that are meant
for the caller (validation problems the user can fix) and replaces everything
else with a generic text plus a short reference id. The full exception stays
in the application log (the callers log it with ``logger.exception``), and the
reference id is logged next to it so operators can find it.

Usage:
    try:
        ...
    except Exception as error:
        logger.exception("Import %s failed", import_id)
        repository.complete_import(..., error_message=public_error_message(error, "Import"))
"""

from __future__ import annotations

import logging
import re
import uuid

logger = logging.getLogger(__name__)

# Maximum stored length of a caller-facing message.
MAX_MESSAGE_LENGTH = 1000

# Absolute filesystem paths (two or more segments) that are not part of a URL
# or IRI: "/tmp/dpp-kg-upload-x/file.xlsx" -> "<path>".
_FILE_PATH = re.compile(r"(?<![:/\w])/(?:[\w.@-]+/)+[\w.@-]*")


class UserFacingJobError(Exception):
    """Base class for job errors whose message is written for the caller.

    Raise a subclass (or this class) when the message tells the user what to
    do and contains no internal detail.
    """


class UploadUnavailableError(UserFacingJobError, FileNotFoundError):
    """The staged upload of a job is gone (for example after a restart)."""


def _is_caller_error(error: BaseException) -> bool:
    """Return True for errors whose message is meant for the caller.

    ``ValueError`` covers the application's own input validation (bundle,
    contract, PDF and selection checks) and value-free binding errors.
    """

    return isinstance(error, (UserFacingJobError, ValueError))


def public_error_message(error: BaseException, operation: str) -> str:
    """Return the message a job stores for its callers.

    Args:
        error: The exception that ended the job (or one item of it).
        operation: Human-readable name of the operation, for example
            ``"Import"``, ``"Quality report extraction"``, ``"Batch export"``.

    Returns:
        The error's own message (file paths masked, length capped) for
        caller errors; otherwise ``"<operation> failed (reference <id>).
        Details are in the application log."``.
    """

    if _is_caller_error(error):
        message = _FILE_PATH.sub("<path>", str(error)).strip()
        if message:
            return message[:MAX_MESSAGE_LENGTH]
    reference = uuid.uuid4().hex[:12]
    logger.error(
        "job_error reference=%s operation=%s error_type=%s",
        reference,
        operation,
        type(error).__name__,
    )
    return f"{operation} failed (reference {reference}). Details are in the application log."
