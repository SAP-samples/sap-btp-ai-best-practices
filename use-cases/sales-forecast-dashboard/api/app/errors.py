"""Safe error responses for the API.

Exception texts can contain internal paths, SQL, HANA object names or
credential fragments. They are written to the server log only; the client
gets a generic message plus a short random reference id that support can find
in the log (findings F22-02406, F22-02410, F22-02432).

Example:
    >>> try:
    ...     run_pipeline()
    ... except Exception as error:
    ...     raise internal_error("Training failed", logger, error)
"""

from __future__ import annotations

import logging
import uuid

from fastapi import HTTPException


def new_error_reference() -> str:
    """Return a short random id that links a client error to its log line.

    Returns:
        str: 12 lowercase hex characters.
    """
    return uuid.uuid4().hex[:12]


def log_error(logger: logging.Logger, message: str, error: BaseException) -> str:
    """Log an exception with a new reference id and return the id.

    Args:
        logger: Logger of the calling module.
        message: Short description of the failed operation.
        error: The exception (its text and traceback go to the log only).

    Returns:
        str: The reference id written to the log line.
    """
    reference = new_error_reference()
    logger.error("%s (reference %s): %s", message, reference, error, exc_info=error)
    return reference


def internal_error(
    public_message: str,
    logger: logging.Logger,
    error: BaseException,
    status_code: int = 500,
) -> HTTPException:
    """Log an exception and build a client error without its details.

    Args:
        public_message: Generic text for the client, e.g. "Training failed".
        logger: Logger of the calling module.
        error: The exception; never included in the response.
        status_code: HTTP status to return (default 500).

    Returns:
        HTTPException: ``detail`` = ``"<public_message> (reference <id>)"``.
    """
    reference = log_error(logger, public_message, error)
    return HTTPException(status_code=status_code, detail=f"{public_message} (reference {reference})")
