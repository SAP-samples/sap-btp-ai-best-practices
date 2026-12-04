"""Shared API-key authentication for internal DPP endpoints."""

from __future__ import annotations

import secrets

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.config import get_settings

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


async def get_api_key(api_key_header: str | None = Security(API_KEY_HEADER)) -> str:
    """Validate and return the caller's server-configured API key.

    Args:
        api_key_header: Value received from the ``X-API-Key`` header.

    Returns:
        The validated API-key value.

    Raises:
        HTTPException: If the server key is absent or the supplied key differs.
    """

    expected = get_settings().api_key
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API key is not configured on the server",
        )
    if not api_key_header or not secrets.compare_digest(api_key_header, expected):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Could not validate credentials",
        )
    return api_key_header
