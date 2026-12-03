"""Chat failures caused by rejected SAP AI Core credentials get their own message.

Background: when the AI Core service key used by the app was rotated, every chat
turn failed with ``AIAPIAuthenticatorAuthorizationException`` ("invalid_client /
Bad credentials") and users saw "Check the selected workspace and retry", which
pointed them at their own data. These tests pin the dedicated message.

Run:
    cd api && ../.venv/bin/python -m pytest tests/test_chat_auth_error.py -q
"""

from __future__ import annotations

import pytest
from ai_api_client_sdk.exception import (
    AIAPIAuthenticatorAuthorizationException,
    AIAPIAuthenticatorForbiddenException,
    AIAPIAuthenticatorServerException,
)

from app.routers.workspace_chat import chat_error_message


@pytest.mark.parametrize(
    "error",
    [
        # Exact exception of the production incident (token request rejected).
        AIAPIAuthenticatorAuthorizationException(
            error_message='{"error":"invalid_client","error_description":"Bad credentials"}'
        ),
        AIAPIAuthenticatorForbiddenException(error_message="forbidden"),
        # Token service failing with another status is still an authentication problem.
        AIAPIAuthenticatorServerException(status_code=500, error_message="token service down"),
    ],
)
def test_ai_core_token_failures_name_authentication_not_the_workspace(error):
    """Every failure of the AI Core token request is reported as a server-side auth problem."""
    message = chat_error_message(error)
    assert "could not authenticate with SAP AI Core" in message
    assert "not caused by your workspace" in message
    assert "Check the selected workspace" not in message
    assert "continue independently" in message
    # The provider response body (may contain identifiers) is never shown.
    assert "invalid_client" not in message and "token service down" not in message


@pytest.mark.parametrize("status_code", [401, 403])
def test_provider_401_and_403_are_reported_as_authentication_failures(status_code):
    """A model call rejected with 401/403 (e.g. token revoked mid-session) gets the same message."""

    class Rejected(Exception):
        """Represent a provider error that exposes only its HTTP status."""

    error = Rejected("private provider response")
    error.status_code = status_code
    message = chat_error_message(error)
    assert "could not authenticate with SAP AI Core" in message
    assert "private provider response" not in message


def test_unrelated_failures_keep_the_generic_message():
    """Errors that are not about authentication still use the generic guidance."""
    message = chat_error_message(RuntimeError("boom"))
    assert "Check the selected workspace" in message
    assert "authenticate" not in message
