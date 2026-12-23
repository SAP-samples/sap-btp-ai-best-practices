"""User authentication and authorization for the FastAPI backend.

Every user-facing route depends on :func:`require_user`. In Cloud Foundry the
SAP Application Router (``approuter/``) signs the user in through SAP BTP
(XSUAA), keeps the browser session in a cookie, and forwards each ``/api/*``
call with ``Authorization: Bearer <user JWT>``. This module validates that
token against the bound XSUAA service instance with SAP's ``sap-xssec``
library (signature, expiry, issuer zone, audience) and checks that the user
holds the application scope ``$XSAPPNAME.User``. That scope is granted by the
``sales-forecast-dashboard_User`` Role Collection declared in ``xs-security.json``.

No shared secret exists anywhere: the browser bundle holds no key, and a
caller without a valid user token is rejected.

Authentication modes, selected with the ``AUTH_MODE`` environment variable:

* ``xsuaa`` (default): validate the forwarded JWT. Fails closed: without a
  bound XSUAA service every protected call returns 500.
* ``local``: developer mode on a laptop without BTP sign-in. Every request is
  the fixed user ``local-developer``. Refused with 500 when
  ``APP_ENV=production``.
* ``public``: open showcase deployment (``manifest-public.yaml``, deployed with
  ``./deploy.sh public``). Nobody signs in; every request is the fixed user
  ``public``. Allowed in production because it is an explicit deployment
  choice. Requests only reach the routes after
  :class:`app.public_access.PublicAccess` has checked the Application Router
  proxy credential (see docs/public-access.md).

Status codes returned by :func:`require_user` / :func:`require_scope`:

* 401 - no token, or the token is invalid or expired (the caller must sign in).
* 403 - valid token, but the user lacks the required scope (Role Collection).
* 500 - the server is misconfigured (no XSUAA binding, unknown mode, or local
  mode in production).

Example:
    >>> from fastapi import APIRouter, Depends
    >>> router = APIRouter(dependencies=[Depends(require_user)])
"""

from __future__ import annotations

import logging
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException, Request, Security, status
from fastapi.concurrency import run_in_threadpool
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .integrations.service_bindings import (
    BindingConfigurationError,
    get_service_credentials,
    is_production,
)

logger = logging.getLogger(__name__)

# Local scope name (without the "$XSAPPNAME." prefix) that grants access.
REQUIRED_SCOPE = "User"
AUTH_MODE_XSUAA = "xsuaa"
AUTH_MODE_LOCAL = "local"
AUTH_MODE_PUBLIC = "public"
AUTH_MODES = {AUTH_MODE_XSUAA, AUTH_MODE_LOCAL, AUTH_MODE_PUBLIC}

# auto_error=False lets the dependency answer 401 itself with a clear message,
# instead of FastAPI's generic 403 for a missing header.
BEARER_SCHEME = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedUser:
    """Identity of the caller, extracted from a validated XSUAA token.

    Attributes:
        user_id: Logon name of the user (or client id for technical tokens).
        email: User email address, when supplied by the identity provider.
        given_name: First name, when supplied.
        family_name: Last name, when supplied.
    """

    user_id: str
    email: str | None = None
    given_name: str | None = None
    family_name: str | None = None

    @property
    def display_name(self) -> str:
        """Return a readable name for the UI: full name, else email, else id."""
        full_name = " ".join(part for part in (self.given_name, self.family_name) if part)
        return full_name or self.email or self.user_id


# Fixed identity used only in AUTH_MODE=local (never in production).
LOCAL_USER = AuthenticatedUser(
    user_id="local-developer",
    email=None,
    given_name="Local",
    family_name="Developer",
)

# Fixed identity used only in AUTH_MODE=public (open showcase deployment). Audit
# columns and security_event log lines show "public" for every visitor.
PUBLIC_USER = AuthenticatedUser(
    user_id="public",
    email=None,
    given_name="Public",
    family_name="Visitor",
)


class MissingScopeError(Exception):
    """Raised when a valid token does not carry the required application scope."""


def auth_mode() -> str:
    """Return the configured authentication mode.

    Returns:
        ``"xsuaa"``, ``"local"`` or ``"public"``.

    Raises:
        HTTPException: 500 when ``AUTH_MODE`` holds an unknown value, so a typo
            never silently weakens authentication.
    """
    mode = (os.getenv("AUTH_MODE") or AUTH_MODE_XSUAA).strip().lower()
    if mode not in AUTH_MODES:
        logger.error("security_event action=auth_misconfigured reason=unknown_auth_mode")
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Authentication is misconfigured on the server",
        )
    return mode


def sign_in_required() -> bool:
    """Return True when callers sign in through XSUAA (``AUTH_MODE=xsuaa``).

    The UI reads this from ``GET /api/me`` to decide whether to show Sign Out.
    """
    return auth_mode() == AUTH_MODE_XSUAA


def load_xsuaa_credentials() -> dict[str, Any] | None:
    """Return the credentials of the bound XSUAA service.

    Reads ``VCAP_SERVICES`` in Cloud Foundry, or ``vcap-local.json`` on a
    laptop (see :mod:`app.integrations.service_bindings`).

    Returns:
        The credentials (``clientid``, ``xsappname``, ``url``, ``uaadomain``,
        ``verificationkey``...), or None when XSUAA is not bound or the binding
        is malformed.
    """
    try:
        return get_service_credentials("xsuaa")
    except BindingConfigurationError as error:
        logger.error("XSUAA binding is invalid: %s", error)
        return None


def validate_token(
    token: str,
    credentials: dict[str, Any],
    required_scope: str = REQUIRED_SCOPE,
) -> AuthenticatedUser:
    """Validate an XSUAA access token and build the caller identity.

    ``sap-xssec`` validates the signature (against the XSUAA token keys),
    expiry, issuer zone and audience. It may block on the first key fetch, so
    async callers run this in a thread pool.

    Args:
        token: Raw JWT from the ``Authorization`` header.
        credentials: XSUAA credentials from :func:`load_xsuaa_credentials`.
        required_scope: Local scope name (without ``$XSAPPNAME.``).

    Returns:
        The authenticated user.

    Raises:
        MissingScopeError: The token is valid but lacks ``$XSAPPNAME.<scope>``.
        Exception: Any validation failure raised by ``sap-xssec``.
    """
    # Imported lazily so AUTH_MODE=local environments do not load it at import.
    from sap.xssec import create_security_context_xsuaa

    context = create_security_context_xsuaa(token, credentials)
    if not context.check_local_scope(required_scope):
        raise MissingScopeError(required_scope)
    return AuthenticatedUser(
        user_id=context.get_logon_name() or context.get_clientid(),
        email=context.get_email(),
        given_name=context.get_given_name(),
        family_name=context.get_family_name(),
    )


def _reject(request: Request, status_code: int, reason: str, detail: str) -> HTTPException:
    """Log a security event for a rejected call and build the HTTP error.

    Args:
        request: Incoming request (only method and path are logged).
        status_code: HTTP status to return.
        reason: Short machine-readable reason for the log line.
        detail: Message returned to the caller.

    Returns:
        The HTTPException to raise.
    """
    logger.warning(
        "security_event action=auth_rejected status=%s reason=%s method=%s path=%s",
        status_code,
        reason,
        request.method,
        request.url.path,
    )
    headers = {"WWW-Authenticate": "Bearer"} if status_code == status.HTTP_401_UNAUTHORIZED else None
    return HTTPException(status_code, detail, headers=headers)


def require_scope(
    required_scope: str = REQUIRED_SCOPE,
) -> Callable[..., Awaitable[AuthenticatedUser]]:
    """Build a FastAPI dependency that enforces a local XSUAA scope.

    Args:
        required_scope: Local scope name without the ``$XSAPPNAME.`` prefix.

    Returns:
        Async dependency resolving to :class:`AuthenticatedUser`. It also stores
        the user in ``request.state.user`` for logging.
    """

    async def _require_scope_dependency(
        request: Request,
        bearer: HTTPAuthorizationCredentials | None = Security(BEARER_SCHEME),
    ) -> AuthenticatedUser:
        mode = auth_mode()
        if mode == AUTH_MODE_LOCAL:
            if is_production():
                logger.error("security_event action=auth_misconfigured reason=local_mode_in_production")
                raise HTTPException(
                    status.HTTP_500_INTERNAL_SERVER_ERROR,
                    "Authentication is misconfigured on the server",
                )
            request.state.user = LOCAL_USER
            return LOCAL_USER
        if mode == AUTH_MODE_PUBLIC:
            # PublicAccess middleware already verified the proxy credential.
            request.state.user = PUBLIC_USER
            return PUBLIC_USER

        credentials = load_xsuaa_credentials()
        if credentials is None:
            logger.error("security_event action=auth_misconfigured reason=no_xsuaa_binding")
            if not is_production():
                # Typical local mistake: api/.env predates AUTH_MODE, so the default
                # "xsuaa" applies on a laptop. Say how to fix it (still fail closed).
                logger.error(
                    "No XSUAA binding and AUTH_MODE is not set: for local development add "
                    "AUTH_MODE=local to api/.env (docs/user-authentication.md)"
                )
            raise HTTPException(
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                "User authentication is not configured on the server",
            )

        if bearer is None or bearer.scheme.lower() != "bearer" or not bearer.credentials:
            raise _reject(request, status.HTTP_401_UNAUTHORIZED, "missing_token", "Sign-in required")

        try:
            user = await run_in_threadpool(validate_token, bearer.credentials, credentials, required_scope)
        except MissingScopeError:
            raise _reject(
                request,
                status.HTTP_403_FORBIDDEN,
                "missing_scope",
                "Your user does not have access to this application",
            ) from None
        except Exception as error:  # sap-xssec raises ValueError/RuntimeError/DecodeError
            # Never log the token itself; the error type is enough to diagnose.
            raise _reject(
                request,
                status.HTTP_401_UNAUTHORIZED,
                f"invalid_token:{type(error).__name__}",
                "Your session is invalid or has expired",
            ) from error

        request.state.user = user
        return user

    return _require_scope_dependency


# Standard dependency for every user-facing route ($XSAPPNAME.User).
require_user = require_scope(REQUIRED_SCOPE)
