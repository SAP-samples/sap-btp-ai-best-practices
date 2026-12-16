"""User authentication and 3-role RBAC authorization for the FastAPI backend.

Supports three business roles mapped to SAP BTP XSUAA Role Collections:
* ``business_partner`` -> ``$XSAPPNAME.BusinessPartner``
* ``hedge_manager``    -> ``$XSAPPNAME.HedgeManager``
* ``auditor``          -> ``$XSAPPNAME.Auditor``

All three Role Collections also carry the base ``$XSAPPNAME.User`` scope so the
SAP Application Router admits signed-in users to the SPA while FastAPI enforces
per-role access and UI view scoping.

Company-code responsibility (Business Partners only):
* The ``BusinessPartner`` role template references the XSUAA attribute
  ``CompanyCode``. A BTP administrator builds one role per company code with a
  static value (e.g. ``BP_DEMO`` -> ``CompanyCode = DEMO``) and assigns the
  matching role collection to each BP user. XSUAA merges the values of all the
  user's roles into the ``xs.user.attributes`` token claim.
* ``validate_token`` copies those values into ``AuthenticatedUser.company_codes``.
  A BP token without any value is refused (fail closed). The attribute is
  optional in xs-security.json (``valueRequired: false``) only because XSUAA
  cannot add a required attribute to an existing role template; this check
  is what makes it mandatory.
* Hedge Managers and Auditors keep a global view (``company_codes == ("*",)``).
* The per-request enforcement lives in ``app.authz``.

Authentication modes (``AUTH_MODE`` environment variable):
* ``xsuaa`` (default): validates the forwarded JWT with ``sap-xssec`` and reads
  the caller's assigned business roles from token scopes. Multi-role users may
  pick their active persona via ``X-Active-Role`` (validated strictly against
  their real JWT scopes). Fails closed without an XSUAA binding.
* ``local``: developer mode on a laptop (refused when ``APP_ENV=production``).
  Grants all three roles and allows switching via ``X-Demo-Role``.
* ``public``: open showcase deployment (``manifest-public.yaml``). No sign-in;
  grants all three demo personas and reads ``X-Demo-Role`` so both UI and API
  behave identically to BTP private mode.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, Iterable, Optional, Tuple

from fastapi import HTTPException, Request, Security, status
from fastapi.concurrency import run_in_threadpool
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

logger = logging.getLogger(__name__)

REQUIRED_SCOPE = "User"
XSUAA_LABEL = "xsuaa"
AUTH_MODE_XSUAA = "xsuaa"
AUTH_MODE_LOCAL = "local"
AUTH_MODE_PUBLIC = "public"
AUTH_MODES = {AUTH_MODE_XSUAA, AUTH_MODE_LOCAL, AUTH_MODE_PUBLIC}

DEMO_ROLE_HEADER = "X-Demo-Role"
ACTIVE_ROLE_HEADER = "X-Active-Role"

# XSUAA user attribute (declared in xs-security.json) that lists the company
# codes a Business Partner is responsible for.
COMPANY_CODE_ATTRIBUTE = "CompanyCode"
# Wildcard used internally for "all company codes" (HM, Auditor, demo modes).
ALL_COMPANY_CODES = "*"

BEARER_SCHEME = HTTPBearer(auto_error=False)


class AppRole(str, Enum):
    """Canonical business roles for the AR Cash Forecast Workbench."""

    BUSINESS_PARTNER = "business_partner"
    HEDGE_MANAGER = "hedge_manager"
    AUDITOR = "auditor"


ROLE_TO_SCOPE: Dict[AppRole, str] = {
    AppRole.BUSINESS_PARTNER: "BusinessPartner",
    AppRole.HEDGE_MANAGER: "HedgeManager",
    AppRole.AUDITOR: "Auditor",
}

ALL_ROLES: Tuple[AppRole, ...] = (
    AppRole.BUSINESS_PARTNER,
    AppRole.HEDGE_MANAGER,
    AppRole.AUDITOR,
)

DEMO_IDENTITY_BY_ROLE: Dict[AppRole, Tuple[str, str, str]] = {
    AppRole.BUSINESS_PARTNER: ("demo-bp", "Business Partner", "Demo"),
    AppRole.HEDGE_MANAGER: ("demo-hm", "Hedge Manager", "Demo"),
    AppRole.AUDITOR: ("demo-auditor", "Auditor", "Demo"),
}


@dataclass(frozen=True)
class AuthenticatedUser:
    """Identity and role grants of the caller."""

    user_id: str
    email: Optional[str] = None
    given_name: Optional[str] = None
    family_name: Optional[str] = None
    roles: Tuple[AppRole, ...] = (AppRole.BUSINESS_PARTNER,)
    active_role: AppRole = AppRole.BUSINESS_PARTNER
    company_codes: Tuple[str, ...] = ("*",)
    mode: str = AUTH_MODE_XSUAA

    @property
    def display_name(self) -> str:
        full_name = " ".join(part for part in (self.given_name, self.family_name) if part)
        return full_name or self.email or self.user_id

    @property
    def can_switch_role(self) -> bool:
        return self.mode in (AUTH_MODE_LOCAL, AUTH_MODE_PUBLIC) or len(self.roles) > 1


class MissingScopeError(Exception):
    """Raised when a valid token lacks the required application scope or role."""


class MissingCompanyCodeError(MissingScopeError):
    """Raised when a Business Partner token carries no ``CompanyCode`` value."""


def auth_mode() -> str:
    """Return configured auth mode: 'xsuaa', 'local', or 'public'."""
    mode = (os.getenv("AUTH_MODE") or AUTH_MODE_XSUAA).strip().lower()
    if mode not in AUTH_MODES:
        logger.error("Unknown AUTH_MODE %r; refusing all requests", mode)
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Authentication is misconfigured on the server",
        )
    return mode


def sign_in_required() -> bool:
    """Return True when callers must sign in via XSUAA."""
    return auth_mode() == AUTH_MODE_XSUAA


def is_production() -> bool:
    """Return True when APP_ENV=production."""
    return os.getenv("APP_ENV", "").strip().lower() == "production"


# Environment switch that enables the Reset Demo action in an XSUAA (signed-in) deployment.
DEMO_RESET_ENV = "DEMO_RESET_ENABLED"
# Values of DEMO_RESET_ENABLED read as "on" (case-insensitive); anything else, or unset, is "off".
_TRUE_VALUES = {"true", "1", "yes", "on"}


def demo_reset_allowed() -> bool:
    """Return True when the Reset Demo action (``POST /api/demo/reset``) may run.

    The reset deletes the submissions, lines, approvals and notification read marks of a
    cycle and company code, so it is off by default in signed-in deployments.

    - local and public modes (demo without BTP sign-in): always allowed.
    - xsuaa mode: allowed only when the ``DEMO_RESET_ENABLED`` environment variable is
      ``true`` (also ``1``, ``yes``, ``on``), set in manifest.yaml for a demo landscape.

    Returns:
        True when the reset is allowed, False otherwise (e.g. AUTH_MODE unset and
        DEMO_RESET_ENABLED unset -> False; DEMO_RESET_ENABLED=true -> True).
    """
    if auth_mode() != AUTH_MODE_XSUAA:
        return True
    return os.getenv(DEMO_RESET_ENV, "").strip().lower() in _TRUE_VALUES


def normalize_company_codes(values: Optional[Iterable[Any]]) -> Tuple[str, ...]:
    """Clean a list of company codes.

    Args:
        values: Raw values (token attribute list, comma-split env var, ...).
            ``None`` and non-string entries are ignored.

    Returns:
        Upper-cased, stripped, de-duplicated codes in their original order.
        Empty strings and the ``*`` wildcard are dropped, so a token can never
        grant "all company codes" to a Business Partner.
    """
    seen: Dict[str, None] = {}
    for value in values or ():
        if not isinstance(value, str):
            continue
        code = value.strip().upper()
        if code and code != ALL_COMPANY_CODES:
            seen.setdefault(code, None)
    return tuple(seen)


def default_bp_company_codes() -> Tuple[str, ...]:
    """Return the Business Partner company-code scope for the demo modes.

    Only used when ``AUTH_MODE`` is ``local`` or ``public``: there is no real
    user, so the scope comes from ``DEFAULT_COMPANY_CODES`` (comma-separated,
    e.g. ``OTHR,DEMO``) or the legacy ``COMPANY_CODE`` variable.

    Returns:
        The configured codes, or ``("*",)`` (all company codes) when unset.
        In ``xsuaa`` mode the scope always comes from the token instead.
    """
    raw = (os.getenv("DEFAULT_COMPANY_CODES") or os.getenv("COMPANY_CODE") or "").strip()
    codes = normalize_company_codes(raw.split(","))
    return codes or (ALL_COMPANY_CODES,)


def company_codes_from_token(context: Any) -> Tuple[str, ...]:
    """Read the ``CompanyCode`` user attribute from a validated XSUAA context.

    Args:
        context: ``sap-xssec`` security context of a validated token.

    Returns:
        The normalized company codes; empty when the attribute is missing.
        ``get_attribute`` returns a list of strings, but a single string is
        accepted too for robustness.
    """
    raw = context.get_attribute(COMPANY_CODE_ATTRIBUTE)
    if isinstance(raw, str):
        raw = [raw]
    return normalize_company_codes(raw)


def _parse_requested_role(raw: Optional[str]) -> Optional[AppRole]:
    if not raw:
        return None
    normalized = raw.strip().lower()
    for role in ALL_ROLES:
        if role.value == normalized:
            return role
    return None


def _build_demo_user(mode: str, requested_role: Optional[str]) -> AuthenticatedUser:
    active = _parse_requested_role(requested_role) or AppRole.BUSINESS_PARTNER
    uid_prefix, given, family = DEMO_IDENTITY_BY_ROLE[active]
    user_id = f"{'local' if mode == AUTH_MODE_LOCAL else 'public'}-{uid_prefix.split('-', 1)[-1]}"
    company_codes = (
        default_bp_company_codes() if active == AppRole.BUSINESS_PARTNER else ("*",)
    )
    return AuthenticatedUser(
        user_id=user_id,
        email=None,
        given_name=given,
        family_name="Local" if mode == AUTH_MODE_LOCAL else family,
        roles=ALL_ROLES,
        active_role=active,
        company_codes=company_codes,
        mode=mode,
    )


def load_xsuaa_credentials() -> Optional[Dict[str, Any]]:
    """Read bound XSUAA credentials from VCAP_SERVICES."""
    raw = os.getenv("VCAP_SERVICES")
    if not raw:
        return None
    try:
        services = json.loads(raw)
    except json.JSONDecodeError:
        logger.error("VCAP_SERVICES is not valid JSON")
        return None
    for label, instances in services.items():
        for instance in instances or []:
            tags = instance.get("tags") or []
            if label == XSUAA_LABEL or XSUAA_LABEL in tags:
                credentials = instance.get("credentials")
                if credentials:
                    return credentials
    return None


def validate_token(
    token: str,
    credentials: Dict[str, Any],
    required_scope: str = REQUIRED_SCOPE,
    requested_role: Optional[str] = None,
) -> AuthenticatedUser:
    """Validate an XSUAA JWT with sap-xssec and extract all assigned roles."""
    from sap.xssec import create_security_context_xsuaa

    context = create_security_context_xsuaa(token, credentials)
    if not context.check_local_scope(required_scope):
        raise MissingScopeError(required_scope)

    granted_roles = tuple(
        role for role, scope_name in ROLE_TO_SCOPE.items() if context.check_local_scope(scope_name)
    )
    if not granted_roles:
        raise MissingScopeError("BusinessRole")

    parsed_req = _parse_requested_role(requested_role)
    if parsed_req is not None:
        if parsed_req not in granted_roles:
            raise MissingScopeError(ROLE_TO_SCOPE[parsed_req])
        active_role = parsed_req
    else:
        active_role = granted_roles[0]

    # Business Partners are limited to the company codes of their roles; the
    # other roles keep the global view.
    if active_role == AppRole.BUSINESS_PARTNER:
        company_codes = company_codes_from_token(context)
        if not company_codes:
            raise MissingCompanyCodeError(COMPANY_CODE_ATTRIBUTE)
    else:
        company_codes = (ALL_COMPANY_CODES,)

    return AuthenticatedUser(
        user_id=context.get_logon_name() or context.get_clientid(),
        email=context.get_email(),
        given_name=context.get_given_name(),
        family_name=context.get_family_name(),
        roles=granted_roles,
        active_role=active_role,
        company_codes=company_codes,
        mode=AUTH_MODE_XSUAA,
    )


def require_scope(
    required_scope: str = REQUIRED_SCOPE,
    allowed_roles: Optional[Iterable[AppRole]] = None,
) -> Callable[..., Awaitable[AuthenticatedUser]]:
    """Build a FastAPI dependency enforcing XSUAA scope and active business role."""
    allowed_set = set(allowed_roles) if allowed_roles is not None else None

    async def _dependency(
        request: Request,
        bearer: Optional[HTTPAuthorizationCredentials] = Security(BEARER_SCHEME),
    ) -> AuthenticatedUser:
        mode = auth_mode()
        requested_role = request.headers.get(DEMO_ROLE_HEADER) or request.headers.get(
            ACTIVE_ROLE_HEADER
        )

        if mode == AUTH_MODE_LOCAL:
            if is_production():
                logger.error("AUTH_MODE=local is not allowed with APP_ENV=production")
                raise HTTPException(
                    status.HTTP_500_INTERNAL_SERVER_ERROR,
                    "Authentication is misconfigured on the server",
                )
            user = _build_demo_user(mode, requested_role)
        elif mode == AUTH_MODE_PUBLIC:
            user = _build_demo_user(mode, requested_role)
        else:
            credentials = load_xsuaa_credentials()
            if credentials is None:
                logger.error("No XSUAA service is bound; refusing all requests")
                raise HTTPException(
                    status.HTTP_500_INTERNAL_SERVER_ERROR,
                    "User authentication is not configured on the server",
                )
            if bearer is None or bearer.scheme.lower() != "bearer" or not bearer.credentials:
                raise HTTPException(
                    status.HTTP_401_UNAUTHORIZED,
                    "Sign-in required",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            try:
                user = await run_in_threadpool(
                    validate_token,
                    bearer.credentials,
                    credentials,
                    required_scope,
                    request.headers.get(ACTIVE_ROLE_HEADER),
                )
            except MissingCompanyCodeError:
                raise HTTPException(
                    status.HTTP_403_FORBIDDEN,
                    "No company code is assigned to your user. Ask your BTP "
                    "administrator for a Business Partner role collection of your company code.",
                )
            except MissingScopeError:
                raise HTTPException(
                    status.HTTP_403_FORBIDDEN,
                    "Your user does not have access to this application or role",
                )
            except Exception as error:
                logger.warning("Rejected access token: %s", type(error).__name__)
                raise HTTPException(
                    status.HTTP_401_UNAUTHORIZED,
                    "Your session is invalid or has expired",
                    headers={"WWW-Authenticate": "Bearer"},
                ) from error

        if allowed_set is not None and user.active_role not in allowed_set:
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                f"Role '{user.active_role.value}' is not permitted to perform this action",
            )

        request.state.user = user
        return user

    return _dependency


def require_roles(*roles: AppRole) -> Callable[..., Awaitable[AuthenticatedUser]]:
    """FastAPI dependency restricting a route to specific active business roles."""
    return require_scope(REQUIRED_SCOPE, allowed_roles=roles)


# Standard dependency for authenticated users holding any valid business role.
require_user = require_scope(REQUIRED_SCOPE)
