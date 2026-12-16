"""Company-code authorization: which company codes a caller may see and act on.

``app.security`` answers "who is the caller and which role is active". This
module answers "which company codes may that caller touch", and is the single
place every router and the AI agent tools use to enforce it.

Rules:
* Business Partners (BP) are limited to ``AuthenticatedUser.company_codes``,
  which come from the XSUAA ``CompanyCode`` attribute (or from
  ``DEFAULT_COMPANY_CODES`` in the local/public demo modes).
* Hedge Managers and Auditors have a global view.
* When a BP covers several company codes, the UI sends the selected one in the
  ``X-Company-Code`` header. Without the header the first allowed code is used.

Typical use in a router::

    @router.get("/{cycle}/monitoring")
    def monitoring(cycle: str, scope: CompanyScope = Depends(require_company_scope)):
        run = repo.get_latest_run(cycle, scope.company_code)

    @router.post("/submissions/{submission_id}/submit")
    def submit(submission_id: str, user = Depends(require_roles(AppRole.BUSINESS_PARTNER))):
        sub = repo.get_submission_by_id(submission_id)
        assert_company_access(user, sub["company_code"])
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterable, Iterator, Optional, Tuple

from fastapi import Depends, HTTPException, Request, status

from .security import ALL_COMPANY_CODES, AppRole, AuthenticatedUser, require_user

COMPANY_CODE_HEADER = "X-Company-Code"

# Company-code scope of the request that is currently running the AI agent.
# ``None`` means unrestricted (HM/Auditor requests and background jobs).
_agent_company_scope: ContextVar[Optional[Tuple[str, ...]]] = ContextVar(
    "agent_company_scope", default=None
)

# Caller of the request that is currently running the AI agent. ``None`` means
# a background job (event-driven guidance precompute), which has no user.
_agent_caller: ContextVar[Optional[AuthenticatedUser]] = ContextVar(
    "agent_caller", default=None
)


class CompanyAccessError(PermissionError):
    """Raised by agent-tool helpers when a company code is outside the scope."""


class ToolRoleError(PermissionError):
    """Raised when the active role of the caller may not use an agent tool."""


def allowed_company_codes(user: AuthenticatedUser) -> Optional[Tuple[str, ...]]:
    """Return the company codes the caller is restricted to.

    Args:
        user: The authenticated caller.

    Returns:
        ``None`` for a global view (HM, Auditor, or a demo BP without
        configured codes); otherwise the tuple of allowed company codes.
    """
    if user.active_role != AppRole.BUSINESS_PARTNER:
        return None
    if ALL_COMPANY_CODES in user.company_codes:
        return None
    return user.company_codes


def can_access_company(user: AuthenticatedUser, company_code: Optional[str]) -> bool:
    """Return True when the caller may see or act on ``company_code``."""
    allowed = allowed_company_codes(user)
    if allowed is None:
        return True
    return bool(company_code) and company_code.strip().upper() in allowed


def assert_company_access(user: AuthenticatedUser, company_code: Optional[str]) -> None:
    """Raise HTTP 403 when the caller may not access ``company_code``.

    Args:
        user: The authenticated caller.
        company_code: Company code of the object being read or changed.

    Raises:
        HTTPException: 403 when the code is outside the caller's scope.
    """
    if not can_access_company(user, company_code):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            f"Company code '{company_code}' is not assigned to your user",
        )


def resolve_company_code(user: AuthenticatedUser, requested: Optional[str]) -> Optional[str]:
    """Pick the company code a request works on.

    Args:
        user: The authenticated caller.
        requested: Code asked for by the client (``X-Company-Code`` header or
            a route parameter), or ``None``.

    Returns:
        * Restricted BP: ``requested`` when allowed, otherwise the first
          allowed code when nothing was requested.
        * Global view: ``requested`` (upper-cased) or ``None`` for "any".

    Raises:
        HTTPException: 403 when a BP requests a code outside the scope.
    """
    code = requested.strip().upper() if requested and requested.strip() else None
    allowed = allowed_company_codes(user)
    if allowed is None:
        return code
    if code is None:
        return allowed[0]
    assert_company_access(user, code)
    return code


@dataclass(frozen=True)
class CompanyScope:
    """Caller plus the company code the current request works on."""

    user: AuthenticatedUser
    company_code: Optional[str]


def require_company_scope(
    request: Request,
    user: AuthenticatedUser = Depends(require_user),
) -> CompanyScope:
    """FastAPI dependency: authenticate and resolve the ``X-Company-Code`` header.

    Returns:
        A ``CompanyScope``. ``company_code`` is ``None`` only for global-view
        users that did not ask for a specific company code.
    """
    return CompanyScope(
        user=user,
        company_code=resolve_company_code(user, request.headers.get(COMPANY_CODE_HEADER)),
    )


# ---------------------------------------------------------------------------
# AI agent tools
# ---------------------------------------------------------------------------

@contextmanager
def agent_company_scope(user: Optional[AuthenticatedUser]) -> Iterator[None]:
    """Bind the caller (role and company-code scope) while the AI agent runs.

    Agent tools read this context to refuse tools that the caller's role may
    not use (``require_tool_role``) and company codes outside the caller's
    scope (``scoped_tool_company_code``).

    Args:
        user: The caller, or ``None`` for background jobs (unrestricted reads,
            no write actions).

    Usage::

        with agent_company_scope(user):
            await runtime.ainvoke(...)
    """
    scope = allowed_company_codes(user) if user is not None else None
    scope_token = _agent_company_scope.set(scope)
    caller_token = _agent_caller.set(user)
    try:
        yield
    finally:
        _agent_caller.reset(caller_token)
        _agent_company_scope.reset(scope_token)


def current_agent_caller() -> Optional[AuthenticatedUser]:
    """Return the user running the AI agent, or ``None`` in a background job."""
    return _agent_caller.get()


def require_tool_role(
    allowed_roles: Iterable[AppRole],
    *,
    write: bool = False,
) -> Optional[AuthenticatedUser]:
    """Check that the caller of the running agent may use a tool.

    This is the second line of defence: the chat assistant only binds the
    tools of the caller's role to the model, and every tool still checks the
    role here, also when a confirmed action runs one turn later.

    Args:
        allowed_roles: Roles that may use the tool.
        write: True for tools that change data. They always need a signed-in
            caller; background jobs may only run read tools.

    Returns:
        The caller, or ``None`` for a background job running a read tool.

    Raises:
        ToolRoleError: The caller's active role is not allowed, or a write
            tool runs without a caller.
    """
    caller = _agent_caller.get()
    if caller is None:
        if write:
            raise ToolRoleError("This action needs a signed-in user")
        return None
    if caller.active_role not in set(allowed_roles):
        raise ToolRoleError(
            f"The role '{caller.active_role.value}' may not use this tool"
        )
    return caller


def scoped_tool_company_code(requested: Optional[str]) -> Optional[str]:
    """Validate the ``company_code`` argument an LLM passed to an agent tool.

    Args:
        requested: Code chosen by the model, or ``None``.

    Returns:
        The code to query with. With a restricted scope and no request, the
        first allowed code (so the tool never falls back to "any company").

    Raises:
        CompanyAccessError: The model asked for a code outside the scope.
    """
    code = requested.strip().upper() if requested and requested.strip() else None
    scope = _agent_company_scope.get()
    if scope is None:
        return code
    if code is None:
        return scope[0]
    if code not in scope:
        raise CompanyAccessError(f"Company code '{code}' is outside the user's scope")
    return code
