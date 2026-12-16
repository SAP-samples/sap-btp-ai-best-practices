"""Shared helpers for the AI agent tools: JSON output and the per-role guard.

Every tool is a plain function decorated like this::

    @tool
    @role_tool(READ_ALL)
    def get_customer_profile(...): ...

``role_tool`` does two things before and around the function:

1. It calls ``app.authz.require_tool_role`` so a tool refuses to run when the
   active role of the caller is not allowed (second line of defence; the chat
   assistant already binds only the tools of the caller's role).
2. It turns expected business errors (unknown cycle, company code outside the
   scope, invalid workflow transition) into a compact ``{"error": ...}`` JSON
   payload, so the model can explain the problem instead of crashing the turn.
"""

from __future__ import annotations

import functools
import json
from typing import Any, Callable, Dict, Iterable, Tuple

from ...authz import CompanyAccessError, ToolRoleError, require_tool_role
from ...security import AppRole
from ...services.errors import NotFoundError

BP = AppRole.BUSINESS_PARTNER
HM = AppRole.HEDGE_MANAGER
AUD = AppRole.AUDITOR

# Role groups used by the tool decorators and the registry.
READ_ALL: Tuple[AppRole, ...] = (BP, HM, AUD)
OVERSIGHT: Tuple[AppRole, ...] = (HM, AUD)
BP_ONLY: Tuple[AppRole, ...] = (BP,)
HM_ONLY: Tuple[AppRole, ...] = (HM,)
BP_AND_HM: Tuple[AppRole, ...] = (BP, HM)


def json_out(payload: Dict[str, Any]) -> str:
    """Serialize a tool result as compact JSON (non-ASCII kept readable)."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)


def error_out(message: str, hint: str | None = None) -> str:
    """Return the standard error payload of a tool."""
    payload: Dict[str, Any] = {"error": message}
    if hint:
        payload["hint"] = hint
    return json_out(payload)


def role_tool(
    allowed_roles: Iterable[AppRole],
    *,
    write: bool = False,
) -> Callable[[Callable[..., str]], Callable[..., str]]:
    """Decorate a tool function with the role check and error mapping.

    Args:
        allowed_roles: Roles that may run the tool.
        write: True when the tool changes data (needs a signed-in caller).

    Returns:
        A decorator. The wrapped function keeps its name, docstring and
        signature (``functools.wraps``) so ``@tool`` builds the same schema.
    """
    roles = tuple(allowed_roles)

    def decorator(func: Callable[..., str]) -> Callable[..., str]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> str:
            try:
                require_tool_role(roles, write=write)
                return func(*args, **kwargs)
            except ToolRoleError as exc:
                return error_out(
                    str(exc),
                    "This information or action belongs to another role. Tell the user which role handles it.",
                )
            except CompanyAccessError as exc:
                return error_out(str(exc), "Only the user's own company codes can be used.")
            except NotFoundError as exc:
                return error_out(str(exc))
            except (KeyError, ValueError) as exc:
                # The repository write functions signal "not found" with
                # KeyError and refused workflow transitions (e.g. "not in
                # DRAFT") with ValueError. In read tools these would be bugs,
                # so they are only mapped for write tools.
                if not write:
                    raise
                return error_out(exc.args[0] if exc.args else type(exc).__name__)

        wrapper.allowed_roles = roles  # type: ignore[attr-defined]
        wrapper.is_write = write  # type: ignore[attr-defined]
        return wrapper

    return decorator


def tool_roles(tool_obj: Any) -> Tuple[AppRole, ...]:
    """Return the roles a decorated LangChain tool allows (empty if undecorated)."""
    func = getattr(tool_obj, "func", None)
    return tuple(getattr(func, "allowed_roles", ()))


def tool_is_write(tool_obj: Any) -> bool:
    """Return True when a decorated LangChain tool changes data."""
    func = getattr(tool_obj, "func", None)
    return bool(getattr(func, "is_write", False))


def round_or_none(value: Any, digits: int = 2) -> Any:
    """Round a number, keeping ``None`` as ``None``."""
    return round(float(value), digits) if value is not None else None
