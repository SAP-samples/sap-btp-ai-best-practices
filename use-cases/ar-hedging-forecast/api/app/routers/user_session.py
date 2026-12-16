"""Signed-in user session and active role metadata for the UI shell.

``GET /api/me`` returns the caller's identity, granted roles, active role,
and whether role switching is permitted (public/local modes, or multi-role
BTP users). It also carries the reporting currency the screens switch to and
whether the Reset Demo action is enabled (``can_reset_demo``).
"""

from typing import List, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from ..fx.reporting import reporting_currency
from ..security import AppRole, AuthenticatedUser, demo_reset_allowed, require_user, sign_in_required

router = APIRouter(prefix="/api", tags=["user-session"])


class CurrentUserResponse(BaseModel):
    """Session profile consumed by the React ShellBar and RoleGuard."""

    user_id: str
    display_name: str
    email: Optional[str] = None
    roles: List[AppRole]
    active_role: AppRole
    company_codes: List[str]
    sign_in_required: bool = True
    can_switch_role: bool = False
    auth_mode: str = "xsuaa"
    # Currency of the EUR switches on screen (REPORTING_CURRENCY environment variable).
    reporting_currency: str = "EUR"
    # True when the Reset Demo button may show: public/local mode, or DEMO_RESET_ENABLED=true.
    can_reset_demo: bool = False


@router.get("/me", response_model=CurrentUserResponse)
def current_user(user: AuthenticatedUser = Depends(require_user)) -> CurrentUserResponse:
    """Return identity, granted roles, active role, and auth mode."""
    return CurrentUserResponse(
        user_id=user.user_id,
        display_name=user.display_name,
        email=user.email,
        roles=list(user.roles),
        active_role=user.active_role,
        company_codes=list(user.company_codes),
        sign_in_required=sign_in_required(),
        can_switch_role=user.can_switch_role,
        auth_mode=user.mode,
        reporting_currency=reporting_currency(),
        can_reset_demo=demo_reset_allowed(),
    )
