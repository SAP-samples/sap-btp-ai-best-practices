"""In-app notification and BP completion nudge endpoints.

Who receives what:
* Notifications are addressed to a role (``TARGET_ROLE``) and a company code.
* Business Partners only see notifications of their own company codes
  (XSUAA ``CompanyCode`` attribute, see ``app.authz``). Hedge Managers and
  Auditors see every company code of their role.
* Read status and replies are stored per user (``ARCF_NOTIFICATION_READS``):
  one BP opening a reminder does not mark it as read for the other BPs.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..db import repository as repo
from ..authz import allowed_company_codes
from ..security import AppRole, AuthenticatedUser, require_roles, require_user

router = APIRouter(prefix="/api/notifications", tags=["notifications"])


class NudgeRequest(BaseModel):
    origin_cycle: str
    company_code: str
    message: str = Field(..., min_length=5, max_length=1500)
    submission_id: Optional[str] = None


class ReplyNotificationRequest(BaseModel):
    reply_text: Optional[str] = Field(default=None, max_length=1500)


@router.get("")
def get_notifications(
    user: AuthenticatedUser = Depends(require_user),
) -> Dict[str, Any]:
    """List notifications of the caller's role and company codes, with the caller's read state."""
    items = repo.list_notifications(
        target_role=user.active_role.value,
        user_id=user.user_id,
        company_codes=allowed_company_codes(user),
    )
    unread = sum(1 for n in items if not n["is_read"])
    return {"notifications": items, "unread_count": unread}


@router.post("/nudge")
def send_bp_nudge(
    body: NudgeRequest,
    user: AuthenticatedUser = Depends(require_roles(AppRole.HEDGE_MANAGER)),
) -> Dict[str, Any]:
    """Hedge Manager sends an in-app completion reminder to the BPs of one company code."""
    try:
        return repo.create_nudge(
            origin_cycle=body.origin_cycle,
            company_code=body.company_code.strip().upper(),
            message=body.message,
            actor_user=user.display_name,
            actor_role=user.active_role.value,
            submission_id=body.submission_id,
        )
    except KeyError as exc:
        # KeyError adds quotes in str(); use the plain message.
        raise HTTPException(404, exc.args[0] if exc.args else "Not found") from exc


@router.post("/{notification_id}/read")
def read_or_reply_notification(
    notification_id: str,
    body: Optional[ReplyNotificationRequest] = None,
    user: AuthenticatedUser = Depends(
        require_roles(AppRole.BUSINESS_PARTNER, AppRole.HEDGE_MANAGER)
    ),
) -> Dict[str, Any]:
    """Mark a notification read for the caller and optionally send a reply back.

    Returns 404 when the notification is not visible to the caller (other
    role or company code), so its existence is not revealed.
    """
    try:
        return repo.mark_notification_read(
            notification_id,
            user_id=user.user_id,
            actor_user=user.display_name,
            actor_role=user.active_role.value,
            company_codes=allowed_company_codes(user),
            reply_text=body.reply_text if body else None,
        )
    except KeyError as exc:
        # KeyError adds quotes in str(); use the plain message.
        raise HTTPException(404, exc.args[0] if exc.args else "Not found") from exc
