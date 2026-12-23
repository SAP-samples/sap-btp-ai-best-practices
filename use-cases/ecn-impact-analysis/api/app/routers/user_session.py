"""Signed-in user information for the UI header.

``GET /api/me`` returns the caller's identity so the UI can show who is signed
in and whether to offer Sign Out. The UI also calls it with
``X-CSRF-Token: Fetch`` to obtain the Application Router CSRF token before the
first write call. Authentication is enforced by
:func:`app.security.require_user`; this router only reports its result.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.security import AuthenticatedUser, require_user, sign_in_required

router = APIRouter(prefix="/api", tags=["user-session"])


class CurrentUserResponse(BaseModel):
    """Public view of the signed-in caller.

    Attributes:
        user_id: Logon name of the user.
        email: Email address, when supplied by the identity provider.
        given_name: First name, when supplied.
        family_name: Last name, when supplied.
        display_name: Full name, else email, else logon name.
        sign_in_required: True with XSUAA sign-in; False in local development.
    """

    user_id: str
    email: str | None = None
    given_name: str | None = None
    family_name: str | None = None
    display_name: str
    sign_in_required: bool = True


@router.get("/me", response_model=CurrentUserResponse)
def current_user(user: AuthenticatedUser = Depends(require_user)) -> CurrentUserResponse:
    """Return the identity of the caller and whether sign-in is active.

    Args:
        user: Validated caller identity.

    Returns:
        CurrentUserResponse for the UI header.
    """
    return CurrentUserResponse(
        user_id=user.user_id,
        email=user.email,
        given_name=user.given_name,
        family_name=user.family_name,
        display_name=user.display_name,
        sign_in_required=sign_in_required(),
    )
