"""Request and response models of the Joule chat assistant API (``/api/assistant``)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

# Server-generated session ids are 32 lowercase hex characters (uuid4().hex).
SESSION_ID_PATTERN = r"^[0-9a-f]{32}$"


class PageContext(BaseModel):
    """Screen the user is looking at when sending a message (a hint, not a permission).

    Every field is validated with a strict pattern so nothing but a route,
    cycle, currency or company code can be injected into the prompt.
    """

    route: Optional[str] = Field(default=None, max_length=120, pattern=r"^/[A-Za-z0-9/_-]*$")
    cycle: Optional[str] = Field(default=None, pattern=r"^\d{4}-\d{2}$")
    currency: Optional[str] = Field(default=None, pattern=r"^[A-Za-z]{3}$")
    company_code: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9]{2,10}$")


class CreateSessionResponse(BaseModel):
    """A new chat session bound to the caller and their active role."""

    session_id: str
    role: str


class ChatRequest(BaseModel):
    """One user turn of the chat assistant.

    ``decision`` answers a pending confirmation card: ``approve`` runs the
    proposed action, ``reject`` cancels it. ``message`` may then be empty.
    """

    session_id: str = Field(..., pattern=SESSION_ID_PATTERN)
    message: str = Field(default="", max_length=4000)
    decision: Optional[Literal["approve", "reject"]] = None
    page_context: Optional[PageContext] = None
