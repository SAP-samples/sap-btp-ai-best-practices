"""Joule chat assistant endpoints (``/api/assistant``).

* ``POST /api/assistant/sessions``: start a conversation for the caller's
  active role (stores the pinned session context).
* ``POST /api/assistant/chat``: one user turn, answered as a Server-Sent
  Events stream (``text/event-stream``, see ``services.assistant_service``).
* ``DELETE /api/assistant/sessions/{session_id}``: forget a conversation.

Every endpoint only needs a signed-in user with any business role. What the
assistant may read or do is decided by that role and its company codes
(tool set per role + ``authz`` checks inside every tool).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Path, Request, Response
from fastapi.responses import StreamingResponse

from ..models.assistant import SESSION_ID_PATTERN, ChatRequest, CreateSessionResponse
from ..observability.llm_usage_logging import extract_client_host_from_request
from ..security import AuthenticatedUser, require_user
from ..services import assistant_service

router = APIRouter(prefix="/api/assistant", tags=["assistant"])


@router.post("/sessions", response_model=CreateSessionResponse)
async def create_assistant_session(
    user: AuthenticatedUser = Depends(require_user),
) -> CreateSessionResponse:
    """Start a chat session for the caller's active role."""
    try:
        session_id = await assistant_service.create_session(user)
    except Exception as exc:
        raise HTTPException(503, f"The assistant is not available: {exc}") from exc
    return CreateSessionResponse(session_id=session_id, role=user.active_role.value)


@router.post("/chat")
async def chat_with_assistant(
    body: ChatRequest,
    request: Request,
    user: AuthenticatedUser = Depends(require_user),
) -> StreamingResponse:
    """Answer one user turn as a Server-Sent Events stream.

    Returns 404 when the session does not exist for this user and role (for
    example after a role switch); the UI then starts a new session.
    """
    if not body.message.strip() and body.decision is None:
        raise HTTPException(422, "Message cannot be empty")
    if not await assistant_service.session_exists(user, body.session_id):
        raise HTTPException(404, "Chat session not found. Start a new conversation.")
    stream = assistant_service.stream_chat_turn(
        user,
        body,
        route=str(request.url.path),
        client_host=extract_client_host_from_request(request),
        correlation_id=request.headers.get("x-correlation-id"),
    )
    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            # Ask proxies (nginx-style buffering) to forward events at once.
            "X-Accel-Buffering": "no",
        },
    )


@router.delete("/sessions/{session_id}", status_code=204)
async def delete_assistant_session(
    session_id: str = Path(..., pattern=SESSION_ID_PATTERN),
    user: AuthenticatedUser = Depends(require_user),
) -> Response:
    """Forget the caller's conversation of this session."""
    await assistant_service.delete_session(user, session_id)
    return Response(status_code=204)
