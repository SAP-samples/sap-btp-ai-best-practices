"""
Chatbot API routes for the forecasting agent.

Provides endpoints for:
- Sending messages to the AI agent
- Managing chat sessions
- Retrieving conversation history
- Downloading files the agent generated for the caller

Every route requires a signed-in user (:func:`app.security.require_user`).
Sessions are bound to the user who created them: another user's session id
answers 404, exactly like an unknown id.
"""

import asyncio
import logging
import os
import uuid
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Path as PathParam, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from ..models.chatbot import SESSION_ID_PATTERN
from ..models.chatbot import (
    Attachment,
    ChatRequest,
    ChatResponse,
    ConversationHistory,
    DeleteResponse,
    ResetResponse,
    SessionInfo,
    ToolCall,
)
from ..errors import internal_error
from ..integrations.service_bindings import BindingConfigurationError
from ..security import AuthenticatedUser, require_user
from ..agent.session_store import SessionNotFoundError, get_session_store

# Output directory for agent-generated files
OUTPUT_DIR = Path(__file__).parent.parent / "agent" / "output"

logger = logging.getLogger(__name__)

# How many agent runs may execute at the same time in this process. Agent runs
# load CatBoost models and compute SHAP values; the default 1 keeps the memory
# profile of the former (blocking) behaviour within the 1.5 GB app limit while
# the event loop stays free for health checks and dashboard reads.
AGENT_MAX_CONCURRENT_RUNS = max(1, int(os.getenv("AGENT_MAX_CONCURRENT_RUNS", "1")))
_agent_run_slots = asyncio.Semaphore(AGENT_MAX_CONCURRENT_RUNS)

# Every chatbot route requires a signed-in user. The UI downloads attachments
# with fetch() through the approuter (session cookie), so the file route is
# protected too.
router = APIRouter(
    prefix="/chatbot",
    tags=["chatbot"],
    dependencies=[Depends(require_user)],
)


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    user: AuthenticatedUser = Depends(require_user),
) -> ChatResponse:
    """
    Send a message to the forecasting agent and get a response.

    Creates a new session if session_id is not provided.
    Sessions persist across requests for multi-turn conversations.

    Parameters
    ----------
    request : ChatRequest
        The chat request containing the message and optional session_id

    Returns
    -------
    ChatResponse
        The agent's response with session_id for continuation
    """
    session_store = get_session_store()
    session_id = request.session_id or str(uuid.uuid4())

    # Message content is not logged (it can contain business data).
    logger.info("Chat request for session %s (%d characters)", session_id, len(request.message))

    # Get or create session (bound to the caller; another user's id -> 404)
    try:
        session = session_store.get_or_create(session_id, owner_id=user.user_id)
    except SessionNotFoundError:
        raise HTTPException(status_code=404, detail="Session not found") from None

    # Clear previously generated files before this query
    session.session_manager.clear_generated_files()

    try:
        # The agent run (LLM calls, CatBoost, SHAP) is blocking and can take
        # minutes: run it in a worker thread so the event loop keeps serving
        # other users (finding F22-02416). run_in_threadpool copies the
        # contextvars, and run_query sets the session context itself.
        async with _agent_run_slots:
            result = await run_in_threadpool(session.run_query, request.message)

        # Convert tool calls to response model
        tool_calls = [
            ToolCall(name=tc["name"], args=tc.get("args", {}))
            for tc in result.get("tool_calls", [])
        ]

        # Build attachments from generated files
        attachments = []
        for file_path in session.session_manager.get_generated_files():
            path = Path(file_path)
            if path.exists():
                suffix = path.suffix.lower()
                if suffix in [".png", ".jpg", ".jpeg"]:
                    file_type = "image"
                elif suffix == ".pdf":
                    file_type = "pdf"
                elif suffix == ".csv":
                    file_type = "csv"
                elif suffix == ".docx":
                    file_type = "docx"
                else:
                    file_type = suffix.lstrip(".")
                # Only files listed here can be downloaded, and only by this user.
                session.attachment_files.add(path.name)
                attachments.append(
                    Attachment(
                        filename=path.name,
                        file_type=file_type,
                        url=f"/api/chatbot/files/{path.name}",
                    )
                )

        return ChatResponse(
            session_id=session_id,
            message=result["final_response"],
            tool_calls=tool_calls,
            attachments=attachments,
        )
    except BindingConfigurationError:
        # Missing/invalid AI Core or HANA binding: main.py answers 503 with a
        # value-free message that says which binding to set up.
        raise
    except Exception as e:
        # Exception text stays in the log (finding F22-02432).
        raise internal_error("The agent could not answer this request", logger, e) from None


@router.get("/session/{session_id}", response_model=SessionInfo)
async def get_session_info(
    session_id: str = PathParam(..., pattern=SESSION_ID_PATTERN),
    user: AuthenticatedUser = Depends(require_user),
) -> SessionInfo:
    """
    Get information about an existing session.

    Returns session metadata including origin date, scenarios,
    predictions, and model state.

    Parameters
    ----------
    session_id : str
        The session identifier

    Returns
    -------
    SessionInfo
        Session information and state summary
    """
    session_store = get_session_store()
    session = session_store.get(session_id, owner_id=user.user_id)

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    info = session.get_info()
    return SessionInfo(**info)


@router.delete("/session/{session_id}", response_model=DeleteResponse)
async def delete_session(
    session_id: str = PathParam(..., pattern=SESSION_ID_PATTERN),
    user: AuthenticatedUser = Depends(require_user),
) -> DeleteResponse:
    """
    Delete a session and free resources.

    Parameters
    ----------
    session_id : str
        The session identifier

    Returns
    -------
    DeleteResponse
        Confirmation of deletion
    """
    session_store = get_session_store()
    deleted = session_store.delete(session_id, owner_id=user.user_id)

    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")

    logger.info(f"Deleted session {session_id}")
    return DeleteResponse(status="deleted", session_id=session_id)


@router.get("/session/{session_id}/history", response_model=ConversationHistory)
async def get_conversation_history(
    session_id: str = PathParam(..., pattern=SESSION_ID_PATTERN),
    limit: int = Query(50, ge=1, le=200, description="Maximum number of messages (1-200)"),
    user: AuthenticatedUser = Depends(require_user),
) -> ConversationHistory:
    """
    Get conversation history for a session.

    Parameters
    ----------
    session_id : str
        The session identifier
    limit : int
        Maximum number of messages to return (default 50)

    Returns
    -------
    ConversationHistory
        The conversation messages
    """
    session_store = get_session_store()
    session = session_store.get(session_id, owner_id=user.user_id)

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    history = session.get_history(limit=limit)
    return ConversationHistory(**history)


@router.post("/session/{session_id}/reset", response_model=ResetResponse)
async def reset_session(
    session_id: str = PathParam(..., pattern=SESSION_ID_PATTERN),
    user: AuthenticatedUser = Depends(require_user),
) -> ResetResponse:
    """
    Reset a session's state while preserving conversation history.

    Clears scenarios, predictions, and cached models.

    Parameters
    ----------
    session_id : str
        The session identifier

    Returns
    -------
    ResetResponse
        Confirmation of reset
    """
    session_store = get_session_store()
    session = session_store.get(session_id, owner_id=user.user_id)

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    session.reset()
    logger.info(f"Reset session {session_id}")
    return ResetResponse(status="reset", session_id=session_id)


@router.get("/sessions", response_model=List[SessionInfo])
async def list_sessions(
    user: AuthenticatedUser = Depends(require_user),
) -> List[SessionInfo]:
    """
    List the caller's active sessions.

    Returns
    -------
    List[SessionInfo]
        Summaries of the sessions owned by the signed-in user
    """
    session_store = get_session_store()
    sessions = session_store.list_sessions(owner_id=user.user_id)
    return [SessionInfo(**s) for s in sessions]


@router.post("/cleanup")
async def cleanup_sessions(
    user: AuthenticatedUser = Depends(require_user),
) -> dict:
    """
    Clean up expired sessions.

    Removes sessions that have been inactive longer than the TTL.

    Returns
    -------
    dict
        Number of sessions removed
    """
    session_store = get_session_store()
    removed = session_store.cleanup_expired()
    logger.info(f"Cleaned up {removed} expired sessions")
    return {"removed": removed, "active": session_store.active_count}


@router.get("/files/{filename}")
async def get_file(
    filename: str,
    user: AuthenticatedUser = Depends(require_user),
) -> FileResponse:
    """
    Serve a file from the agent output directory.

    Used to retrieve images, CSVs, and PDFs generated by agent tools. Only
    files that were returned as attachments to one of the caller's own
    sessions can be downloaded; any other name answers 404.

    Parameters
    ----------
    filename : str
        Name of the file to retrieve
    user : AuthenticatedUser
        Validated caller identity

    Returns
    -------
    FileResponse
        The requested file with appropriate content type
    """
    # Security: Validate filename (prevent path traversal)
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    if not get_session_store().owns_file(filename, owner_id=user.user_id):
        raise HTTPException(status_code=404, detail="File not found")

    file_path = OUTPUT_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    # Determine media type based on file extension
    suffix = file_path.suffix.lower()
    media_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".csv": "text/csv",
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }
    media_type = media_types.get(suffix, "application/octet-stream")

    return FileResponse(
        path=file_path,
        media_type=media_type,
        filename=filename,
    )


__all__ = ["router"]
