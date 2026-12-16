"""Chat assistant sessions and the Server-Sent Events (SSE) stream of one turn.

Flow of one chat turn (``POST /api/assistant/chat``):

1. The router validates the request; this module resolves the conversation id
   from the *authenticated* user and role (never from the request body).
2. ``stream_chat_turn`` runs the role's ``AgentRuntime.astream`` in a
   producer task inside ``authz.agent_company_scope(user)``, so every tool
   sees the caller's role and company codes.
3. Runtime events are translated into SSE events for the UI:

   ============  ==============================================================
   ``progress``  ``{tool, label, status: running|done|error}`` tool activity
   ``token``     ``{text}`` piece of the answer while it is generated
   ``client_action``  ``{type: navigate, path}`` from ``open_page``
   ``action_result``  ``{tool, ok, message}`` a confirmed action ran
   ``confirmation``   ``{text, cards: [...]}`` write action(s) wait for approval
   ``final``     ``{text, tools_used}`` the complete answer of the turn
   ``error``     ``{message}`` the turn failed
   ``done``      ``{}`` end of stream
   ============  ==============================================================

A ``: keep-alive`` comment is sent every 15 seconds so proxies (approuter,
CF router) keep the connection open during long tool calls.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from typing import Any, AsyncIterator, Dict, List, Optional
from uuid import uuid4

from langchain_core.messages import AIMessage

from ..agent.chat_runtime import get_chat_runtime
from ..agent.context import build_session_context_message, wrap_turn_with_page_context
from ..agent.memory import ContextBusyError
from ..agent.runtime import AgentRuntime
from ..agent.tools import WRITE_TOOL_NAMES
from ..agent.tools.action_tools import describe_action
from ..authz import agent_company_scope, allowed_company_codes, can_access_company
from ..models.assistant import ChatRequest, PageContext
from ..security import AuthenticatedUser
from .ai_guidance_service import _emit_turn_token_usage, _extract_trace_metadata
from .monitoring_service import list_visible_cycles

logger = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 15.0

# Progress text shown in the chat panel while a tool runs.
TOOL_LABELS: Dict[str, str] = {
    "load_skill": "Reading guidance",
    "get_currency_forecast_snapshot": "Reading the currency forecast",
    "analyze_currency_accuracy_history": "Checking past accuracy",
    "analyze_payer_concentration": "Checking customer concentration",
    "inspect_bp_submission_and_overrides": "Reviewing the submitted values",
    "get_active_risk_alerts": "Checking risk alerts",
    "inspect_sales_plan_and_bank_evidence": "Checking sales plan and bank evidence",
    "get_cycle_monitoring_summary": "Reading the monitoring overview",
    "get_currency_drilldown": "Opening the currency breakdown",
    "find_customers": "Looking up customers",
    "get_customer_profile": "Reading the customer profile",
    "get_customer_payment_history": "Analysing payment history",
    "get_submission": "Reading the submission",
    "check_submission_readiness": "Checking what is missing before submit",
    "list_my_notifications": "Reading notifications",
    "get_consolidation_overview": "Reading the consolidation",
    "get_accuracy_audit": "Comparing AI and BP accuracy",
    "get_model_run_history": "Reading model runs",
    "query_audit_trail": "Searching the audit trail",
    "get_recalc_job_status": "Checking the recalculation job",
    "open_page": "Opening the page",
    "propose_line_override": "Saving the forecast change",
    "reset_line_to_ai": "Resetting the line to the AI value",
    "submit_forecast": "Submitting the forecast",
    "start_revision": "Starting a new revision",
    "reply_to_notification": "Sending the reply",
    "send_nudge": "Sending the reminder",
    "approve_submission": "Approving the forecast",
    "reject_submission": "Requesting changes",
    "trigger_recalculate": "Recalibrating the forecast",
}


def conversation_id(user: AuthenticatedUser, session_id: str) -> str:
    """Return the stored conversation id of a session.

    The id is derived from the authenticated user and the active role, so a
    user can only reach their own conversations, and switching role starts a
    separate one. The user id is hashed: ``ARCF_AGENT_MEMORY`` never stores a
    plain user name in its key.
    """
    user_hash = hashlib.sha256(user.user_id.encode("utf-8")).hexdigest()[:24]
    return f"chat:{user.active_role.value}:{user_hash}:{session_id}"


def _sse(event: str, data: Dict[str, Any]) -> str:
    """Format one Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


async def create_session(user: AuthenticatedUser) -> str:
    """Start a chat session and store its pinned session-context message.

    Args:
        user: The signed-in caller.

    Returns:
        The new session id (32 hex characters).
    """
    runtime = await get_chat_runtime(user.active_role)
    codes = allowed_company_codes(user)
    visible = await asyncio.to_thread(list_visible_cycles, codes)
    message = build_session_context_message(user, codes, visible["cycles"], visible["default_cycle"])
    session_id = uuid4().hex
    await runtime.seed_context(conversation_id(user, session_id), [message])
    return session_id


async def delete_session(user: AuthenticatedUser, session_id: str) -> None:
    """Forget the conversation of a session (only the caller's own)."""
    runtime = await get_chat_runtime(user.active_role)
    await runtime.clear_context(conversation_id(user, session_id))


async def session_exists(user: AuthenticatedUser, session_id: str) -> bool:
    """Return True when the caller has a stored conversation for this session."""
    runtime = await get_chat_runtime(user.active_role)
    return await runtime.has_context(conversation_id(user, session_id))


def sanitize_page_context(user: AuthenticatedUser, page: Optional[PageContext]) -> Dict[str, Optional[str]]:
    """Keep only page hints the caller may see (a BP never names another entity).

    The model treats the page context as a hint; the tools still enforce the
    scope. Dropping out-of-scope values avoids confusing the model.
    """
    if page is None:
        return {}
    values = page.model_dump()
    if values.get("company_code"):
        values["company_code"] = values["company_code"].upper()
        if not can_access_company(user, values["company_code"]):
            values["company_code"] = None
    if values.get("currency"):
        values["currency"] = values["currency"].upper()
    return values


def _final_text(messages: List[Any]) -> str:
    """Return the text of the last AI message (also when it holds tool calls)."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            content = message.content
            if isinstance(content, str):
                return content.strip()
            parts = [
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict) and block.get("type") in {"text", "output_text"}
            ]
            return "\n".join(p for p in parts if p).strip()
    return ""


# Prefix of the tool result the runtime writes when the user cancels a card.
CANCELLED_PREFIX = "Not executed:"


def _tool_end_events(event: Dict[str, Any]) -> List[str]:
    """Translate a runtime ``tool_end`` event into SSE events."""
    name = event.get("name") or ""
    raw = str(event.get("content") or "")
    if name in WRITE_TOOL_NAMES and raw.startswith(CANCELLED_PREFIX):
        # The user cancelled the card: no progress step, just a neutral note.
        return [_sse("action_result", {"tool": name, "ok": False, "cancelled": True, "message": "Action cancelled"})]
    status = "error" if event.get("status") == "error" else "done"
    try:
        content = json.loads(event.get("content") or "{}")
    except (TypeError, ValueError):
        content = {}
    if isinstance(content, dict) and content.get("error"):
        status = "error"
    out = [_sse("progress", {"tool": name, "label": TOOL_LABELS.get(name, name), "status": status})]
    if name == "open_page" and isinstance(content, dict) and content.get("client_action"):
        out.append(_sse("client_action", content["client_action"]))
    if name in WRITE_TOOL_NAMES:
        ok = status == "done"
        message = (content.get("result") if ok else content.get("error")) if isinstance(content, dict) else None
        out.append(_sse("action_result", {"tool": name, "ok": ok, "message": message or event.get("content")}))
    return out


async def stream_chat_turn(
    user: AuthenticatedUser,
    body: ChatRequest,
    *,
    route: str,
    client_host: Optional[str],
    correlation_id: Optional[str],
) -> AsyncIterator[str]:
    """Run one chat turn and yield its SSE events (see module docstring).

    Args:
        user: The signed-in caller (role and company codes come from here).
        body: Validated chat request.
        route, client_host, correlation_id: Values for token usage logging.
    """
    runtime: AgentRuntime = await get_chat_runtime(user.active_role)
    context_id = conversation_id(user, body.session_id)
    text = body.message.strip()
    if not text and body.decision:
        text = "Confirmed." if body.decision == "approve" else "Cancelled. Do not run this action."
    text = wrap_turn_with_page_context(text, sanitize_page_context(user, body.page_context))

    queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()

    async def produce() -> None:
        # The company/role scope is bound inside this task only, so no
        # context variable has to survive across the generator's yields.
        try:
            with agent_company_scope(user):
                async for event in runtime.astream(text, context_id, decision=body.decision):
                    await queue.put(event)
        except Exception as exc:  # pragma: no cover - astream reports errors as events
            await queue.put({"type": "error", "error": exc})
        finally:
            await queue.put(None)

    started = time.perf_counter()
    task = asyncio.create_task(produce())
    try:
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_SECONDS)
            except asyncio.TimeoutError:
                yield ": keep-alive\n\n"
                continue
            if event is None:
                break
            kind = event["type"]
            if kind == "token":
                yield _sse("token", {"text": event["text"]})
            elif kind == "tool_start":
                name = event["name"]
                yield _sse("progress", {"tool": name, "label": TOOL_LABELS.get(name, name), "status": "running"})
            elif kind == "tool_end":
                for chunk in _tool_end_events(event):
                    yield chunk
            elif kind == "result":
                result = event["result"]
                tools_used, _skills = _extract_trace_metadata(result.messages)
                _emit_turn_token_usage(
                    messages=result.messages,
                    formatter_message=None,
                    route=route,
                    method="POST",
                    user_id=user.user_id,
                    actor_type="human",
                    client_host=client_host,
                    model=runtime.config.model.name,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    correlation_id=correlation_id,
                )
                if result.status == "input_required" and result.pending_action:
                    calls = result.pending_action.get("tool_calls", [])
                    cards = [
                        describe_action(call["name"], call.get("args") or {})
                        for call in calls
                        if call["name"] in WRITE_TOOL_NAMES
                    ]
                    yield _sse("confirmation", {"text": _final_text(result.messages), "cards": cards})
                else:
                    yield _sse("final", {"text": result.output_text, "tools_used": tools_used})
            elif kind == "error":
                exc = event["error"]
                if isinstance(exc, ContextBusyError):
                    message = "Another message of this conversation is still being answered. Please wait."
                else:
                    logger.exception("Chat assistant turn failed", exc_info=exc)
                    message = "The assistant could not complete this request. Please try again."
                yield _sse("error", {"message": message})
        yield _sse("done", {})
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
