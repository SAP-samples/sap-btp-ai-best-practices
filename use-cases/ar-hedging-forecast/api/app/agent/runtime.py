"""Assemble and run the embedded skill-aware LangGraph ReAct agent.

One ``AgentRuntime`` serves two use cases:
* the single-turn AI guidance card (``ai_guidance_service``), and
* the multi-turn chat assistant (``chat_runtime``), one runtime per role.

Prompt layout (most stable first, so the provider's prompt cache is reused):
1. tool definitions (``bind_tools``, fixed per runtime),
2. the system prompt, built once in ``__init__``: base/role prompt + skill
   catalogue (no dates, ids or user data),
3. a pinned first conversation message (chat: the session context), which
   history trimming and summarization never remove (``PINNED_ID_PREFIX``),
4. the conversation history, which only grows at the end,
5. the current user turn.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4
from weakref import WeakValueDictionary

from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.tools import BaseTool
from langgraph.graph import END, MessagesState, START, StateGraph
from langgraph.prebuilt import ToolNode

from .config import AgentConfig, load_config
from .mcp import MCPManager
from .memory import ContextBusyError, ConversationStore, create_conversation_store
from .models import AgentResult, Attachment
from .providers import create_chat_model
from .skills import SkillLoader, catalogue_prompt

_APPROVAL_REPLIES = {
    "yes",
    "y",
    "ok",
    "okay",
    "approve",
    "approved",
    "confirm",
    "confirmed",
    "proceed",
    "go ahead",
    "yes please",
}


# Messages whose id starts with this prefix are pinned at the start of the
# conversation (e.g. the chat session context) and are never trimmed or
# summarized away.
PINNED_ID_PREFIX = "pinned:"

# Event callback used by ``astream``: receives one event dict at a time.
EventSink = Callable[[dict[str, Any]], Awaitable[None]]


class AgentState(MessagesState, total=False):
    """Hold the conversation messages and the conversation id."""

    context_id: str


class AgentRuntime:
    """Own the configured model, tools, graph, MCP clients, and memory store."""

    def __init__(
        self,
        config: AgentConfig,
        model: BaseChatModel,
        skill_loader: SkillLoader,
        mcp_manager: MCPManager,
        memory: ConversationStore,
        extra_tools: Sequence[BaseTool] = (),
        summary_model: BaseChatModel | None = None,
        prompt_prefix: str | None = None,
    ) -> None:
        """Initialize and compile one reusable agent runtime.

        Args:
            config: Validated agent configuration.
            model: Chat model used by the ReAct loop.
            skill_loader: Skill catalogue (optionally filtered per role).
            mcp_manager: MCP client manager (tools appended after ours).
            memory: Conversation store.
            extra_tools: Domain tools bound to the model.
            summary_model: Optional cheaper model for history summarization.
            prompt_prefix: System prompt text before the skill catalogue.
                Defaults to ``config.base_prompt``; the chat assistant passes
                the base prompt plus the role block.
        """
        self.config = config
        self.model = model
        self.skill_loader = skill_loader
        self.mcp_manager = mcp_manager
        self.memory = memory
        self.tools = [skill_loader.tool(), *extra_tools, *mcp_manager.tools]
        self.approval_tools = set(config.approvals.tools)
        unknown = self.approval_tools - {tool.name for tool in self.tools}
        if unknown:
            raise ValueError(
                f"approvals.tools lists unknown tool(s): {', '.join(sorted(unknown))}"
            )
        summarization = config.summarization
        self.summarizer = (
            SummarizationMiddleware(
                model=summary_model or model,
                trigger=("tokens", summarization.trigger_tokens),
                keep=("messages", summarization.keep_messages),
            )
            if summarization.enabled
            else None
        )
        # Built once: identical bytes on every turn keep the prompt cache valid.
        self.system_prompt = catalogue_prompt(
            prompt_prefix or config.base_prompt, skill_loader.scan()
        )
        self.graph = self._build_graph()
        self._context_locks: WeakValueDictionary[str, asyncio.Lock] = (
            WeakValueDictionary()
        )

    @classmethod
    async def create(
        cls,
        config_path: str | Path,
        extra_tools: Sequence[BaseTool] = (),
    ) -> "AgentRuntime":
        """Create a runtime from YAML and initialize enabled integrations."""
        config = load_config(config_path)
        if config.approvals.tools and not config.memory.enabled:
            raise ValueError(
                "approvals.tools requires memory.enabled so the pending action "
                "survives until the user's next message"
            )
        skill_loader = SkillLoader(
            config.skills.directory,
            config.skills.max_loaded_characters,
            config.skills.allowed,
        )
        mcp_manager = await MCPManager.create(config.mcp)
        memory = create_conversation_store(config.memory)
        try:
            await asyncio.to_thread(memory.ensure)
            model = create_chat_model(config.model)
            summary_settings = config.summarization.model
            summary_model = (
                create_chat_model(summary_settings) if summary_settings else None
            )
            return cls(
                config,
                model,
                skill_loader,
                mcp_manager,
                memory,
                extra_tools,
                summary_model,
            )
        except Exception:
            await mcp_manager.aclose()
            memory.close()
            raise

    async def __aenter__(self) -> "AgentRuntime":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.aclose()

    async def ainvoke(
        self,
        text: str,
        context_id: str,
        attachments: Sequence[Attachment] = (),
        response_model: type[Any] | dict[str, Any] | None = None,
        decision: str | None = None,
        emit: EventSink | None = None,
    ) -> AgentResult:
        """Run one multi-turn ReAct invocation with optional structured output.

        Args:
            text: The user's message for this turn.
            context_id: Conversation id (1-256 characters).
            attachments: Optional image/PDF attachments.
            response_model: Optional schema for a final structured answer.
            decision: ``"approve"`` or ``"reject"`` for a pending write action
                (confirmation card). ``None`` falls back to the text reply:
                approval words ("yes", "confirm"...) approve, anything else
                rejects.
            emit: Optional async callback receiving progress events (see
                ``astream``).

        Returns:
            The turn result. ``status == "input_required"`` and
            ``pending_action`` are set when a write action waits for approval.
        """
        normalized_context = _validate_context_id(context_id)
        if not text.strip():
            raise ValueError("User text cannot be empty")

        async with self._context_lock(normalized_context):
            owner = uuid4().hex
            await self._acquire_lease(normalized_context, owner)
            try:
                return await self._ainvoke_serialized(
                    text,
                    normalized_context,
                    owner,
                    attachments,
                    response_model,
                    decision,
                    emit,
                )
            except BaseException:
                with contextlib.suppress(Exception):
                    await self._run_memory_operation(
                        self.memory.release, normalized_context, owner
                    )
                raise

    async def astream(
        self,
        text: str,
        context_id: str,
        decision: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Run one turn and yield progress events while it runs.

        Events (dicts with a ``type`` key):
        * ``token``: ``{"text"}`` piece of model text as it is generated.
        * ``tool_start``: ``{"name", "args"}`` a tool is about to run.
        * ``tool_end``: ``{"name", "status", "content"}`` a tool finished.
        * ``result``: ``{"result": AgentResult}`` the turn is complete.
        * ``error``: ``{"error": Exception}`` the turn failed.

        The turn runs in a task created inside this generator, so it inherits
        the caller's context variables (``authz.agent_company_scope``).
        """
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def emit(event: dict[str, Any]) -> None:
            await queue.put(event)

        async def runner() -> None:
            try:
                result = await self.ainvoke(text, context_id, decision=decision, emit=emit)
                await queue.put({"type": "result", "result": result})
            except Exception as exc:  # reported to the caller as an event
                await queue.put({"type": "error", "error": exc})
            finally:
                await queue.put(None)

        task = asyncio.create_task(runner())
        try:
            while (event := await queue.get()) is not None:
                yield event
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    async def seed_context(self, context_id: str, messages: Sequence[BaseMessage]) -> None:
        """Start a conversation with fixed opening messages (e.g. session context).

        Replaces any stored state of ``context_id``. Messages whose id starts
        with ``PINNED_ID_PREFIX`` stay first for the whole conversation.
        """
        normalized_context = _validate_context_id(context_id)
        async with self._context_lock(normalized_context):
            await self._run_memory_operation(self.memory.clear, normalized_context)
            owner = uuid4().hex
            await self._acquire_lease(normalized_context, owner)
            try:
                stored = await self._run_memory_operation(self.memory.load, normalized_context)
                await self._run_memory_operation(
                    self.memory.save,
                    normalized_context,
                    owner,
                    stored.version,
                    list(messages),
                    None,
                )
            except BaseException:
                with contextlib.suppress(Exception):
                    await self._run_memory_operation(
                        self.memory.release, normalized_context, owner
                    )
                raise

    async def has_context(self, context_id: str) -> bool:
        """Return True when a conversation with stored messages exists."""
        stored = await self._run_memory_operation(
            self.memory.load, _validate_context_id(context_id)
        )
        return bool(stored.messages)

    async def _acquire_lease(self, context_id: str, owner: str) -> None:
        settings = self.config.memory
        loop = asyncio.get_running_loop()
        deadline = loop.time() + settings.lock_wait_seconds
        delay = 0.2
        while True:
            acquired = await self._run_memory_operation(
                self.memory.acquire, context_id, owner, settings.lease_seconds
            )
            if acquired:
                return
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise ContextBusyError(
                    f"Another request for conversation {context_id!r} is still running"
                )
            await asyncio.sleep(min(delay, remaining))
            delay = min(delay * 2, 2.0)

    async def _ainvoke_serialized(
        self,
        text: str,
        context_id: str,
        owner: str,
        attachments: Sequence[Attachment],
        response_model: type[Any] | dict[str, Any] | None,
        decision: str | None = None,
        emit: EventSink | None = None,
    ) -> AgentResult:
        stored = await self._run_memory_operation(self.memory.load, context_id)
        history = list(stored.messages)
        if stored.pending_action:
            if decision in ("approve", "reject"):
                approved = decision == "approve"
            else:
                approved = text.strip().lower().rstrip(".!") in _APPROVAL_REPLIES
            resolved = await self._resolve_pending_action(
                stored.pending_action, text, approved=approved
            )
            history.extend(resolved)
            if emit is not None:
                for message in resolved:
                    await emit(_tool_end_event(message))
        current = _human_message(text, attachments, self.config.model.provider)
        initial: AgentState = {
            "messages": [*history, current],
            "context_id": context_id,
        }
        run_config = {"recursion_limit": self.config.recursion_limit}
        if emit is None:
            final = await self.graph.ainvoke(initial, run_config)
        else:
            final = await self._stream_graph(initial, run_config, emit)
        messages = list(final["messages"])
        held = messages[-1]
        if isinstance(held, AIMessage) and held.tool_calls:
            pending = {
                "tool_calls": [
                    {"name": call["name"], "args": call["args"], "id": call["id"]}
                    for call in held.tool_calls
                ]
            }
            await self._run_memory_operation(
                self.memory.save,
                context_id,
                owner,
                stored.version,
                self._history_to_store(messages),
                pending,
            )
            return AgentResult(
                output_text=_approval_request_text(held),
                messages=messages,
                status="input_required",
                pending_action=pending,
            )

        last = _last_final_ai_message(messages)
        output_text = _message_text(last)
        parsed: Any | None = None
        formatter_message: BaseMessage | None = None
        if response_model is not None:
            formatter = self.model.with_structured_output(
                response_model, include_raw=True
            )
            formatted = await formatter.ainvoke(
                [
                    SystemMessage(
                        content=(
                            "Return the requested structured object using only the original "
                            "request and the completed agent investigation answer. "
                            "Preserve all verified figures accurately and do not invent facts."
                        )
                    ),
                    HumanMessage(
                        content=f"Original request:\n{text}\n\nAgent investigation answer:\n{output_text}"
                    ),
                ]
            )
            if isinstance(formatted, dict) and "parsed" in formatted:
                parsed = formatted.get("parsed")
                formatter_message = formatted.get("raw")
                if parsed is None and formatted.get("parsing_error"):
                    raise RuntimeError(
                        f"Structured output parsing failed: {formatted['parsing_error']}"
                    )
            else:
                parsed = formatted
        await self._run_memory_operation(
            self.memory.save,
            context_id,
            owner,
            stored.version,
            self._history_to_store(messages),
            None,
        )
        return AgentResult(
            output_text=output_text,
            output_parsed=parsed,
            messages=messages,
            formatter_message=formatter_message,
        )

    async def _stream_graph(
        self,
        initial: AgentState,
        run_config: dict[str, Any],
        emit: EventSink,
    ) -> dict[str, Any]:
        """Run the graph with LangGraph streaming and forward progress events.

        ``messages`` mode gives model tokens, ``updates`` mode the finished
        model/tool steps, ``values`` mode the full state after each step (the
        last one is the final state).
        """
        final: dict[str, Any] | None = None
        async for mode, data in self.graph.astream(
            initial, run_config, stream_mode=["messages", "updates", "values"]
        ):
            if mode == "messages":
                chunk, metadata = data
                if metadata.get("langgraph_node") == "agent" and isinstance(chunk, AIMessageChunk):
                    piece = _message_text(chunk)
                    if piece:
                        await emit({"type": "token", "text": piece})
            elif mode == "updates":
                for node, update in (data or {}).items():
                    produced = (update or {}).get("messages", []) if isinstance(update, dict) else []
                    if node == "agent":
                        for message in produced:
                            calls = getattr(message, "tool_calls", None) or []
                            # Calls held for approval do not run in this turn.
                            if any(c["name"] in self.approval_tools for c in calls):
                                continue
                            for call in calls:
                                await emit(
                                    {"type": "tool_start", "name": call["name"], "args": call["args"]}
                                )
                    elif node == "tools":
                        for message in produced:
                            if isinstance(message, ToolMessage):
                                await emit(_tool_end_event(message))
            elif mode == "values":
                final = data
        if final is None:
            raise RuntimeError("Agent graph produced no state")
        return final

    async def _resolve_pending_action(
        self,
        pending: dict[str, Any],
        reply: str,
        approved: bool | None = None,
    ) -> list[ToolMessage]:
        """Run (approved) or decline (rejected) the tool calls held for approval.

        Args:
            pending: Stored ``{"tool_calls": [...]}``.
            reply: The user's message of this turn.
            approved: Explicit decision; ``None`` derives it from ``reply``.
        """
        calls = pending.get("tool_calls", [])
        if approved is None:
            approved = reply.strip().lower().rstrip(".!") in _APPROVAL_REPLIES
        if not approved:
            return [
                ToolMessage(
                    content=f"Not executed: the user did not approve this action and replied: {reply}",
                    tool_call_id=call["id"],
                    name=call["name"],
                    status="error",
                )
                for call in calls
            ]
        tools = {tool.name: tool for tool in self.tools}
        results: list[ToolMessage] = []
        for call in calls:
            tool = tools.get(call["name"])
            try:
                if tool is None:
                    raise LookupError(f"tool {call['name']!r} is no longer available")
                result = await tool.ainvoke({**call, "type": "tool_call"})
            except Exception as exc:
                result = ToolMessage(
                    content=f"Error: {type(exc).__name__}: {exc}",
                    tool_call_id=call["id"],
                    name=call["name"],
                    status="error",
                )
            results.append(result)
        return results

    def _history_to_store(self, messages: Sequence[BaseMessage]) -> list[BaseMessage]:
        """Strip attachment bytes and keep the last ``max_messages`` messages.

        Pinned opening messages (``PINNED_ID_PREFIX``) are always kept first.
        """
        cleaned = [_without_attachment_bytes(message) for message in messages]
        pinned, rest = _split_pinned(cleaned)
        trimmed = trim_messages(
            rest,
            max_tokens=max(1, self.config.memory.max_messages - len(pinned)),
            token_counter=len,
            strategy="last",
            start_on="human",
        )
        return [*pinned, *trimmed]

    def _context_lock(self, context_id: str) -> asyncio.Lock:
        lock = self._context_locks.get(context_id)
        if lock is None:
            lock = asyncio.Lock()
            self._context_locks[context_id] = lock
        return lock

    async def _run_memory_operation(
        self,
        operation: Callable[..., Any],
        *args: Any,
    ) -> Any:
        task = asyncio.create_task(asyncio.to_thread(operation, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            try:
                task.result()
            except Exception as exc:
                raise RuntimeError(
                    "Conversation storage failed while cancellation was pending"
                ) from exc
            raise

    async def clear_context(self, context_id: str) -> None:
        normalized_context = _validate_context_id(context_id)
        async with self._context_lock(normalized_context):
            await self._run_memory_operation(self.memory.clear, normalized_context)

    async def aclose(self) -> None:
        """Close MCP clients and persistence resources."""
        await self.mcp_manager.aclose()
        await asyncio.to_thread(self.memory.close)

    def _build_graph(self) -> Any:
        """Compile START -> compact_context -> agent <-> tools -> END."""
        model_with_tools = self.model.bind_tools(self.tools)

        async def compact_context(state: AgentState) -> dict[str, list[Any]]:
            limit = self.config.tool_output.max_output_characters
            messages = list(state["messages"])
            truncated: list[BaseMessage] = []
            for index, message in enumerate(messages):
                if not isinstance(message, ToolMessage):
                    continue
                text = _message_text(message)
                if len(text) <= limit:
                    continue
                shortened = message.model_copy(
                    update={
                        "content": text[:limit]
                        + f"\n[tool output truncated: {len(text) - limit} characters omitted]"
                    }
                )
                messages[index] = shortened
                truncated.append(shortened)
            if self.summarizer is not None:
                pinned, rest = _split_pinned(messages)
                update = await self.summarizer.abefore_model({"messages": rest}, None)
                if update:
                    # update = [RemoveMessage(all), summary, *recent]. Put the
                    # pinned opening messages back in front of the summary.
                    new_messages = list(update["messages"])
                    if new_messages and isinstance(new_messages[0], RemoveMessage):
                        return {"messages": [new_messages[0], *pinned, *new_messages[1:]]}
                    return update
            return {"messages": truncated}

        def route_after_agent(state: AgentState) -> str:
            calls = getattr(state["messages"][-1], "tool_calls", None) or []
            if not calls or any(call["name"] in self.approval_tools for call in calls):
                return END
            return "tools"

        async def agent_node(state: AgentState) -> dict[str, list[BaseMessage]]:
            response = await model_with_tools.ainvoke(
                [SystemMessage(content=self.system_prompt), *state["messages"]]
            )
            return {"messages": [response]}

        builder = StateGraph(AgentState)
        builder.add_node("compact_context", compact_context)
        builder.add_node("agent", agent_node)
        builder.add_node("tools", ToolNode(self.tools, handle_tool_errors=True))
        builder.add_edge(START, "compact_context")
        builder.add_edge("compact_context", "agent")
        builder.add_conditional_edges("agent", route_after_agent, ["tools", END])
        builder.add_edge("tools", "compact_context")
        return builder.compile()


def is_pinned(message: BaseMessage) -> bool:
    """Return True for an opening message that must never be trimmed or summarized."""
    return str(getattr(message, "id", "") or "").startswith(PINNED_ID_PREFIX)


def _split_pinned(messages: Sequence[BaseMessage]) -> tuple[list[BaseMessage], list[BaseMessage]]:
    """Split leading pinned messages from the rest of the conversation."""
    count = 0
    for message in messages:
        if not is_pinned(message):
            break
        count += 1
    return list(messages[:count]), list(messages[count:])


def _tool_end_event(message: BaseMessage) -> dict[str, Any]:
    """Build the ``tool_end`` progress event of one tool result message."""
    return {
        "type": "tool_end",
        "name": getattr(message, "name", None),
        "status": getattr(message, "status", "success"),
        "content": _message_text(message),
    }


def _human_message(
    text: str,
    attachments: Sequence[Attachment],
    provider: str,
) -> HumanMessage:
    if not attachments:
        return HumanMessage(content=text)
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    content.extend(attachment.to_content_block(provider) for attachment in attachments)
    return HumanMessage(content=content)


def _without_attachment_bytes(message: BaseMessage) -> BaseMessage:
    if not isinstance(message, HumanMessage) or isinstance(message.content, str):
        return message
    blocks: list[Any] = []
    for block in message.content:
        if isinstance(block, dict) and block.get("type") in {"image", "file"}:
            name = block.get("filename") or "image"
            blocks.append(
                {
                    "type": "text",
                    "text": f"[attachment omitted from history: {name}, {block.get('mime_type')}]",
                }
            )
        else:
            blocks.append(block)
    return message.model_copy(update={"content": blocks})


def _approval_request_text(message: AIMessage) -> str:
    lines = [text] if (text := _message_text(message)) else []
    lines.append("Approval required before running:")
    for call in message.tool_calls:
        lines.append(f"- {call['name']}({json.dumps(call['args'], ensure_ascii=False)})")
    lines.append("Reply 'yes' to approve, or describe what to change.")
    return "\n".join(lines)


def _last_final_ai_message(messages: Sequence[BaseMessage]) -> AIMessage:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and not message.tool_calls:
            return message
    raise RuntimeError("Agent finished without a final AI message")


def _message_text(message: BaseMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    parts: list[str] = []
    for block in message.content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") in {"text", "output_text"}:
            parts.append(str(block.get("text", "")))
    return "\n".join(part for part in parts if part).strip()


def _validate_context_id(context_id: str) -> str:
    normalized = context_id.strip()
    if not normalized or len(normalized) > 256:
        raise ValueError("context_id must contain 1 to 256 characters")
    return normalized
