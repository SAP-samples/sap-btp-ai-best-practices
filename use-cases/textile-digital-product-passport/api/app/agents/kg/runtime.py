"""Assemble the skill-aware LangGraph ReAct runtime."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Literal, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime

from app.observability.llm_usage_logging import emit_llm_usage_event, extract_token_usage

from .config import AgentConfig, ModelSettings, load_config
from .mcp import MCPManager
from .memory import ConversationStore, NullConversationStore
from .models import AgentInvocationContext, AgentResult
from .providers import create_chat_model
from .skills import SkillLoader, catalogue_prompt


class AgentState(MessagesState, total=False):
    """Hold messages plus invocation-specific prompt and skill metadata."""

    context_id: str
    system_prompt: str
    available_skills: list[dict[str, str]]
    active_model: Literal["primary", "fallback"]


class AgentRuntime:
    """Own the configured model, tools, graph, MCP clients, and memory."""

    def __init__(
        self,
        config: AgentConfig,
        model: BaseChatModel,
        skill_loader: SkillLoader,
        mcp_manager: MCPManager,
        memory: ConversationStore,
        extra_tools: Sequence[BaseTool] = (),
        fallback_model: BaseChatModel | None = None,
    ) -> None:
        """Initialize and compile one reusable runtime."""

        self.config = config
        self.model = model
        self.fallback_model = fallback_model
        self.skill_loader = skill_loader
        self.mcp_manager = mcp_manager
        self.memory = memory
        self.tools = [skill_loader.tool(), *extra_tools, *mcp_manager.tools]
        self.graph = self._build_graph()

    @classmethod
    async def create(
        cls,
        config_path: str | Path,
        *,
        model_provider: str | None = None,
        model_name: str | None = None,
        fallback_model_provider: str | None = None,
        fallback_model_name: str | None = None,
        extra_tools: Sequence[BaseTool] = (),
        memory: ConversationStore | None = None,
        model: BaseChatModel | None = None,
        fallback_model: BaseChatModel | None = None,
    ) -> "AgentRuntime":
        """Create a runtime and initialize enabled integrations.

        Args:
            config_path: Agent YAML configuration path.
            model_provider: Application-owned provider override.
            model_name: Application-owned model-name override.
            fallback_model_provider: Application-owned fallback-provider override.
            fallback_model_name: Application-owned fallback-model-name override.
            extra_tools: Use-case-specific LangChain tools.
            memory: Optional application-owned conversation store.
            model: Optional injected chat model for isolated tests.
            fallback_model: Optional injected fallback model for isolated tests.

        Returns:
            Initialized runtime ready for invocations.
        """

        config = load_config(
            config_path,
            model_provider=model_provider,
            model_name=model_name,
            fallback_model_provider=fallback_model_provider,
            fallback_model_name=fallback_model_name,
        )
        skill_loader = SkillLoader(
            config.skills.directory, config.skills.max_loaded_characters
        )
        mcp_manager = await MCPManager.create(config.mcp)
        conversation_store = memory or NullConversationStore(config.memory.max_messages)
        try:
            await asyncio.to_thread(conversation_store.ensure)
            chat_model = model or create_chat_model(config.model)
            chat_fallback_model = fallback_model or (
                create_chat_model(config.fallback_model)
                if config.fallback_model is not None
                else None
            )
            return cls(
                config,
                chat_model,
                skill_loader,
                mcp_manager,
                conversation_store,
                fallback_model=chat_fallback_model,
                extra_tools=extra_tools,
            )
        except Exception:
            await mcp_manager.aclose()
            conversation_store.close()
            raise

    async def ainvoke(
        self,
        text: str,
        context_id: str,
        runtime_context: AgentInvocationContext,
        *,
        persist: bool = True,
    ) -> AgentResult:
        """Run one persisted multi-turn ReAct invocation.

        Args:
            text: Current user request.
            context_id: Validated conversation UUID string.
            runtime_context: Server-owned request and tool data.
            persist: Whether to save the user/final turn immediately.

        Returns:
            Final text and complete invocation messages.
        """

        if not text.strip():
            raise ValueError("User text cannot be empty")
        stored = await asyncio.to_thread(self.memory.load, context_id)
        history = [_stored_message(item) for item in stored]
        system_prompt = (
            f"{self.config.base_prompt.rstrip()}\n\n"
            f"Invocation context:\n{runtime_context.system_context.strip()}"
        )
        initial: AgentState = {
            "messages": [*history, HumanMessage(content=text)],
            "context_id": context_id,
            "system_prompt": system_prompt,
            "available_skills": [],
            "active_model": "primary",
        }
        # Bounded by the step limit and an overall timeout (finding #43);
        # asyncio.TimeoutError reaches the service, which answers 504.
        final = await asyncio.wait_for(
            self.graph.ainvoke(
                initial,
                {"recursion_limit": self.config.recursion_limit},
                context=runtime_context,
            ),
            timeout=self.config.invocation_timeout_seconds,
        )
        messages = list(final["messages"])
        output_text = _message_text(_last_final_ai_message(messages))
        if persist:
            await self.save_turn(context_id, text, output_text, stored=stored)
        return AgentResult(
            output_text=output_text,
            messages=messages,
            usage=_aggregate_usage(runtime_context.usage_records),
        )

    async def save_turn(
        self,
        context_id: str,
        user_text: str,
        assistant_text: str,
        *,
        stored: list[dict[str, str]] | None = None,
    ) -> None:
        """Persist one accepted user/final-assistant turn within the bound.

        Args:
            context_id: Conversation UUID string.
            user_text: Original user message.
            assistant_text: Accepted final grounded answer.
            stored: Optional history already loaded by the invocation.
        """

        history = stored
        if history is None:
            history = await asyncio.to_thread(self.memory.load, context_id)
        updated = [
            *history,
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ][-self.memory.max_messages :]
        await asyncio.to_thread(self.memory.save, context_id, updated)

    async def clear_context(self, context_id: str) -> None:
        """Delete one persisted conversation context when present."""

        await asyncio.to_thread(self.memory.clear, context_id)

    async def aclose(self) -> None:
        """Close MCP clients and persistence resources."""

        await self.mcp_manager.aclose()
        await asyncio.to_thread(self.memory.close)

    def _build_graph(self) -> Any:
        """Compile ``START -> load_skill_node -> agent -> tools -> agent``."""

        primary_model_with_tools = self.model.bind_tools(self.tools)
        fallback_model_with_tools = (
            self.fallback_model.bind_tools(self.tools)
            if self.fallback_model is not None
            else None
        )

        def load_skill_node(state: AgentState) -> dict[str, Any]:
            """Rescan skills and append their catalogue to this invocation."""

            summaries = self.skill_loader.scan()
            return {
                "system_prompt": catalogue_prompt(state["system_prompt"], summaries),
                "available_skills": [
                    {"name": item.name, "description": item.description}
                    for item in summaries
                ],
            }

        async def agent_node(
            state: AgentState,
            runtime: Runtime[AgentInvocationContext],
        ) -> dict[str, Any]:
            """Run one logged model turn with the current prompt and messages."""

            using_fallback = state.get("active_model") == "fallback"
            selected_model = (
                fallback_model_with_tools if using_fallback else primary_model_with_tools
            )
            selected_settings = (
                self.config.fallback_model if using_fallback else self.config.model
            )
            if selected_model is None or selected_settings is None:
                raise RuntimeError("Knowledge-graph agent fallback model is unavailable")
            messages = [SystemMessage(content=state["system_prompt"]), *state["messages"]]
            started = time.perf_counter()
            try:
                response = await selected_model.ainvoke(messages)
            except Exception as error:
                _log_model_turn(
                    runtime.context,
                    selected_settings,
                    started,
                    None,
                    "error",
                )
                if (
                    not using_fallback
                    and fallback_model_with_tools is not None
                    and self.config.fallback_model is not None
                    and _should_fail_over(error)
                ):
                    fallback_started = time.perf_counter()
                    try:
                        response = await fallback_model_with_tools.ainvoke(messages)
                    except Exception:
                        _log_model_turn(
                            runtime.context,
                            self.config.fallback_model,
                            fallback_started,
                            None,
                            "error",
                        )
                        raise
                    _log_model_turn(
                        runtime.context,
                        self.config.fallback_model,
                        fallback_started,
                        response,
                        "success",
                    )
                    return {"messages": [response], "active_model": "fallback"}
                raise
            _log_model_turn(
                runtime.context,
                selected_settings,
                started,
                response,
                "success",
            )
            return {"messages": [response]}

        builder = StateGraph(AgentState, context_schema=AgentInvocationContext)
        builder.add_node("load_skill_node", load_skill_node)
        builder.add_node("agent", agent_node)
        builder.add_node("tools", ToolNode(self.tools, handle_tool_errors=True))
        builder.add_edge(START, "load_skill_node")
        builder.add_edge("load_skill_node", "agent")
        builder.add_conditional_edges("agent", tools_condition)
        builder.add_edge("tools", "agent")
        return builder.compile()


def _log_model_turn(
    context: AgentInvocationContext,
    settings: ModelSettings,
    started: float,
    response: BaseMessage | None,
    outcome: str,
) -> None:
    """Emit exactly one structured usage event for a model turn."""

    usage = extract_token_usage(response)
    latency_ms = int((time.perf_counter() - started) * 1000)
    turn_index = len(context.usage_records) + 1
    record = {
        "turn_index": turn_index,
        "operation": "kg_agent_turn",
        "model": settings.name,
        "outcome": outcome,
        "input_tokens": usage.input_tokens,
        "cache_read_input_tokens": usage.cache_read_input_tokens,
        "cache_write_input_tokens": usage.cache_write_input_tokens,
        "input_total_tokens": usage.input_total_tokens,
        "output_tokens": usage.output_tokens,
        "reasoning_output_tokens": usage.reasoning_output_tokens,
        "total_tokens": usage.total_tokens,
        "latency_ms": latency_ms,
    }
    context.usage_records.append(record)
    emit_llm_usage_event(
        route=context.route,
        method=context.method,
        user_id=context.user_id,
        client_host=context.client_host,
        model=settings.name,
        llm_endpoint=settings.llm_endpoint,
        input_tokens=usage.input_tokens,
        cache_read_input_tokens=usage.cache_read_input_tokens,
        cache_write_input_tokens=usage.cache_write_input_tokens,
        input_total_tokens=usage.input_total_tokens,
        output_tokens=usage.output_tokens,
        reasoning_output_tokens=usage.reasoning_output_tokens,
        total_tokens=usage.total_tokens,
        outcome=outcome,
        latency_ms=latency_ms,
        correlation_id=context.correlation_id,
        operation="kg_agent_turn",
        turn_index=turn_index,
        subject_type=context.subject_type,
        subject_id=context.subject_id,
    )


def _should_fail_over(error: Exception) -> bool:
    """Return whether an upstream rate-limit or availability error can fail over.

    The SAP proxy usually preserves OpenAI-compatible ``status_code`` values,
    while some wrappers expose the status only through their response object.
    Authentication, validation, and other non-transient failures remain visible.
    """

    response = getattr(error, "response", None)
    for value in (getattr(error, "status_code", None), getattr(response, "status_code", None)):
        try:
            if int(value) in {429, 503}:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _aggregate_usage(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate normalized agent model-call records without double counting."""

    additive = (
        "input_tokens",
        "cache_read_input_tokens",
        "cache_write_input_tokens",
        "input_total_tokens",
        "output_tokens",
        "reasoning_output_tokens",
        "total_tokens",
        "latency_ms",
    )
    result: dict[str, Any] = {
        "model_calls": len(records),
        "backend_tool_calls": 0,
        "turns": [dict(record) for record in records],
    }
    for key in additive:
        result[key] = sum(int(record.get(key) or 0) for record in records)
    return result


def _stored_message(item: dict[str, str]) -> BaseMessage:
    """Convert one persisted role/content mapping to a message."""

    if item["role"] == "user":
        return HumanMessage(content=item["content"])
    return AIMessage(content=item["content"])


def _last_final_ai_message(messages: Sequence[BaseMessage]) -> AIMessage:
    """Return the newest AI message that does not request another tool."""

    for message in reversed(messages):
        if isinstance(message, AIMessage) and not message.tool_calls:
            return message
    raise RuntimeError("Agent finished without a final AI message")


def _message_text(message: BaseMessage) -> str:
    """Normalize string or standard-block content into plain text."""

    if isinstance(message.content, str):
        return message.content
    parts = [
        str(block.get("text", ""))
        for block in message.content
        if isinstance(block, dict) and block.get("type") in {"text", "output_text"}
    ]
    return "\n".join(filter(None, parts)).strip()
