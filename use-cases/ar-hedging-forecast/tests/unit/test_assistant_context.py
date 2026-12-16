"""Chat runtime behaviour: cache-friendly prompt layout, pinned context, approvals, streaming.

A scripted chat model (no LLM call) records every message list it receives,
so the tests can check exactly what the provider would get:

* the system prompt is byte-identical on every call,
* the pinned session context stays the first conversation message, also
  after history trimming and summarization,
* the page context only appears in the current user message,
* every call of turn N+1 starts with the full message list of turn N
  (the cached prefix never changes),
* write tools wait for an explicit decision; reject never runs them,
* ``astream`` emits token / tool / result events.

Run with:
    PYTHONPATH=api .venv/bin/python -m pytest tests/unit/test_assistant_context.py -q
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Iterator, List

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import tool
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from app.agent.config import ApprovalSettings, load_config
from app.agent.chat_runtime import CHAT_CONFIG_PATH
from app.agent.context import (
    SESSION_CONTEXT_ID,
    build_session_context_message,
    build_system_prompt,
    wrap_turn_with_page_context,
)
from app.agent.mcp import MCPManager
from app.agent.memory import InMemoryConversationStore
from app.agent.runtime import AgentRuntime
from app.agent.skills import SkillLoader
from app.security import AppRole, AuthenticatedUser


class ScriptedChatModel(BaseChatModel):
    """Chat model that returns scripted AI messages and records its inputs."""

    script: List[AIMessage]
    calls: List[List[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _next(self, messages: List[BaseMessage]) -> AIMessage:
        self.calls.append(list(messages))
        return self.script.pop(0)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Any = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        reply = self._next(messages)
        if reply.tool_calls:
            chunk = AIMessageChunk(
                content=reply.content,
                tool_call_chunks=[
                    {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                    for i, c in enumerate(reply.tool_calls)
                ],
            )
            yield ChatGenerationChunk(message=chunk)
            return
        for word in str(reply.content).split(" "):
            piece = ChatGenerationChunk(message=AIMessageChunk(content=word + " "))
            if run_manager:
                run_manager.on_llm_new_token(word + " ", chunk=piece)
            yield piece


WRITES: List[str] = []


@tool
def lookup(topic: str) -> str:
    """Read some data about a topic."""
    return json.dumps({"topic": topic, "value": 42})


@tool
def do_write(target: str) -> str:
    """Change data (needs approval)."""
    WRITES.append(target)
    return json.dumps({"result": f"written {target}"})


USER = AuthenticatedUser(
    user_id="u1",
    given_name="Robin",
    roles=(AppRole.HEDGE_MANAGER,),
    active_role=AppRole.HEDGE_MANAGER,
)


def _runtime(script: List[AIMessage], max_messages: int = 200) -> tuple[AgentRuntime, ScriptedChatModel]:
    config = load_config(CHAT_CONFIG_PATH)
    config = config.model_copy(
        update={
            "approvals": ApprovalSettings(tools=["do_write"]),
            "memory": config.memory.model_copy(update={"backend": "memory", "max_messages": max_messages}),
            "summarization": config.summarization.model_copy(update={"enabled": False}),
        }
    )
    model = ScriptedChatModel(script=list(script), calls=[])
    runtime = AgentRuntime(
        config,
        model,
        SkillLoader(config.skills.directory, config.skills.max_loaded_characters, ["workbench-user-guide"]),
        MCPManager(),
        InMemoryConversationStore(),
        extra_tools=[lookup, do_write],
        prompt_prefix=build_system_prompt(config.base_prompt, AppRole.HEDGE_MANAGER),
    )
    return runtime, model


def _session_message() -> HumanMessage:
    return build_session_context_message(
        USER,
        None,
        [{"origin_cycle": "2026-08", "company_code": "DEMO", "status": "DRAFT"}],
        "2026-08",
    )


def _tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def test_context_builders_are_deterministic():
    assert _session_message().content == _session_message().content
    assert _session_message().id == SESSION_CONTEXT_ID
    assert "Robin" in _session_message().content and "@" not in _session_message().content
    config = load_config(CHAT_CONFIG_PATH)
    prompt = build_system_prompt(config.base_prompt, AppRole.AUDITOR)
    assert prompt == build_system_prompt(config.base_prompt, AppRole.AUDITOR)
    assert prompt.index("You are Joule") < prompt.index("## Your user: Auditor")
    assert wrap_turn_with_page_context("hi", None) == "hi"
    wrapped = wrap_turn_with_page_context("hi", {"route": "/hm/monitoring", "cycle": "2026-08", "currency": None})
    assert wrapped == "<page_context>\nroute: /hm/monitoring\ncycle: 2026-08\n</page_context>\n\nhi"


def test_prompt_prefix_is_stable_across_turns():
    runtime, model = _runtime(
        [
            _tool_call("lookup", {"topic": "usd"}, "c1"),
            AIMessage(content="USD value is 42."),
            AIMessage(content="Still 42."),
        ]
    )

    async def scenario() -> None:
        await runtime.seed_context("ctx-1", [_session_message()])
        await runtime.ainvoke(wrap_turn_with_page_context("USD?", {"route": "/hm/monitoring"}), "ctx-1")
        await runtime.ainvoke(wrap_turn_with_page_context("And now?", {"route": "/hm/consolidation"}), "ctx-1")

    asyncio.run(scenario())
    assert len(model.calls) == 3
    # 1. Identical system prompt on every call, skill catalogue at the end.
    systems = {call[0].content for call in model.calls}
    assert len(systems) == 1 and isinstance(model.calls[0][0], SystemMessage)
    catalogue = model.calls[0][0].content.split("Available agent-local skills:")[1]
    assert "workbench-user-guide" in catalogue
    assert "treasury-risk-diagnosis" not in catalogue  # not in this allowlist
    # 2. Pinned session context right after the system prompt.
    assert all(call[1].id == SESSION_CONTEXT_ID for call in model.calls)
    # 3. Page context only in the newest human message.
    last_human = [m for m in model.calls[2] if isinstance(m, HumanMessage)][-1]
    assert "/hm/consolidation" in last_human.content
    older = [m.content for m in model.calls[2][2:-1] if isinstance(m, HumanMessage)]
    assert all("/hm/consolidation" not in text for text in older)
    # 4. Turn 2 starts with everything turn 1 sent (+ turn 1 answer): same prefix.
    turn1_last = model.calls[1]
    turn2_first = model.calls[2]
    assert [m.content for m in turn2_first[: len(turn1_last)]] == [m.content for m in turn1_last]


def test_pinned_context_survives_trimming_and_summarization():
    runtime, model = _runtime([AIMessage(content=f"answer {i}") for i in range(6)], max_messages=4)

    class FakeSummarizer:
        """Mimics SummarizationMiddleware: replaces all messages with a summary + last one."""

        async def abefore_model(self, state, runtime_arg):
            messages = state["messages"]
            if len(messages) < 3:
                return None
            assert all(m.id != SESSION_CONTEXT_ID for m in messages)  # pinned is never summarized
            return {
                "messages": [
                    RemoveMessage(id=REMOVE_ALL_MESSAGES),
                    HumanMessage(content="Summary of the earlier conversation."),
                    messages[-1],
                ]
            }

    async def scenario() -> None:
        await runtime.seed_context("ctx-2", [_session_message()])
        for i in range(3):
            await runtime.ainvoke(f"question {i}", "ctx-2")
        runtime.summarizer = FakeSummarizer()  # type: ignore[assignment]
        await runtime.ainvoke("question 3", "ctx-2")

    asyncio.run(scenario())
    stored = runtime.memory.load("ctx-2")
    assert stored.messages[0].id == SESSION_CONTEXT_ID
    assert len(stored.messages) <= 4
    last_call = model.calls[-1]
    assert last_call[1].id == SESSION_CONTEXT_ID
    assert last_call[2].content == "Summary of the earlier conversation."


def test_write_tool_waits_for_decision_and_reject_never_runs_it():
    WRITES.clear()
    runtime, model = _runtime(
        [
            _tool_call("do_write", {"target": "A"}, "w1"),
            AIMessage(content="Cancelled as requested."),
            _tool_call("do_write", {"target": "B"}, "w2"),
            AIMessage(content="Done: B written."),
        ]
    )

    async def scenario():
        await runtime.seed_context("ctx-3", [_session_message()])
        first = await runtime.ainvoke("write A", "ctx-3")
        rejected = await runtime.ainvoke("No, cancel.", "ctx-3", decision="reject")
        second = await runtime.ainvoke("write B", "ctx-3")
        # Typing "yes" is not needed: the structured decision approves.
        approved = await runtime.ainvoke("Confirmed via card", "ctx-3", decision="approve")
        return first, rejected, second, approved

    first, rejected, second, approved = asyncio.run(scenario())
    assert first.status == "input_required"
    assert first.pending_action["tool_calls"][0]["name"] == "do_write"
    assert rejected.status == "completed"
    assert second.status == "input_required"
    assert approved.output_text == "Done: B written."
    assert WRITES == ["B"]


def test_astream_emits_progress_events():
    WRITES.clear()
    runtime, model = _runtime(
        [
            _tool_call("lookup", {"topic": "eur"}, "c1"),
            AIMessage(content="EUR value is 42."),
            _tool_call("do_write", {"target": "C"}, "w1"),
            AIMessage(content="C written."),
        ]
    )

    async def collect(text: str, decision: str | None = None) -> list:
        return [event async for event in runtime.astream(text, "ctx-4", decision=decision)]

    async def scenario():
        await runtime.seed_context("ctx-4", [_session_message()])
        return await collect("EUR?"), await collect("write C"), await collect("ok", "approve")

    read_events, write_events, approve_events = asyncio.run(scenario())

    types = [e["type"] for e in read_events]
    assert types[0] == "tool_start" and read_events[0]["name"] == "lookup"
    assert "tool_end" in types and "token" in types and types[-1] == "result"
    streamed = "".join(e["text"] for e in read_events if e["type"] == "token")
    assert streamed.strip() == "EUR value is 42."

    # The write proposal does not start the tool; the result carries the pending action.
    assert not any(e["type"] == "tool_start" for e in write_events)
    assert write_events[-1]["result"].pending_action["tool_calls"][0]["args"] == {"target": "C"}

    # Approval runs the held tool first (tool_end), then the model answers.
    assert approve_events[0]["type"] == "tool_end" and approve_events[0]["name"] == "do_write"
    assert approve_events[-1]["result"].output_text.strip() == "C written."
    assert WRITES == ["C"]
