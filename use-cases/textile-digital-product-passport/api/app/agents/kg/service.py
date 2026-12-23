"""Orchestrate validated requests through the knowledge-graph agent runtime."""

from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, AsyncIterator, Literal

from langgraph.errors import GraphRecursionError

from .models import AgentInvocationContext, KGToolContext
from .runtime import AgentRuntime

logger = logging.getLogger(__name__)


def _is_ai_core_auth_error(error: Exception) -> bool:
    """Return whether a failure came from SAP AI Core rejecting credentials.

    Covers the AI Core SDK token request (any subclass of
    ``AIAPIAuthenticatorException``, matched by class name so this module does
    not import the SDK) and provider responses with HTTP 401 or 403.

    Args:
        error: Exception raised while invoking the agent runtime.

    Returns:
        ``True`` when SAP AI Core authentication or authorization failed.
    """

    if getattr(error, "status_code", None) in (401, 403):
        return True
    response = getattr(error, "response", None)
    if getattr(response, "status_code", None) in (401, 403):
        return True
    return any(
        cls.__name__ == "AIAPIAuthenticatorException"
        for cls in type(error).__mro__
    )


class AgentUnavailableError(RuntimeError):
    """Report an unavailable HANA, release, model, or runtime dependency."""


class AgentBudgetExceededError(RuntimeError):
    """Report an invocation that exceeded its time or step budget."""


class AgentBusyError(RuntimeError):
    """Report that every invocation slot of this instance is in use."""


# Default number of invocations one service runs at the same time.
DEFAULT_MAX_CONCURRENT_INVOCATIONS = 4


class ContextConflictError(RuntimeError):
    """Report concurrent use of the same persisted conversation context."""


class NoSafeQueryError(ValueError):
    """Report a run that used every KG tool attempt and failed without evidence."""


# Added to the response when the agent tried KG tools but none of them succeeded.
UNGROUNDED_ANSWER_WARNING = (
    "No knowledge-graph query succeeded; this answer is not backed by graph evidence."
)
# Added when at least one tool succeeded, but another tool ended in failure.
PARTIAL_TOOL_FAILURE_WARNING = (
    "One or more knowledge-graph tool calls failed during this turn; "
    "inspect the step trace before relying on absence claims."
)


class KGAgentService:
    """Pin one active release and aggregate an agent invocation's KG evidence."""

    def __init__(
        self,
        backend: Any,
        runtime: AgentRuntime,
        *,
        retrieval_strategy: Literal["api_first", "sparql_only"] = "api_first",
        max_concurrent_invocations: int = DEFAULT_MAX_CONCURRENT_INVOCATIONS,
    ) -> None:
        """Initialize the service with existing KG and agent runtimes.

        Args:
            backend: Existing knowledge-graph backend and repository owner.
            runtime: Reusable skill-aware LangGraph runtime.
            retrieval_strategy: Server-owned production or benchmark tool mode.
            max_concurrent_invocations: Invocations allowed at the same time;
                a further one raises :class:`AgentBusyError` instead of
                queueing (finding #12: bounded LLM cost and memory).
        """

        self.backend = backend
        self.runtime = runtime
        self.retrieval_strategy = retrieval_strategy
        self._invocation_slots = asyncio.Semaphore(max(1, max_concurrent_invocations))
        self._active_contexts: set[str] = set()
        self._contexts_lock = asyncio.Lock()

    async def invoke(
        self,
        *,
        message: str,
        context_id: uuid.UUID | None,
        subject: dict[str, str] | None,
        evidence_view: str,
        user_id: str | None = None,
        client_host: str | None = None,
        correlation_id: str | None = None,
        owner_id: str | None = None,
    ) -> dict[str, Any]:
        """Run one grounded invocation and return its aggregated evidence.

        Args:
            message: Current user request.
            context_id: Existing UUID or none to generate a new conversation.
            subject: Optional validated focus reference.
            evidence_view: Current, printed-label, or differences traversal mode.
            user_id: Optional identity used only for hashed usage logging.
            client_host: Optional client identity for operational logging.
            correlation_id: Optional request correlation header.
            owner_id: Validated user id of the caller. A new context is bound
                to this user; an existing context of another user is refused.
                ``None`` (internal callers such as benchmarks) skips the check.

        Returns:
            API-ready answer with context, evidence, and ordered steps. Evidence
            is empty when the agent answered without calling a KG tool, and a
            warning is added when KG tools were called but none succeeded.

        Raises:
            NoSafeQueryError: The run failed after using every KG tool attempt
                without one successful query.
            ContextOwnershipError: ``context_id`` belongs to another user.
            AgentBusyError: Every invocation slot of this instance is in use.
            AgentBudgetExceededError: The run exceeded its step or time budget.
        """

        # No await between the check and the acquire, so this cannot race.
        if self._invocation_slots.locked():
            raise AgentBusyError("The assistant is busy; try again in a moment.")
        async with self._invocation_slots:
            return await self._invoke(
                message=message,
                context_id=context_id,
                subject=subject,
                evidence_view=evidence_view,
                user_id=user_id,
                client_host=client_host,
                correlation_id=correlation_id,
                owner_id=owner_id,
            )

    async def _invoke(
        self,
        *,
        message: str,
        context_id: uuid.UUID | None,
        subject: dict[str, str] | None,
        evidence_view: str,
        user_id: str | None,
        client_host: str | None,
        correlation_id: str | None,
        owner_id: str | None,
    ) -> dict[str, Any]:
        """Run one invocation inside an acquired slot (see :meth:`invoke`)."""

        resolved_context = str(context_id or uuid.uuid4())
        async with self._claim_context(resolved_context):
            store = self._conversation_store()
            if owner_id is not None and store is not None:
                await asyncio.to_thread(store.bind_owner, resolved_context, owner_id)
            active = await asyncio.to_thread(self.backend.repository.get_active_release)
            if active is None:
                raise AgentUnavailableError("No active knowledge-graph release")
            if subject:
                exists = await asyncio.to_thread(
                    self.backend.repository.subject_exists,
                    subject["type"],
                    subject["id"],
                )
                if not exists:
                    raise KeyError(subject["id"])
            planner_schema: str | None = None
            schema_loader = None
            if self.retrieval_strategy == "sparql_only":
                active_graphs, planner_schema = await asyncio.to_thread(
                    self.backend.active_query_context,
                    active,
                )
            else:
                active_graphs = await asyncio.to_thread(
                    self.backend.active_graph_scope,
                    active,
                )
                if hasattr(self.backend, "active_query_context"):
                    schema_loader = (
                        lambda release=active: self.backend.active_query_context(
                            release
                        )[1]
                    )
            tool_context = KGToolContext(
                repository=self.backend.repository,
                active_graphs=active_graphs,
                subject=subject,
                evidence_view=evidence_view,
                backend=self.backend,
                schema_loader=schema_loader,
            )
            invocation_context = AgentInvocationContext(
                system_context=_system_context(
                    subject,
                    evidence_view,
                    retrieval_strategy=self.retrieval_strategy,
                    planner_schema=planner_schema,
                ),
                user_id=user_id,
                client_host=client_host,
                correlation_id=correlation_id or str(uuid.uuid4()),
                subject_type=subject["type"] if subject else None,
                subject_id=subject["id"] if subject else None,
                data=tool_context,
            )
            try:
                result = await self.runtime.ainvoke(
                    message,
                    resolved_context,
                    invocation_context,
                    persist=False,
                )
            except (asyncio.TimeoutError, GraphRecursionError) as error:
                logger.warning(
                    "Knowledge-graph agent invocation exceeded its budget: %s",
                    type(error).__name__,
                )
                raise AgentBudgetExceededError(
                    "The question needed too many steps or too much time; "
                    "ask a narrower question."
                ) from error
            except Exception as error:
                logger.exception("Knowledge-graph agent invocation failed")
                if _is_ai_core_auth_error(error):
                    raise AgentUnavailableError(
                        "The application could not authenticate with SAP AI Core; "
                        "contact the application administrator."
                    ) from error
                if tool_context.calls >= tool_context.max_calls and not _successful(
                    tool_context.steps
                ):
                    raise NoSafeQueryError(
                        "No safe knowledge-graph query succeeded within five attempts"
                    ) from error
                raise AgentUnavailableError(
                    "Knowledge-graph agent dependencies are unavailable"
                ) from error
            # An answer without tool evidence is still a valid reply. A greeting
            # or a clarifying question needs no graph data, so it is returned
            # with empty evidence. Only when tools were tried and none succeeded
            # does the reply carry a warning, so the user can see the answer is
            # not backed by graph evidence.
            successful = _successful(tool_context.steps)
            evidence = _dedupe_rows(
                row for step in successful for row in step["evidence"]
            )
            sources = _dedupe_rows(
                row for step in successful for row in step["sources"]
            )
            warnings = list(
                dict.fromkeys(
                    warning
                    for step in tool_context.steps
                    for warning in step["warnings"]
                )
            )
            if tool_context.steps and not successful:
                warnings.append(UNGROUNDED_ANSWER_WARNING)
            elif successful:
                last_status_by_tool: dict[str, str] = {}
                for step in tool_context.steps:
                    tool_name = str(step.get("tool") or "")
                    if tool_name:
                        last_status_by_tool[tool_name] = str(step.get("status") or "")
                if any(
                    status != "success" for status in last_status_by_tool.values()
                ):
                    warnings.append(PARTIAL_TOOL_FAILURE_WARNING)
            await self.runtime.save_turn(
                resolved_context,
                message,
                result.output_text,
            )
            usage = dict(result.usage)
            usage["backend_tool_calls"] = tool_context.calls
            return {
                "answer": result.output_text,
                "sparql": next(
                    (
                        step.get("query")
                        for step in reversed(successful)
                        if step.get("tool") == "query_knowledge_graph"
                    ),
                    None,
                ),
                "evidence": evidence,
                "graph_scope": list(active_graphs),
                "sources": sources,
                "warnings": warnings,
                "context_id": resolved_context,
                "steps": tool_context.steps,
                "usage": usage,
            }

    async def clear_context(
        self, context_id: uuid.UUID, owner_id: str | None = None
    ) -> None:
        """Delete one conversation idempotently while rejecting concurrent use.

        Args:
            context_id: Conversation UUID.
            owner_id: Validated user id of the caller. A context of another
                user is left untouched (the call still succeeds, so it reveals
                nothing). ``None`` skips the check for internal callers.
        """

        value = str(context_id)
        async with self._claim_context(value):
            store = self._conversation_store()
            if owner_id is not None and store is not None:
                owned = await asyncio.to_thread(store.owned_by, value, owner_id)
                if not owned:
                    return
            await self.runtime.clear_context(value)

    def _conversation_store(self) -> Any:
        """Return the runtime's conversation store, or None when it has none.

        Returns:
            The store exposing ``bind_owner`` / ``owned_by``, or None for
            runtimes without persistent memory.
        """

        store = getattr(self.runtime, "memory", None)
        if store is None or not hasattr(store, "bind_owner"):
            return None
        return store

    async def aclose(self) -> None:
        """Close runtime-owned integration resources at application shutdown."""

        await self.runtime.aclose()

    @asynccontextmanager
    async def _claim_context(self, context_id: str) -> AsyncIterator[None]:
        """Own one context for an invocation or raise a process-local conflict."""

        # ponytail: process-local ownership fits the single-instance POC; use a
        # HANA lease if the API is horizontally scaled.
        async with self._contexts_lock:
            if context_id in self._active_contexts:
                raise ContextConflictError(
                    f"Context '{context_id}' already has an active request"
                )
            self._active_contexts.add(context_id)
        try:
            yield
        finally:
            async with self._contexts_lock:
                self._active_contexts.discard(context_id)


def _system_context(
    subject: dict[str, str] | None,
    evidence_view: str,
    *,
    retrieval_strategy: Literal["api_first", "sparql_only"] = "api_first",
    planner_schema: str | None = None,
) -> str:
    """Build compact server-owned tool, safety, evidence, and focus guidance."""

    focus = (
        f"Validated focus hint: {subject['type']} {subject['id']}. Resolve phrases "
        "such as 'this item' against it, but do not use it as a hard graph filter."
        if subject
        else "No subject was supplied. Begin broadly when discovery is required."
    )
    if retrieval_strategy == "sparql_only":
        return (
            "This is a controlled SPARQL-only benchmark invocation. Load "
            "answer-kg-questions before the first graph query, then use only "
            "query_knowledge_graph for factual retrieval. The server still "
            "enforces SELECT-only safety, active graph scope, and row limits. "
            "Never expose raw graph IRIs or implementation details.\n"
            f"Evidence view: {evidence_view}.\n{focus}\n\n"
            f"Lean ontology and field catalogue:\n{planner_schema or ''}"
        )
    return (
        "Ground every factual claim in successful tool evidence. At most five KG "
        "tool calls are allowed. For a covered request, use the minimum "
        "deterministic retrieval calls and then synthesize the answer; most "
        "covered requests need exactly one. A natural-language field-history "
        "request may resolve the field with get_dpp_fields and then call "
        "get_field_history. When the "
        "user explicitly labels a value as a product model or report number, "
        "pass that value directly to the matching retrieval tool; do not call "
        "resolve_product_identifier first. Resolve only genuinely ambiguous "
        "identifiers (or when variant size/EAN metadata is needed); for a "
        "16-digit variant focus, the first 13 digits are its model_id for "
        "model-level attributes such as Tier-1 supplier name, origin, brand, "
        "category, or composition. Prefer deterministic tools for identifier "
        "resolution, selected DPP fields, field history, related products, carbon-footprint "
        "coverage, report "
        "overviews, and quality observations. Use get_related_products for general similarity "
        "or single-dimension shared-key discovery relative to the focus model by "
        "passing dimensions (for example dimensions=[\"supplier\"] for other "
        "products from the same Tier-1 supplier; supported keys: fibre, supplier, "
        "facility, origin, brand, category, certification). "
        "For a specific value/material, another field, or combined criteria across DPPs, "
        "load answer-kg-questions (which provides the active ontology and field "
        "catalogue) and the relevant workflow skills, then use "
        "query_knowledge_graph. Cross-DPP discovery defaults to current, even on "
        "a differences screen; an explicit user source/view request (including "
        "printed_label or comparison) takes precedence. Product-specific "
        "questions retain the supplied evidence view. Match business keys, "
        "anchor to product identifiers, count distinct matching products, "
        "and report missing-data coverage separately, including zero-match "
        "answers. Always retrieve the relevant key coverage and population "
        "before answering cross-DPP discovery. Skip a detail page when the "
        "independent match count is zero and name/key resolution is verified. "
        "For named fibres, independently retrieve resolvedCodes; zero resolved "
        "codes means unknown matching, never absence. The "
        "server validates all identifiers, graph scope, SELECT-only safety, row "
        "limits, and evidence. Never expose raw graph IRIs or implementation "
        "details. Empty successful evidence means no matching evidence in the "
        "selected view, not that the field or question is unsupported. Full raw "
        "observation exports belong in the paginated API, not in the model answer.\n"
        f"Evidence view: {evidence_view}.\n{focus}\n"
    )


def _successful(steps: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Return successful tool steps without treating empty evidence as failure."""

    return [step for step in steps if step.get("status") == "success"]


def _dedupe_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return stable unique mappings while preserving exact evidence values."""

    result: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for row in rows:
        fingerprint = tuple(sorted((key, repr(value)) for key, value in row.items()))
        if fingerprint not in seen:
            seen.add(fingerprint)
            result.append(dict(row))
    return result
