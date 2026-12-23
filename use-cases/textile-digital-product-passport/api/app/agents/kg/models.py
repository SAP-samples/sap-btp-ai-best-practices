"""Runtime data models shared by the knowledge-graph agent modules."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing_extensions import Annotated

from app.models.kg import EvidenceView, SubjectReference


@dataclass(slots=True)
class AgentInvocationContext:
    """Carry server-owned request data through LangGraph ``Runtime``.

    Attributes:
        system_context: Invocation-specific instructions and graph schema.
        route: API route recorded in model-usage events.
        method: HTTP method recorded in model-usage events.
        user_id: Optional authenticated user identity for hashed logging.
        client_host: Optional client identity for operational logging.
        correlation_id: Stable correlation value shared by all model turns.
        subject_type: Optional DPP subject grain ("model"/"variant") the
            invocation is about, for per-product usage attribution.
        subject_id: Optional DPP subject identifier the invocation is about.
        data: Use-case-owned tool context, never supplied by the client.
        usage_records: Per-turn normalized usage accumulated by the runtime.
    """

    system_context: str
    route: str = "/api/v1/kg-agent/invocations"
    method: str = "POST"
    user_id: str | None = None
    client_host: str | None = None
    correlation_id: str | None = None
    subject_type: str | None = None
    subject_id: str | None = None
    data: Any = None
    usage_records: list[dict[str, Any]] = field(default_factory=list)


class AgentResult(BaseModel):
    """Contain the final answer and complete LangGraph invocation trace."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    output_text: str
    messages: list[BaseMessage]
    usage: dict[str, Any] = Field(default_factory=dict)


class KGModelTurnUsage(BaseModel):
    """Normalized usage for one provider call within an agent invocation."""

    turn_index: int
    operation: str
    model: str
    outcome: Literal["success", "error"]
    input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    input_total_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0


class KGInvocationUsage(BaseModel):
    """Per-turn and aggregate usage for one public agent invocation."""

    model_calls: int = 0
    backend_tool_calls: int = 0
    input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    input_total_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0
    turns: list[KGModelTurnUsage] = Field(default_factory=list)


class KGAgentInvocationRequest(BaseModel):
    """Validate one public knowledge-graph agent invocation."""

    message: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
    ]
    context_id: UUID | None = None
    subject: SubjectReference | None = None
    evidence_view: EvidenceView = "current"


class KGAgentStep(BaseModel):
    """Describe one ordered knowledge-graph tool attempt, as returned to callers.

    The raw tool ``request`` and ``result`` payloads stay inside the service
    (benchmarks and logs use them); the API returns only the tool, purpose,
    status, the generated query, evidence, sources, warnings and errors.
    """

    tool: Literal[
        "resolve_product_identifier",
        "get_dpp_fields",
        "get_field_history",
        "get_related_products",
        "get_carbon_footprint_coverage",
        "get_product_quality_reports",
        "get_quality_report_overview",
        "get_quality_observations",
        "query_knowledge_graph",
    ]
    purpose: str
    status: Literal["success", "error"]
    query: str | None = None
    pagination: dict[str, Any] | None = None
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    payload_bytes: int = 0


class KGAgentInvocationResponse(BaseModel):
    """Return a grounded agent answer and its ordered evidence trace.

    The named-graph scope of the active release is internal and not returned.
    """

    answer: str
    sparql: str | None = None
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    context_id: UUID
    steps: list[KGAgentStep] = Field(default_factory=list)
    usage: KGInvocationUsage = Field(default_factory=KGInvocationUsage)


@dataclass(slots=True)
class KGToolContext:
    """Hold the immutable release scope and mutable per-invocation trace.

    Attributes:
        repository: Existing HANA repository used for guarded SPARQL execution.
        active_graphs: Core release and active quality graph IRIs pinned for the
            invocation.
        subject: Optional validated focus hint.
        evidence_view: Selected evidence traversal semantics.
        backend: Shared application backend used by deterministic read tools.
        schema_loader: Optional lazy loader returning the active ontology and
            field catalogue for SPARQL-fallback skill loads.
        max_calls: Server-owned knowledge-graph call budget.
        steps: Ordered tool attempts accumulated for the response.
    """

    repository: Any
    active_graphs: tuple[str, ...]
    subject: dict[str, str] | None
    evidence_view: EvidenceView
    backend: Any | None = None
    schema_loader: Callable[[], str] | None = None
    max_calls: int = 5
    steps: list[dict[str, Any]] = field(default_factory=list)
    _calls: int = 0
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def allowed_graphs(self) -> set[str]:
        """Return the exact allowlist for the pinned active release."""

        return set(self.active_graphs)

    @property
    def calls(self) -> int:
        """Return the number of reserved KG tool calls."""

        return self._calls

    async def reserve_call(self) -> bool:
        """Reserve one ordered call slot, returning false after the fifth."""

        async with self._lock:
            if self._calls >= self.max_calls:
                return False
            self._calls += 1
            return True

    async def append_step(self, step: dict[str, Any]) -> None:
        """Append one completed tool attempt in execution order."""

        async with self._lock:
            self.steps.append(step)
