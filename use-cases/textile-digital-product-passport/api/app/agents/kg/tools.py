"""Deterministic KG tools plus the guarded model-generated SPARQL fallback."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Sequence
from typing import Any

from langchain.tools import ToolRuntime
from langchain_core.tools import ToolException, tool

from app.kg.rdf import guard_select_query
from app.kg.read_service import ReadResult
from app.kg.service import _business_evidence, _source_descriptors

from .models import AgentInvocationContext, KGToolContext

logger = logging.getLogger(__name__)
_MODEL_ROW_LIMIT = 20
_QUALITY_FAMILY_ALIASES = {
    "apeo": "apeo",
    "azo arylamines": "azo_arylamines",
    "azo_arylamines": "azo_arylamines",
    "heavy metals": "heavy_metals",
    "heavy_metals": "heavy_metals",
    "pah": "pah",
    "phthalates": "phthalates",
}


@tool("resolve_product_identifier", response_format="content_and_artifact")
async def resolve_product_identifier(
    purpose: str,
    identifier: str,
    runtime: ToolRuntime[AgentInvocationContext, dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Resolve an 8-, 13-, or 16-digit product identifier.

    Args:
        purpose: Short explanation of why resolution is needed.
        identifier: Article, model, or variant identifier.
        runtime: Server-injected backend and trace context.

    Returns:
        Compact model content plus the complete structured step artifact.
    """

    return await _run_read_tool(
        "resolve_product_identifier",
        purpose,
        {"identifier": identifier},
        runtime,
        lambda context: context.backend.reads.resolve_product(identifier),
    )


@tool("get_dpp_fields", response_format="content_and_artifact")
async def get_dpp_fields(
    purpose: str,
    model_id: str,
    fields: list[str],
    runtime: ToolRuntime[AgentInvocationContext, dict[str, Any]],
    variant_id: str | None = None,
    view: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return selected DPP fields by F identifier or natural business name.

    Args:
        purpose: Short explanation of the requested product profile evidence.
        model_id: Exact 13-digit model identifier.
        fields: One to twenty F identifiers or field-name phrases.
        runtime: Server-injected backend and evidence-view context.
        variant_id: Optional exact 16-digit product variant.
        view: Optional view override; defaults to the request evidence view.

    Returns:
        Compact selected-field evidence plus the full projection artifact.
    """

    context = _tool_context(runtime)
    selected_view = view or context.evidence_view
    request = {
        "model_id": model_id,
        "fields": fields,
        "variant_id": variant_id,
        "view": selected_view,
    }
    return await _run_read_tool(
        "get_dpp_fields",
        purpose,
        request,
        runtime,
        lambda current: current.backend.reads.selected_dpp_fields(
            model_id=model_id,
            fields=fields,
            view=selected_view,
            variant_id=variant_id,
        ),
    )


@tool("get_field_history", response_format="content_and_artifact")
async def get_field_history(
    purpose: str,
    model_id: str,
    field_id: str,
    runtime: ToolRuntime[AgentInvocationContext, dict[str, Any]],
    view: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return governed revision history for one product-model field.

    Args:
        purpose: Short explanation of the requested history.
        model_id: Exact 13-digit model identifier.
        field_id: Exact FXXX field identifier.
        runtime: Server-injected backend and evidence-view context.
        view: Optional view override; defaults to the request evidence view.

    Returns:
        Compact revision evidence plus the full history artifact.
    """

    context = _tool_context(runtime)
    selected_view = view or context.evidence_view
    request = {"model_id": model_id, "field_id": field_id, "view": selected_view}
    return await _run_read_tool(
        "get_field_history",
        purpose,
        request,
        runtime,
        lambda current: current.backend.reads.field_history(
            model_id=model_id,
            field_id=field_id,
            view=selected_view,
        ),
    )


@tool("get_related_products", response_format="content_and_artifact")
async def get_related_products(
    purpose: str,
    model_id: str,
    runtime: ToolRuntime[AgentInvocationContext, dict[str, Any]],
    dimensions: list[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return current-portfolio general similarity or filtered key matches.

    Supports any subset of ``dimensions`` from ``fibre``, ``supplier``,
    ``facility``, ``origin``, ``brand``, ``category``, and ``certification``
    (for example ``dimensions=["supplier"]`` to find other products from the
    same Tier-1 supplier). For a specific literal value, another field, combined
    AND criteria, or an explicit non-current evidence view, load relevant skills
    and use query_knowledge_graph instead. Includes key coverage and
    completeness. Supplier names and certification schemes do not establish
    shared entity identity or certification approval.

    Args:
        purpose: Short explanation of why related products are needed.
        model_id: Exact 13-digit model identifier.
        runtime: Server-injected backend and trace context.
        dimensions: Optional subset of matching dimensions to evaluate.

    Returns:
        Compact related-product evidence plus the complete service artifact.
    """

    request: dict[str, Any] = {"model_id": model_id}
    if dimensions is not None:
        request["dimensions"] = dimensions
    return await _run_read_tool(
        "get_related_products",
        purpose,
        request,
        runtime,
        lambda context: context.backend.reads.related_products(
            model_id=model_id,
            dimensions=dimensions,
        ),
    )


@tool("get_carbon_footprint_coverage", response_format="content_and_artifact")
async def get_carbon_footprint_coverage(
    purpose: str,
    runtime: ToolRuntime[AgentInvocationContext, dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """List active DPP models with stored product-carbon-footprint evidence.

    Args:
        purpose: Short explanation of the portfolio-level discovery request.
        runtime: Server-injected backend and trace context.

    Returns:
        One complete, model-level coverage row per stored carbon-evidence set.
    """

    return await _run_read_tool(
        "get_carbon_footprint_coverage",
        purpose,
        {},
        runtime,
        lambda context: context.backend.reads.carbon_footprint_coverage(),
    )


@tool("get_product_quality_reports", response_format="content_and_artifact")
async def get_product_quality_reports(
    purpose: str,
    model_id: str,
    runtime: ToolRuntime[AgentInvocationContext, dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Return active quality-report overviews linked to a product model.

    Args:
        purpose: Short explanation of the report discovery need.
        model_id: Exact 13-digit model identifier.
        runtime: Server-injected backend and trace context.

    Returns:
        Compact report evidence plus complete report/query artifacts.
    """

    return await _run_read_tool(
        "get_product_quality_reports",
        purpose,
        {"model_id": model_id},
        runtime,
        lambda context: context.backend.reads.quality_reports_for_model(
            model_id=model_id
        ),
    )


@tool("get_quality_report_overview", response_format="content_and_artifact")
async def get_quality_report_overview(
    purpose: str,
    report_number: str,
    runtime: ToolRuntime[AgentInvocationContext, dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Return report metadata, verdicts, and distinct coverage counts.

    Args:
        purpose: Short explanation of the overview evidence required.
        report_number: Printed laboratory report number.
        runtime: Server-injected backend and trace context.

    Returns:
        Compact overview content plus complete metadata/count artifacts.
    """

    return await _run_read_tool(
        "get_quality_report_overview",
        purpose,
        {"report_number": report_number},
        runtime,
        lambda context: context.backend.reads.quality_report(
            report_number=report_number
        ),
    )


@tool("get_quality_observations", response_format="content_and_artifact")
async def get_quality_observations(
    purpose: str,
    report_number: str,
    runtime: ToolRuntime[AgentInvocationContext, dict[str, Any]],
    kind: str | None = None,
    family: str | None = None,
    test_type: str | None = None,
    offset: int = 0,
    limit: int = 50,
) -> tuple[str, dict[str, Any]]:
    """Return a filtered, counted, and stably ordered observation page.

    Args:
        purpose: Short explanation of the requested quality detail.
        report_number: Printed laboratory report number.
        runtime: Server-injected backend and trace context.
        kind: Optional observation kind: chemical, colour_fastness, or physical.
        family: Optional chemical family such as APEO, PAH, or phthalates.
        test_type: Optional test type such as laundering; never a family acronym.
        offset: Zero-based page offset.
        limit: Page size from 1 through 100.

    Returns:
        A compact bounded page for the model and the complete page artifact.
    """

    kind, family, test_type = _normalize_quality_filters(kind, family, test_type)
    request = {
        "report_number": report_number,
        "kind": kind,
        "family": family,
        "test_type": test_type,
        "offset": offset,
        "limit": limit,
    }
    return await _run_read_tool(
        "get_quality_observations",
        purpose,
        request,
        runtime,
        lambda context: context.backend.reads.quality_observations(
            report_number=report_number,
            kind=kind,
            family=family,
            test_type=test_type,
            offset=offset,
            limit=limit,
        ),
    )


def _normalize_quality_filters(
    kind: str | None,
    family: str | None,
    test_type: str | None,
) -> tuple[str | None, str | None, str | None]:
    """Move known family names out of commonly confused filter positions.

    Args:
        kind: Model-supplied observation-kind filter.
        family: Model-supplied chemical-family filter.
        test_type: Model-supplied test-type filter.

    Returns:
        Canonical kind, family, and test-type filters.
    """

    normalized_kind = kind.strip() if kind and kind.strip() else None
    normalized_family = family.strip() if family and family.strip() else None
    normalized_test_type = (
        test_type.strip() if test_type and test_type.strip() else None
    )
    if normalized_family is None:
        for position, candidate in (
            ("kind", normalized_kind),
            ("test_type", normalized_test_type),
        ):
            alias = _QUALITY_FAMILY_ALIASES.get((candidate or "").casefold())
            if alias:
                normalized_family = alias
                if position == "kind":
                    normalized_kind = None
                else:
                    normalized_test_type = None
                break
    return normalized_kind, normalized_family, normalized_test_type


@tool("query_knowledge_graph", response_format="content_and_artifact")
async def query_knowledge_graph(
    purpose: str,
    sparql: str,
    runtime: ToolRuntime[AgentInvocationContext, dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Query specific values, additional fields, or combined criteria across DPPs.

    Load answer-kg-questions and relevant workflow skills first. Portfolio
    discovery defaults to current unless the user explicitly requests a view.
    Anchor matches to product identifiers and business paths or scalar assertion
    joins; count distinct products and report coverage and list completeness.
    Also handles other graph questions beyond the deterministic tools.

    Args:
        purpose: Short explanation of what the query must establish.
        sparql: One read-only SPARQL SELECT without GRAPH or FROM clauses.
        runtime: Server-injected graph scope, repository, focus, and call counter.

    Returns:
        Compact evidence content plus the complete query step artifact.

    Raises:
        ToolException: For recoverable budget, guard, or backend errors.
    """

    context = _tool_context(runtime)
    normalized_purpose = purpose.strip() or "Answer the current question"
    if not await context.reserve_call():
        raise ToolException(
            "Knowledge-graph tool budget exhausted; answer only from prior "
            "successful evidence."
        )
    try:
        guarded = guard_select_query(
            sparql,
            active_graphs=context.active_graphs,
            allowed_graphs=context.allowed_graphs,
            max_limit=context.repository.settings.sparql_row_limit,
        )
    except (TypeError, ValueError) as error:
        message = f"Query rejected by the safety guard: {error}"
        if (
            "Unknown DPP ontology terms" in str(error)
            or "Unknown SPARQL ontology namespaces" in str(error)
        ):
            message += (
                " Load answer-kg-questions with load_skill to inspect the "
                "active DPP ontology and field catalogue."
            )
        step = _error_step(
            "query_knowledge_graph",
            normalized_purpose,
            {"sparql": sparql},
            message,
            query=sparql,
        )
        await context.append_step(step)
        raise ToolException(step["error"]) from error
    try:
        rows = await asyncio.to_thread(context.repository.sparql_select, guarded)
    except Exception as error:
        logger.exception("Knowledge-graph agent SPARQL execution failed")
        step = _error_step(
            "query_knowledge_graph",
            normalized_purpose,
            {"sparql": sparql},
            _sanitize_sparql_execution_error(error),
            query=guarded,
        )
        await context.append_step(step)
        raise ToolException(step["error"]) from error
    evidence = _business_evidence(rows) if isinstance(rows, list) else []
    warnings: list[str] = []
    if not evidence:
        warnings.append("The executed SPARQL query returned no matching rows.")
    elif len(rows) >= min(context.repository.settings.sparql_row_limit, 100):
        warnings.append(
            "The executed SPARQL query reached the server row cap; narrow or "
            "page the query before treating the result as complete."
        )
    full_result = {"rows": evidence, "row_count": len(evidence)}
    step = {
        "tool": "query_knowledge_graph",
        "purpose": normalized_purpose,
        "status": "success",
        "query": guarded,
        "request": {"sparql": sparql},
        "pagination": None,
        "result": full_result,
        "evidence": evidence,
        "sources": _source_descriptors(evidence),
        "warnings": warnings,
        "error": None,
        "payload_bytes": _json_size(full_result),
    }
    await context.append_step(step)
    content = _model_content(
        "query_knowledge_graph",
        evidence,
        {"row_count": len(evidence)},
        warnings,
    )
    return json.dumps(content, ensure_ascii=False, default=str), step


async def _run_read_tool(
    tool_name: str,
    purpose: str,
    request: dict[str, Any],
    runtime: ToolRuntime[AgentInvocationContext, dict[str, Any]],
    operation: Callable[[KGToolContext], ReadResult],
) -> tuple[str, dict[str, Any]]:
    """Run one shared deterministic read and build compact/full representations."""

    context = _tool_context(runtime)
    normalized_purpose = purpose.strip() or "Retrieve grounded evidence"
    if not await context.reserve_call():
        raise ToolException(
            "Knowledge-graph tool budget exhausted; answer only from prior "
            "successful evidence."
        )
    if context.backend is None:
        raise ToolException("Deterministic knowledge-graph services are unavailable.")
    try:
        result = await asyncio.to_thread(operation, context)
    except (KeyError, LookupError, ValueError) as error:
        step = _error_step(tool_name, normalized_purpose, request, str(error))
        await context.append_step(step)
        raise ToolException(step["error"]) from error
    except Exception as error:
        logger.exception("Deterministic knowledge-graph tool failed: %s", tool_name)
        step = _error_step(
            tool_name,
            normalized_purpose,
            request,
            "The deterministic knowledge-graph read could not be completed.",
        )
        await context.append_step(step)
        raise ToolException(step["error"]) from error

    warnings = _read_warnings(result)
    step = {
        "tool": tool_name,
        "purpose": normalized_purpose,
        "status": "success",
        "query": "\n\n".join(result.queries) if result.queries else None,
        "request": request,
        "pagination": _pagination(result.metadata),
        "result": result.data,
        "evidence": result.evidence,
        "sources": result.sources,
        "warnings": warnings,
        "error": None,
        "payload_bytes": _json_size(result.data),
    }
    await context.append_step(step)
    content = _model_content(tool_name, result.evidence, result.metadata, warnings)
    return json.dumps(content, ensure_ascii=False, default=str), step


def _model_content(
    tool_name: str,
    evidence: Sequence[dict[str, Any]],
    metadata: dict[str, Any],
    warnings: Sequence[str],
) -> dict[str, Any]:
    """Build compact evidence only; keep raw pages and queries in artifacts."""

    rows = list(evidence[:_MODEL_ROW_LIMIT])
    omitted = max(len(evidence) - len(rows), 0)
    content: dict[str, Any] = {
        "status": "success",
        "tool": tool_name,
        "metadata": metadata,
        "evidence": rows,
    }
    model_warnings = list(warnings)
    if omitted:
        content["omitted_evidence_rows"] = omitted
        model_warnings.append(
            f"The model received only {len(rows)} of {len(evidence)} evidence rows; "
            "do not treat this subset as a complete list or proof of absence."
        )
        content["export_guidance"] = (
            "Use the paginated quality-observation API for complete raw exports; "
            "do not copy every row through the model."
            if tool_name == "get_quality_observations"
            else "Narrow the product search or use a counted, stably ordered "
            "SPARQL page through query_knowledge_graph. Full evidence stays in "
            "the response artifact."
        )
    if model_warnings:
        content["warnings"] = model_warnings
    return content


def _read_warnings(result: ReadResult) -> list[str]:
    """Return completeness and unresolved-field warnings for one read result."""

    warnings: list[str] = list(result.metadata.get("warnings") or [])
    unresolved = result.metadata.get("unresolved_fields") or []
    if unresolved:
        warnings.append(
            "Some requested DPP fields were not resolved: " + ", ".join(unresolved)
        )
    if result.metadata.get("has_more"):
        warnings.append(
            "More quality observations are available through the next API page."
        )
    return warnings


def _pagination(metadata: dict[str, Any]) -> dict[str, Any] | None:
    """Extract stable page metadata when a deterministic read is paginated."""

    keys = ("total", "offset", "limit", "returned", "has_more")
    page = {key: metadata[key] for key in keys if key in metadata}
    return page or None


def _tool_context(
    runtime: ToolRuntime[AgentInvocationContext, dict[str, Any]],
) -> KGToolContext:
    """Return the server-owned KG context or fail without exposing internals."""

    context = runtime.context.data
    if not isinstance(context, KGToolContext):
        raise ToolException("Knowledge-graph tool context is unavailable.")
    return context


def _sanitize_sparql_execution_error(error: Exception) -> str:
    """Return a safe, actionable SPARQL failure hint without internal details."""

    text = str(error).lower()
    if any(
        token in text
        for token in ("syntax", "parse", "unexpected token", "lexical")
    ):
        return (
            "The knowledge graph rejected this SPARQL syntax. Check prefixes, "
            "punctuation, and HANA SPARQL syntax, or load answer-kg-questions "
            "to inspect the active ontology and examples."
        )
    if any(
        token in text
        for token in (
            "group by",
            "aggregate",
            "unbound",
            "bind",
            "optional",
            "not in group",
        )
    ):
        return (
            "The knowledge graph could not execute this SPARQL aggregation or "
            "OPTIONAL/BIND pattern. Ensure every non-aggregated SELECT variable "
            "is in GROUP BY and bind identifiers with triples inside OPTIONAL "
            "rather than outer BIND aliases."
        )
    if any(
        token in text
        for token in ("timeout", "timed out", "memory", "canceled", "cancelled")
    ):
        return (
            "The knowledge graph query exceeded execution limits. Narrow the "
            "graph pattern or add stricter filters and LIMIT."
        )
    return "The knowledge graph could not execute this query."


def _error_step(
    tool_name: str,
    purpose: str,
    request: dict[str, Any],
    error: str,
    *,
    query: str | None = None,
) -> dict[str, Any]:
    """Build one sanitized failed-tool step for tracing and repair."""

    return {
        "tool": tool_name,
        "purpose": purpose,
        "status": "error",
        "query": query,
        "request": request,
        "pagination": None,
        "result": None,
        "evidence": [],
        "sources": [],
        "warnings": [],
        "error": error,
        "payload_bytes": 0,
    }


def _json_size(value: Any) -> int:
    """Return the UTF-8 byte size of one JSON-serializable tool artifact."""

    return len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"))


API_FIRST_KG_TOOLS = (
    resolve_product_identifier,
    get_dpp_fields,
    get_field_history,
    get_related_products,
    get_carbon_footprint_coverage,
    get_product_quality_reports,
    get_quality_report_overview,
    get_quality_observations,
    query_knowledge_graph,
)
