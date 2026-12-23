"""Structured stdout logging for LLM token usage.

Cloud Foundry log drains can collect these JSON lines into SAP Cloud Logging.
The emitted schema is intentionally stable because dashboards and alerts may
depend on these field names.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from app.integrations.service_bindings import (
    BindingConfigurationError,
    get_service_credentials,
)
from app.observability.usage_sink import dispatch_usage_event

# Tag of the user-provided service holding {"salt": "<random hex>"}.
USAGE_SALT_KIND = "usage-salt"

@dataclass(frozen=True)
class TokenUsage:
    """Normalized LLM token usage values.

    Attributes:
        input_tokens: Uncached prompt/input tokens consumed by the model call.
        cached_input_tokens: Legacy alias for cache-read input tokens.
        cache_read_input_tokens: Input tokens served from a provider cache.
        cache_write_input_tokens: Input tokens written into a provider cache.
        input_total_tokens: All uncached, cache-read, and cache-write input.
        output_tokens: Completion/output tokens produced by the model call.
        reasoning_output_tokens: Reasoning tokens already included in output.
        total_tokens: Provider total, or input total plus output when absent.
    """

    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    input_total_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    total_tokens: int = 0


def _now_utc() -> str:
    """Return the current UTC timestamp in Cloud Logging-friendly ISO format."""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _vcap_application() -> dict[str, Any]:
    """Parse the Cloud Foundry VCAP_APPLICATION object from the environment."""
    try:
        value = os.getenv("VCAP_APPLICATION", "{}")
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _usage_hash_salt() -> str:
    """Return the salt for hashing user ids from the ``usage-salt`` binding.

    The salt is a random value held by a user-provided service tagged
    ``usage-salt`` (key ``salt``), created by
    ``scripts/setup_local_bindings.py usage-salt`` and bound to both API
    deployments, so hashes stay stable across restarts and deployments. It is
    never set as an environment variable. Without a binding (local runs and
    tests) the salt is empty.

    Returns:
        The salt string, or ``""`` when the binding is absent or invalid.
    """
    try:
        credentials = get_service_credentials(USAGE_SALT_KIND)
    except BindingConfigurationError:
        return ""
    salt = (credentials or {}).get("salt")
    return salt if isinstance(salt, str) else ""


def _hash_user(user_id: Optional[str]) -> Optional[str]:
    """Return a salted, non-reversible user hash for logging.

    Args:
        user_id: Validated user id, or None.

    Returns:
        The first 24 hex characters of ``sha256(salt:user_id)``, or None.
    """
    if not user_id:
        return None

    value = f"{_usage_hash_salt()}:{user_id}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()[:24]


def _read_value(source: Any, key: str) -> Any:
    """Read a value from a mapping or object attribute."""
    if isinstance(source, Mapping):
        return source.get(key)
    return getattr(source, key, None)


def _coerce_int(value: Any) -> int:
    """Convert a token count-like value into an integer with a zero fallback."""
    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _first_numeric_value(source: Any, keys: tuple[str, ...]) -> int:
    """Return the first non-empty integer value found for the given keys."""
    for key in keys:
        value = _read_value(source, key)
        if value is not None:
            numeric = _coerce_int(value)
            if numeric:
                return numeric
    return 0


def _usage_source(source: Any) -> Any:
    """Return the most likely token usage object from a provider response."""
    usage = _read_value(source, "usage")
    if usage is not None:
        return usage

    usage_metadata = _read_value(source, "usage_metadata")
    if usage_metadata is not None:
        return usage_metadata

    response_metadata = _read_value(source, "response_metadata")
    if response_metadata is not None:
        token_usage = _read_value(response_metadata, "token_usage")
        if token_usage is not None:
            return token_usage

    return source


def extract_token_usage(source: Any) -> TokenUsage:
    """Normalize provider-specific token metadata into TokenUsage.

    Args:
        source: A model response, usage object, LangChain AIMessage, or mapping
            containing token usage fields.

    Returns:
        TokenUsage: Normalized input, output, and total token counts. Missing or
            unrecognized metadata returns zero counts.
    """
    if source is None:
        return TokenUsage()

    usage = _usage_source(source)
    input_details = next(
        (
            _read_value(usage, key)
            for key in (
                "input_tokens_details",
                "input_token_details",
                "prompt_tokens_details",
                "prompt_token_details",
            )
            if _read_value(usage, key)
        ),
        {},
    )
    provider_input_tokens = _first_numeric_value(
        usage,
        (
            "input_tokens",
            "inputTokens",
            "prompt_tokens",
            "prompt_token_count",
            "promptTokenCount",
        ),
    )
    output_tokens = _first_numeric_value(
        usage,
        (
            "output_tokens",
            "outputTokens",
            "completion_tokens",
            "completion_token_count",
            "candidatesTokenCount",
        ),
    )
    output_details = next(
        (
            _read_value(usage, key)
            for key in (
                "output_tokens_details",
                "output_token_details",
                "completion_tokens_details",
                "completion_token_details",
            )
            if _read_value(usage, key)
        ),
        {},
    )
    reasoning_output_tokens = _first_numeric_value(
        usage,
        (
            "reasoning_output_tokens",
            "reasoning_tokens",
            "thoughts_token_count",
            "thoughtsTokenCount",
        ),
    )
    if not reasoning_output_tokens:
        reasoning_output_tokens = _first_numeric_value(
            output_details,
            (
                "reasoning_tokens",
                "reasoning",
                "thoughts_tokens",
                "thoughtsTokenCount",
            ),
        )
    cache_read_input_tokens = _first_numeric_value(
        usage,
        (
            "cached_input_tokens",
            "cache_read_input_tokens",
            "cacheReadInputTokens",
            "cached_content_token_count",
            "cachedContentTokenCount",
        ),
    )
    if not cache_read_input_tokens:
        cache_read_input_tokens = _first_numeric_value(
            input_details,
            (
                "cached_tokens",
                "cache_read",
                "cacheRead",
                "cache_read_input_tokens",
            ),
        )

    cache_write_input_tokens = _first_numeric_value(
        usage,
        (
            "cache_write_input_tokens",
            "cache_creation_input_tokens",
            "cacheWriteInputTokens",
        ),
    )
    if not cache_write_input_tokens:
        cache_write_input_tokens = _first_numeric_value(
            input_details,
            (
                "cache_write",
                "cache_creation",
                "cache_write_input_tokens",
                "cache_creation_input_tokens",
            ),
        )
    cache_details = _read_value(usage, "cacheDetails") or _read_value(
        usage, "cache_details"
    )
    cache_write_from_details = 0
    if not cache_write_input_tokens and isinstance(cache_details, list):
        cache_write_from_details = sum(
            _first_numeric_value(item, ("inputTokens", "input_tokens"))
            for item in cache_details
        )
        cache_write_input_tokens = cache_write_from_details

    input_includes_cache = bool(cache_write_from_details) or any(
        (
            _first_numeric_value(
                usage,
                (
                    "prompt_token_count",
                    "promptTokenCount",
                ),
            ),
            _first_numeric_value(
                usage,
                (
                    "cached_content_token_count",
                    "cachedContentTokenCount",
                ),
            ),
            _first_numeric_value(
                input_details,
                (
                    "cached_tokens",
                    "cache_read",
                    "cache_write",
                    "cache_creation",
                    "cache_write_input_tokens",
                    "cache_creation_input_tokens",
                ),
            ),
        )
    )
    if input_includes_cache:
        input_tokens = max(
            provider_input_tokens
            - cache_read_input_tokens
            - cache_write_input_tokens,
            0,
        )
        input_total_tokens = provider_input_tokens
    else:
        input_tokens = provider_input_tokens
        input_total_tokens = (
            provider_input_tokens
            + cache_read_input_tokens
            + cache_write_input_tokens
        )

    total_tokens = _first_numeric_value(
        usage,
        (
            "total_tokens",
            "total_token_count",
            "totalTokenCount",
            "totalTokens",
        ),
    )
    if total_tokens <= 0:
        total_tokens = input_total_tokens + output_tokens
    if output_tokens <= 0 and total_tokens > input_total_tokens:
        output_tokens = total_tokens - input_total_tokens
    # Providers report reasoning as a breakdown of output, never as an
    # additional billable category. Expand a provider's incomplete output total
    # when necessary, then clamp the subset to prevent double counting.
    if reasoning_output_tokens > output_tokens:
        output_tokens = reasoning_output_tokens
        if total_tokens < input_total_tokens + output_tokens:
            total_tokens = input_total_tokens + output_tokens
    reasoning_output_tokens = min(reasoning_output_tokens, output_tokens)

    return TokenUsage(
        input_tokens=input_tokens,
        cached_input_tokens=cache_read_input_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
        cache_write_input_tokens=cache_write_input_tokens,
        input_total_tokens=input_total_tokens,
        output_tokens=output_tokens,
        reasoning_output_tokens=reasoning_output_tokens,
        total_tokens=total_tokens,
    )


def usage_dict_from_tokens(usage: TokenUsage) -> dict[str, int]:
    """Return legacy API usage fields, adding cache reads when non-zero."""
    result = {
        "prompt_tokens": int(usage.input_tokens or 0),
        "completion_tokens": int(usage.output_tokens or 0),
        "total_tokens": int(usage.total_tokens or 0),
    }
    if usage.cached_input_tokens:
        result["cached_prompt_tokens"] = int(usage.cached_input_tokens)
    return result


def extract_user_id_from_request(request: Any) -> Optional[str]:
    """Return the validated caller identity for usage logging.

    The identity comes only from ``request.state.user``, which
    :func:`app.security.require_user` sets after validating the XSUAA token
    (or to the fixed ``local-developer`` / ``public`` user). Client headers
    such as ``X-User-Id`` and unverified JWT payloads are never trusted.

    Args:
        request: FastAPI/Starlette request, or any object with ``state``.

    Returns:
        The user id, or None when no authenticated user is attached.
    """
    state = getattr(request, "state", None)
    user = getattr(state, "user", None) if state is not None else None
    user_id = getattr(user, "user_id", None)
    return str(user_id) if user_id else None


def extract_client_host_from_request(request: Any) -> Optional[str]:
    """Extract a useful client identifier from request headers or connection info."""
    headers = getattr(request, "headers", {}) or {}

    explicit_host = headers.get("x-client-host")
    if explicit_host:
        return str(explicit_host)

    user_agent = headers.get("user-agent")
    if user_agent:
        return str(user_agent)

    forwarded_for = headers.get("x-forwarded-for")
    if forwarded_for:
        return str(forwarded_for).split(",", 1)[0].strip()

    client = getattr(request, "client", None)
    return getattr(client, "host", None) if client else None


def actor_type_for_user(user_id: Optional[str], explicit: Optional[str] = None) -> str:
    """Return the actor type to store in the LLM usage event."""
    if explicit in {"human", "system", "batch", "unknown"}:
        return explicit
    if user_id:
        return "human"
    return "unknown"


def emit_llm_usage_event(
    *,
    route: str,
    method: str = "POST",
    user_id: Optional[str] = None,
    actor_type: Optional[str] = None,
    client_host: Optional[str] = None,
    provider: str = "sap-ai-core",
    model: str = "unknown",
    llm_endpoint: str = "chat.completions",
    input_tokens: int = 0,
    cached_input_tokens: int = 0,
    cache_read_input_tokens: Optional[int] = None,
    cache_write_input_tokens: int = 0,
    input_total_tokens: Optional[int] = None,
    total_tokens: Optional[int] = None,
    output_tokens: int = 0,
    reasoning_output_tokens: int = 0,
    outcome: str = "success",
    latency_ms: Optional[int] = None,
    correlation_id: Optional[str] = None,
    operation: Optional[str] = None,
    turn_index: Optional[int] = None,
    subject_type: Optional[str] = None,
    subject_id: Optional[str] = None,
) -> dict[str, Any]:
    """Emit one structured LLM usage event to stdout.

    Args:
        route: HTTP route path or internal call label where the model was used.
        method: HTTP method or "INTERNAL" for non-request model calls.
        user_id: Raw user identifier to hash before logging.
        actor_type: Optional explicit actor type.
        client_host: Browser, host, or forwarded address for client context.
        provider: Provider label expected by Cloud Logging dashboards.
        model: Model deployment name.
        llm_endpoint: Provider endpoint family, such as "chat.completions".
        input_tokens: Uncached prompt or input token count.
        cached_input_tokens: Legacy cache-read token count.
        cache_read_input_tokens: Explicit cache-read token count.
        cache_write_input_tokens: Cache-write token count.
        input_total_tokens: Total input including cache reads and writes.
        total_tokens: Provider total, when reported.
        output_tokens: Completion or output token count.
        reasoning_output_tokens: Reasoning subset already included in output.
        outcome: "success" or "error" for the attempted model call.
        latency_ms: Model call latency in milliseconds.
        correlation_id: Optional request correlation identifier.
        operation: Stable use-case operation label.
        turn_index: One-based model-call index within an invocation.
        subject_type: Optional DPP subject grain the call was about
            ("model"/"variant"), for per-product usage attribution.
        subject_id: Optional DPP subject identifier the call was about.

    Returns:
        The exact event mapping emitted to stdout.
    """
    vcap = _vcap_application()
    input_tokens = int(input_tokens or 0)
    cached_input_tokens = int(cached_input_tokens or 0)
    cache_read_input_tokens = int(
        cache_read_input_tokens
        if cache_read_input_tokens is not None
        else cached_input_tokens
    )
    cache_write_input_tokens = int(cache_write_input_tokens or 0)
    input_total_tokens = int(
        input_total_tokens
        if input_total_tokens is not None
        else input_tokens + cache_read_input_tokens + cache_write_input_tokens
    )
    output_tokens = int(output_tokens or 0)
    reasoning_output_tokens = min(
        int(reasoning_output_tokens or 0),
        output_tokens,
    )
    total_tokens = int(
        total_tokens
        if total_tokens is not None
        else input_total_tokens + output_tokens
    )

    resolved_correlation_id = correlation_id or str(uuid.uuid4())
    event = {
        "event_id": str(uuid.uuid4()),
        "schema_version": "btp.llm_usage.v1",
        "event_type": "llm_usage",
        "event_time": _now_utc(),
        "app_name": vcap.get("application_name") or vcap.get("name"),
        "space_name": vcap.get("space_name"),
        "org_name": vcap.get("organization_name") or vcap.get("org_name"),
        "route": route,
        "method": method,
        "user_hash": _hash_user(user_id),
        "actor_type": actor_type_for_user(user_id, actor_type),
        "client_host": client_host,
        "provider": provider,
        "model": model,
        "llm_endpoint": llm_endpoint,
        "input_tokens": input_tokens,
        "cached_input_tokens": cache_read_input_tokens,
        "cache_read_input_tokens": cache_read_input_tokens,
        "cache_write_input_tokens": cache_write_input_tokens,
        "input_total_tokens": input_total_tokens,
        "output_tokens": output_tokens,
        "reasoning_output_tokens": reasoning_output_tokens,
        "total_tokens": total_tokens,
        "operation": operation,
        "turn_index": int(turn_index) if turn_index is not None else None,
        "subject_type": subject_type,
        "subject_id": subject_id,
        "outcome": outcome,
        "latency_ms": int(latency_ms) if latency_ms is not None else None,
        "correlation_id": resolved_correlation_id,
    }

    print(json.dumps(event, ensure_ascii=False, separators=(",", ":")), flush=True)
    dispatch_usage_event(event)
    return event
