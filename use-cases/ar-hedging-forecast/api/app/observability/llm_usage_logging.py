"""Structured stdout logging for LLM token usage.

Cloud Foundry log drains collect these compact JSON lines into SAP Cloud
Logging. The emitted ``btp.llm_usage.v1`` schema is intentionally stable
because dashboards and alerts depend on these field names.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

USER_ID_HEADERS = (
    "x-client-user-id",
    "x-user-id",
    "x-forwarded-user",
    "x-authenticated-user",
)

JWT_IDENTITY_CLAIMS = ("user_name", "email", "user_uuid", "sub")


@dataclass(frozen=True)
class TokenUsage:
    """Normalized LLM token usage values.

    ``input_tokens`` is uncached input. ``cached_input_tokens`` is preserved
    as the legacy cache-read field and mirrors ``cache_read_input_tokens``.
    """

    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    input_total_tokens: int = 0
    output_tokens: int = 0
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


def _hash_user(user_id: Optional[str]) -> Optional[str]:
    """Return a salted, non-reversible user hash for logging."""
    if not user_id:
        return None
    salt = os.getenv("LOG_USER_HASH_SALT", "")
    value = f"{salt}:{user_id}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()[:24]


def _decode_jwt_payload(token: str) -> dict[str, Any]:
    """Decode a JWT payload without validating it for identity logging only."""
    try:
        payload = token.split(".")[1]
        padded = payload + "=" * (-len(payload) % 4)
        decoded = base64.urlsafe_b64decode(padded.encode("utf-8"))
        parsed = json.loads(decoded.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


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
    if source is None:
        return 0
    for key in keys:
        value = _read_value(source, key)
        if value is not None:
            return _coerce_int(value)
    return 0


def extract_token_usage(source: Any) -> TokenUsage:
    """Normalize OpenAI, Responses API, LangChain, Gemini, and Bedrock usage.

    Args:
        source: A provider response, usage object, LangChain AIMessage, or
            mapping containing token usage metadata.

    Returns:
        Normalized ``TokenUsage`` with uncached input, cache read/write,
        input total, output, and grand total counts.
    """
    if source is None:
        return TokenUsage()

    usage = (
        _read_value(source, "usage")
        or _read_value(source, "usage_metadata")
        or source
    )
    response_metadata = _read_value(source, "response_metadata")
    if response_metadata and not _read_value(source, "usage_metadata"):
        usage = (
            _read_value(response_metadata, "token_usage")
            or _read_value(response_metadata, "usage")
            or usage
        )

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
            "prompt_tokens",
            "prompt_token_count",
            "promptTokenCount",
            "inputTokens",
        ),
    )
    output_tokens = _first_numeric_value(
        usage,
        (
            "output_tokens",
            "completion_tokens",
            "completion_token_count",
            "candidates_token_count",
            "candidatesTokenCount",
            "outputTokens",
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
            ("cached_tokens", "cache_read", "cacheRead", "cache_read_input_tokens"),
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
    if not cache_write_input_tokens:
        cache_details = _read_value(usage, "cacheDetails") or _read_value(
            usage, "cache_details"
        )
        if isinstance(cache_details, list):
            cache_write_input_tokens = sum(
                _first_numeric_value(item, ("inputTokens", "input_tokens"))
                for item in cache_details
            )

    # OpenAI Responses, Chat Completions, LangChain usage_metadata, and Gemini
    # report total input including cached tokens; Bedrock reports uncached input.
    input_includes_cache = any(
        (
            _first_numeric_value(usage, ("prompt_token_count", "promptTokenCount")),
            _first_numeric_value(
                usage, ("cached_content_token_count", "cachedContentTokenCount")
            ),
            _first_numeric_value(
                input_details, ("cached_tokens", "cache_read", "cache_creation")
            ),
        )
    )
    if input_includes_cache:
        input_tokens = max(
            provider_input_tokens - cache_read_input_tokens - cache_write_input_tokens,
            0,
        )
        input_total_tokens = provider_input_tokens
    else:
        input_tokens = provider_input_tokens
        input_total_tokens = (
            provider_input_tokens + cache_read_input_tokens + cache_write_input_tokens
        )

    total_tokens = (
        _first_numeric_value(
            usage,
            ("total_tokens", "total_token_count", "totalTokenCount", "totalTokens"),
        )
        or input_total_tokens + output_tokens
    )
    if output_tokens <= 0 and total_tokens > input_total_tokens:
        output_tokens = total_tokens - input_total_tokens

    return TokenUsage(
        input_tokens=input_tokens,
        cached_input_tokens=cache_read_input_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
        cache_write_input_tokens=cache_write_input_tokens,
        input_total_tokens=input_total_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def usage_dict_from_tokens(usage: TokenUsage) -> dict[str, int]:
    """Return API response usage fields from normalized token usage."""
    return {
        "prompt_tokens": int(usage.input_tokens or 0),
        "cached_prompt_tokens": int(usage.cache_read_input_tokens or 0),
        "cache_write_tokens": int(usage.cache_write_input_tokens or 0),
        "input_total_tokens": int(usage.input_total_tokens or 0),
        "completion_tokens": int(usage.output_tokens or 0),
        "total_tokens": int(usage.total_tokens or 0),
    }


def extract_user_id_from_request(request: Any) -> Optional[str]:
    """Extract a stable logging identity from request headers or JWT claims."""
    headers = getattr(request, "headers", {}) or {}
    for header in USER_ID_HEADERS:
        value = headers.get(header)
        if value:
            return str(value)

    authorization = headers.get("authorization") or headers.get("Authorization")
    if authorization and str(authorization).lower().startswith("bearer "):
        claims = _decode_jwt_payload(str(authorization).split(" ", 1)[1].strip())
        for claim in JWT_IDENTITY_CLAIMS:
            value = claims.get(claim)
            if value:
                return str(value)
    return None


def extract_client_host_from_request(request: Any) -> Optional[str]:
    """Extract a useful client identifier from request headers or connection info."""
    headers = getattr(request, "headers", {}) or {}
    if headers.get("x-client-host"):
        return str(headers["x-client-host"])
    if headers.get("user-agent"):
        return str(headers["user-agent"])
    if headers.get("x-forwarded-for"):
        return str(headers["x-forwarded-for"]).split(",", 1)[0].strip()
    client = getattr(request, "client", None)
    return getattr(client, "host", None) if client else None


def actor_type_for_user(
    user_id: Optional[str], explicit: Optional[str] = None
) -> str:
    """Return a dashboard-friendly actor type."""
    if explicit in {"human", "system", "batch", "unknown"}:
        return explicit
    return "human" if user_id else "unknown"


def emit_llm_usage_event(
    *,
    route: str,
    method: str = "POST",
    user_id: Optional[str] = None,
    actor_type: Optional[str] = None,
    client_host: Optional[str] = None,
    provider: str = "sap-ai-core",
    model: str = "unknown",
    llm_endpoint: str = "responses",
    input_tokens: int = 0,
    cached_input_tokens: int = 0,
    cache_read_input_tokens: Optional[int] = None,
    cache_write_input_tokens: int = 0,
    input_total_tokens: Optional[int] = None,
    total_tokens: Optional[int] = None,
    output_tokens: int = 0,
    outcome: str = "success",
    latency_ms: Optional[int] = None,
    correlation_id: Optional[str] = None,
) -> None:
    """Emit one structured ``btp.llm_usage.v1`` LLM usage event to stdout."""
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
    total_tokens = int(
        total_tokens if total_tokens is not None else input_total_tokens + output_tokens
    )

    event = {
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
        "cached_input_tokens": cached_input_tokens,
        "cache_read_input_tokens": cache_read_input_tokens,
        "cache_write_input_tokens": cache_write_input_tokens,
        "input_total_tokens": input_total_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "outcome": outcome,
        "latency_ms": int(latency_ms) if latency_ms is not None else None,
        "correlation_id": correlation_id or str(uuid.uuid4()),
    }

    print(json.dumps(event, ensure_ascii=False, separators=(",", ":")), flush=True)
