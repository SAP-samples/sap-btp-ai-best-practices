"""Structured quality-report extraction through the SAP Gen AI Hub Responses API.

The caller supplies the native ``AsyncOpenAI`` client (the same lifespan-managed
SAP Gen AI Hub client used by :mod:`app.kg.qa`). This module never creates
credentials or opens a HANA connection; it only turns one PDF into a validated
:class:`~app.kg.quality.schema.QualityReport`.

The extraction call mirrors the proven ``run_direct`` path from
``scripts/quality_extraction/run.py``: a single configurable model call using
``responses.parse`` with the PDF inlined as a base64 ``input_file`` data URL and
the ``QualityReport`` Pydantic model as ``text_format`` (OpenAI Responses strict
structured output). Every call emits one normalized token-usage event.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Any

from app.config import DEFAULT_DOCUMENT_PROCESSING_MODEL
from app.kg.quality.instructions import build_instructions, build_task_text
from app.kg.quality.schema import QualityReport
from app.observability.llm_usage_logging import (
    emit_llm_usage_event,
    extract_token_usage,
)


@dataclass(frozen=True)
class QualityExtractionSettings:
    """Server-owned model settings for quality-report extraction.

    Attributes:
        model: SAP Gen AI Hub model deployment name.
        reasoning_effort: Responses ``reasoning.effort`` level (repo default is
            ``low``, matching the validated extraction harness).
        max_output_tokens: Optional output cap. Left ``None`` because a full
            quality report is large and must not be truncated mid-structure.
    """

    model: str = DEFAULT_DOCUMENT_PROCESSING_MODEL
    reasoning_effort: str = "low"
    max_output_tokens: int | None = None

    def __post_init__(self) -> None:
        """Reject an out-of-range explicit output limit."""

        if self.max_output_tokens is not None and self.max_output_tokens < 1:
            raise ValueError("Responses output limit must be positive when set")


class QualityExtractionService:
    """Extract one textile quality-report PDF into a ``QualityReport``."""

    def __init__(
        self,
        client: Any,
        settings: QualityExtractionSettings | None = None,
    ) -> None:
        """Initialize the extraction service with an injected model client.

        Args:
            client: Configured SAP Gen AI Hub ``AsyncOpenAI`` instance.
            settings: Optional server settings; defaults to the application model at low
                reasoning effort.
        """

        self._client = client
        self._settings = settings or QualityExtractionSettings()

    async def extract(
        self,
        *,
        pdf_bytes: bytes,
        filename: str,
        mime_type: str = "application/pdf",
        route: str = "/api/v1/quality-reports",
        method: str = "POST",
        user_id: str | None = None,
        client_host: str | None = None,
        correlation_id: str | None = None,
    ) -> QualityReport:
        """Run one structured extraction and return the parsed quality report.

        Args:
            pdf_bytes: Raw bytes of the quality-report PDF.
            filename: Original filename, sent to the model and used for logging.
            mime_type: Document MIME type; defaults to ``application/pdf``.
            route: API route recorded in usage telemetry.
            method: HTTP method recorded in usage telemetry.
            user_id: Optional user identity that the logger hashes.
            client_host: Optional caller host or user-agent value.
            correlation_id: Optional request/job correlation identifier.

        Returns:
            The validated ``QualityReport`` parsed by the Responses API.

        Raises:
            ValueError: If the Responses API returns no valid ``QualityReport``.
            Exception: Any provider error is re-raised after a usage event is
                still emitted with ``outcome="error"``.
        """

        started = time.perf_counter()
        response: Any = None
        try:
            response = await self._client.responses.parse(
                model=self._settings.model,
                instructions=build_instructions(),
                input=self._build_input(pdf_bytes, filename, mime_type),
                text_format=QualityReport,
                reasoning={"effort": self._settings.reasoning_effort},
                store=False,
                **(
                    {"max_output_tokens": self._settings.max_output_tokens}
                    if self._settings.max_output_tokens is not None
                    else {}
                ),
            )
            parsed = response.output_parsed
            if not isinstance(parsed, QualityReport):
                raise ValueError("Responses API returned no valid QualityReport")
            self._emit_usage(
                response,
                outcome="success",
                latency_ms=self._latency_ms(started),
                route=route,
                method=method,
                user_id=user_id,
                client_host=client_host,
                correlation_id=correlation_id,
            )
            return parsed
        except Exception as exc:
            self._emit_usage(
                response or getattr(exc, "response", None),
                outcome="error",
                latency_ms=self._latency_ms(started),
                route=route,
                method=method,
                user_id=user_id,
                client_host=client_host,
                correlation_id=correlation_id,
            )
            raise

    @staticmethod
    def _build_input(
        pdf_bytes: bytes,
        filename: str,
        mime_type: str,
    ) -> list[dict[str, Any]]:
        """Build the native Responses ``input`` with an inlined base64 PDF.

        The native Gen AI Hub Responses client cannot read local paths, so the
        document is inlined as a ``data:<mime>;base64,<...>`` URL exactly as the
        validated direct-extraction harness does (``run.py`` ``_direct_input``).

        Args:
            pdf_bytes: Raw PDF bytes.
            filename: Filename attached to the file block.
            mime_type: Document MIME type.

        Returns:
            A single user message with a PDF file block and a task text block.
        """

        encoded = base64.b64encode(pdf_bytes).decode("ascii")
        data_url = f"data:{mime_type};base64,{encoded}"
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_file",
                        "filename": filename,
                        "file_data": data_url,
                    },
                    {"type": "input_text", "text": build_task_text()},
                ],
            }
        ]

    def _emit_usage(
        self,
        response: Any,
        *,
        outcome: str,
        latency_ms: int,
        route: str,
        method: str,
        user_id: str | None,
        client_host: str | None,
        correlation_id: str | None,
    ) -> None:
        """Emit one complete Responses usage event for this extraction call."""

        usage = extract_token_usage(response)
        emit_llm_usage_event(
            route=route,
            method=method,
            user_id=user_id,
            client_host=client_host,
            provider="sap-ai-core",
            model=self._settings.model,
            llm_endpoint="responses",
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cache_read_input_tokens=usage.cache_read_input_tokens,
            cache_write_input_tokens=usage.cache_write_input_tokens,
            input_total_tokens=usage.input_total_tokens,
            output_tokens=usage.output_tokens,
            reasoning_output_tokens=usage.reasoning_output_tokens,
            total_tokens=usage.total_tokens,
            outcome=outcome,
            latency_ms=latency_ms,
            correlation_id=correlation_id,
            operation="quality_report_extraction",
            turn_index=1,
        )

    @staticmethod
    def _latency_ms(started: float) -> int:
        """Return elapsed monotonic time in milliseconds."""

        return int((time.perf_counter() - started) * 1000)
