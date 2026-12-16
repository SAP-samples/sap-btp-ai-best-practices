"""Public data models shared by the embedded LangGraph ReAct agent and API."""

from __future__ import annotations

import base64
import mimetypes
import re
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ConfigDict, Field, field_validator


class RecommendedAction(BaseModel):
    """One concrete human decision or business verification step."""

    action: str = Field(
        description=(
            "One concise, actionable human decision or external business verification. "
            "Never tell the user to check metrics that the agent already computed."
        )
    )
    target_tab: Literal["horizons", "sales_plan", "top_accounts", "workflow", "none"] = Field(
        description=(
            "Which drill-down tab or workflow area supports this action: "
            "'top_accounts' for Open Invoices — Top Accounts, "
            "'horizons' for Horizons & Uncertainty Drivers, "
            "'sales_plan' for Entity Sales Plan Context, "
            "'workflow' for Consolidation/Submission/Nudge/Recalculate actions, "
            "or 'none'."
        )
    )
    priority: Literal["high", "medium", "low"] = Field(
        description="Operational priority for the user's current review."
    )


class DrilldownAiGuidance(BaseModel):
    """Structured diagnostic guidance produced by the AR Cash Forecast agent."""

    posture: Literal["ACTION_REQUIRED", "CAUTION", "HEALTHY"] = Field(
        description=(
            "Overall risk posture for this currency in the current cycle: "
            "'ACTION_REQUIRED' when urgent hedging/override intervention is needed, "
            "'CAUTION' when moderate risk or monitoring is warranted, "
            "'HEALTHY' when forecast drivers are stable and well-calibrated."
        )
    )
    headline: str = Field(
        description="1-2 sentence executive verdict grounded strictly in verified tool figures."
    )
    trigger_explanation: str = Field(
        description=(
            "1 concise sentence explaining why this guidance is shown given the active alert "
            "or entry screen context."
        )
    )
    whats_healthy: list[str] = Field(
        min_length=1,
        max_length=3,
        description="1-3 positive or stabilizing facts already verified by the agent.",
    )
    whats_at_risk: list[str] = Field(
        min_length=0,
        max_length=3,
        description="0-3 concrete risk factors already verified by the agent.",
    )
    root_cause_diagnosis: list[str] = Field(
        min_length=1,
        max_length=3,
        description="1-3 confirmed root causes backed by tool evidence.",
    )
    recommended_actions: list[RecommendedAction] = Field(
        min_length=2,
        max_length=3,
        description="2-3 concrete human decisions or business checks to take next.",
    )
    role_recommendation: str = Field(
        description=(
            "Concise final decision posture tailored to the caller's role "
            "(hedging/approval posture for Hedge Manager; accept-vs-adjust guidance for Business Partner)."
        )
    )


class Attachment(BaseModel):
    """Describe one local image or PDF supplied with a user message."""

    path: Path
    mime_type: str | None = None

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: Path) -> Path:
        """Return a resolved file path or reject a missing/non-file attachment."""
        path = value.expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Attachment does not exist or is not a file: {path}")
        return path

    def resolved_mime_type(self) -> str:
        """Return and validate the image or PDF MIME type for this attachment."""
        mime_type = self.mime_type or mimetypes.guess_type(self.path.name)[0]
        if not mime_type or not (
            mime_type.startswith("image/") or mime_type == "application/pdf"
        ):
            raise ValueError(
                f"Only images and PDFs are supported, got {mime_type!r} for {self.path.name}"
            )
        return mime_type

    def to_content_block(
        self,
        provider: Literal["openai", "gemini", "claude"] | None = None,
    ) -> dict[str, Any]:
        """Return a LangChain standard image or file content block."""
        mime_type = self.resolved_mime_type()
        encoded = base64.b64encode(self.path.read_bytes()).decode("ascii")
        if mime_type.startswith("image/"):
            return {"type": "image", "base64": encoded, "mime_type": mime_type}
        filename = (
            _bedrock_document_name(self.path.stem)
            if provider == "claude"
            else self.path.name
        )
        return {
            "type": "file",
            "base64": encoded,
            "mime_type": mime_type,
            "filename": filename,
        }


def _bedrock_document_name(value: str) -> str:
    """Return a non-empty PDF name accepted by Bedrock Converse."""
    normalized = re.sub(r"[^A-Za-z0-9()\[\] -]", "-", value)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized or "document"


class AgentResult(BaseModel):
    """Contain the final text, optional structured value, and invocation trace."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    output_text: str
    status: Literal["completed", "input_required"] = "completed"
    output_parsed: Any | None = None
    messages: list[BaseMessage]
    formatter_message: BaseMessage | None = None
    # Set with status "input_required": {"tool_calls": [{"name", "args", "id"}]}
    # of the write action(s) waiting for the user's confirmation.
    pending_action: dict[str, Any] | None = None
