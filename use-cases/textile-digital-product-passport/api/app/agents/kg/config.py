"""Load and validate the knowledge-graph agent configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class ModelSettings(BaseModel):
    """Configure one SAP Generative AI Hub chat model."""

    model_config = ConfigDict(extra="forbid")
    provider: Literal["openai", "gemini", "claude"] = "openai"
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    reasoning_effort: str | None = None
    max_tokens: int | None = None
    use_responses_api: bool = True

    @property
    def llm_endpoint(self) -> str:
        """Return the provider endpoint label used in token telemetry."""

        return {
            "openai": "responses",
            "gemini": "generateContent",
            "claude": "converse",
        }[self.provider]


class SkillSettings(BaseModel):
    """Configure agent-local skill discovery."""

    model_config = ConfigDict(extra="forbid")
    directory: Path
    max_loaded_characters: int = Field(default=200_000, ge=1)


class MCPServerSettings(BaseModel):
    """Describe one optional MCP server extension."""

    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    required: bool = False
    transport: Literal["stdio", "sse", "streamable_http"]
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)

    def connection(self) -> dict[str, object]:
        """Return the adapter connection payload for this enabled server."""

        if self.transport == "stdio":
            if not self.command:
                raise ValueError("An enabled stdio MCP server requires command")
            return {"transport": "stdio", "command": self.command, "args": self.args}
        if not self.url:
            raise ValueError(f"An enabled {self.transport} MCP server requires url")
        return {"transport": self.transport, "url": self.url, "headers": self.headers}


class MCPSettings(BaseModel):
    """Group optional MCP server connections."""

    model_config = ConfigDict(extra="forbid")
    servers: dict[str, MCPServerSettings] = Field(default_factory=dict)


class MemorySettings(BaseModel):
    """Configure bounded conversation persistence."""

    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    table_name: Literal["DPP_KG_AGENT_MEMORY"] = "DPP_KG_AGENT_MEMORY"
    max_messages: int = Field(default=40, ge=2)
    # Conversations untouched for longer are deleted (finding #23).
    retention_days: int = Field(default=30, ge=1, le=3650)


class AgentConfig(BaseModel):
    """Represent the complete validated agent configuration."""

    model_config = ConfigDict(extra="forbid")
    base_prompt: str
    model: ModelSettings
    fallback_model: ModelSettings | None = None
    skills: SkillSettings
    mcp: MCPSettings = Field(default_factory=MCPSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    # LangGraph steps per invocation (one per model turn and per tool round).
    recursion_limit: int = Field(default=16, ge=2, le=100)
    # Wall-clock budget of one invocation, model turns and tools together.
    invocation_timeout_seconds: float = Field(default=120.0, ge=10.0, le=900.0)
    # Invocations running at the same time in one API instance; more get 429.
    max_concurrent_invocations: int = Field(default=4, ge=1, le=64)


def load_config(
    path: str | Path,
    *,
    model_provider: str | None = None,
    model_name: str | None = None,
    fallback_model_provider: str | None = None,
    fallback_model_name: str | None = None,
) -> AgentConfig:
    """Load YAML, resolve its skill directory, and return validated settings.

    Args:
        path: Agent YAML configuration file.
        model_provider: Optional ``KG_AGENT_PROVIDER`` override.
        model_name: Optional ``KG_AGENT_MODEL`` override.
        fallback_model_provider: Optional
            ``KG_AGENT_FALLBACK_PROVIDER`` override.
        fallback_model_name: Optional ``KG_AGENT_FALLBACK_MODEL`` override.

    Returns:
        Validated agent configuration.
    """

    config_path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Agent configuration must be a YAML mapping")
    skill_dir = Path(raw["skills"]["directory"])
    if not skill_dir.is_absolute():
        raw["skills"]["directory"] = str((config_path.parent / skill_dir).resolve())
    if model_provider and model_provider.strip():
        raw["model"]["provider"] = model_provider.strip()
    if model_name and model_name.strip():
        raw["model"]["name"] = model_name.strip()
    fallback_model = raw.get("fallback_model")
    if isinstance(fallback_model, dict):
        if fallback_model_provider and fallback_model_provider.strip():
            fallback_model["provider"] = fallback_model_provider.strip()
        if fallback_model_name and fallback_model_name.strip():
            fallback_model["name"] = fallback_model_name.strip()
    return AgentConfig.model_validate(raw)
