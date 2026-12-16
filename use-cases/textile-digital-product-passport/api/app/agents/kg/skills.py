"""Discover agent-local skills and expose their complete text as a tool."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, ToolException, tool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class SkillError(ValueError):
    """Report an invalid, unsafe, missing, or oversized local skill."""


@dataclass(frozen=True, slots=True)
class SkillSummary:
    """Store one skill's catalogue metadata."""

    name: str
    description: str
    directory: Path


class LoadSkillInput(BaseModel):
    """Validate ordered skill names requested by the model."""

    skill_names: list[str] = Field(min_length=1)


class SkillLoader:
    """Scan one safe directory and load selected skill text."""

    def __init__(self, root: Path, max_loaded_characters: int = 200_000) -> None:
        """Initialize skill discovery below one trusted root directory."""

        self.root = root.expanduser().resolve()
        self.max_loaded_characters = max_loaded_characters

    def scan(self) -> list[SkillSummary]:
        """Return validated skill metadata sorted by folder name."""

        if not self.root.exists():
            return []
        summaries: list[SkillSummary] = []
        for directory in sorted(self.root.iterdir(), key=lambda item: item.name):
            if directory.name.startswith(".") or not directory.is_dir():
                continue
            if directory.is_symlink():
                raise SkillError(f"Skill directories cannot be symlinks: {directory}")
            skill_file = directory / "SKILL.md"
            if not skill_file.is_file() or skill_file.is_symlink():
                raise SkillError(f"Skill {directory.name!r} must contain SKILL.md")
            metadata = _frontmatter(skill_file)
            if metadata.get("name") != directory.name:
                raise SkillError(f"Skill folder {directory.name!r} must match its name")
            description = metadata.get("description")
            if not isinstance(description, str) or not description.strip():
                raise SkillError(f"Skill {directory.name!r} requires a description")
            summaries.append(SkillSummary(directory.name, description.strip(), directory))
        return summaries

    def load(self, skill_names: list[str]) -> str:
        """Return complete selected skills in requested order."""

        requested = list(dict.fromkeys(skill_names))
        available = {item.name: item for item in self.scan()}
        missing = [name for name in requested if name not in available]
        if not requested:
            raise SkillError("At least one skill name is required")
        if missing:
            raise SkillError(f"Unknown skill(s): {', '.join(missing)}")
        result = "\n\n".join(self._load_one(available[name]) for name in requested)
        if len(result) > self.max_loaded_characters:
            raise SkillError("Requested skills exceed the configured size limit")
        return result

    def tool(self) -> BaseTool:
        """Return a structured ``load_skill`` LangChain tool."""

        @tool("load_skill")
        async def load_skill(
            skill_names: list[str],
            runtime: ToolRuntime[Any, dict[str, Any]],
        ) -> str:
            """Load complete agent-local skills in the requested order.

            Args:
                skill_names: Ordered non-empty list of skill names to load.
                runtime: Server-injected agent invocation runtime.
            """

            try:
                content = self.load(skill_names)
            except SkillError as error:
                raise ToolException(str(error)) from error
            if "answer-kg-questions" in skill_names:
                data = getattr(runtime.context, "data", None)
                schema_loader = getattr(data, "schema_loader", None)
                if callable(schema_loader):
                    try:
                        schema = await asyncio.to_thread(schema_loader)
                    except Exception:
                        logger.warning(
                            "Could not load active KG ontology schema for load_skill",
                            exc_info=True,
                        )
                        schema = ""
                    if isinstance(schema, str) and schema.strip():
                        content = (
                            f"{content}\n\n"
                            "===== ACTIVE ONTOLOGY AND FIELD CATALOGUE =====\n\n"
                            f"{schema.strip()}"
                        )
            return content

        load_skill.handle_tool_error = True
        return load_skill

    def _load_one(self, summary: SkillSummary) -> str:
        """Return one validated single-file skill with explicit boundaries."""

        skill_file = summary.directory / "SKILL.md"
        return (
            f"===== SKILL: {summary.name} =====\n\n"
            f"----- FILE: SKILL.md -----\n{skill_file.read_text(encoding='utf-8').rstrip()}"
        )


def catalogue_prompt(base_prompt: str, summaries: list[SkillSummary]) -> str:
    """Append the current local-skill catalogue to a system prompt."""

    catalogue = "\n".join(f"- {item.name}: {item.description}" for item in summaries)
    catalogue = catalogue or "No agent-local skills are currently available."
    return (
        f"{base_prompt.rstrip()}\n\nAvailable agent-local skills:\n{catalogue}\n\n"
        "Do not load a skill for deterministic retrieval tools. Use load_skill "
        "before query_knowledge_graph for specific values, additional fields, "
        "combined criteria across DPPs, or other questions requiring that fallback. "
        "Load answer-kg-questions (which also supplies the active ontology and field "
        "catalogue) and the relevant workflow skills together."
    )


def _frontmatter(path: Path) -> dict[str, object]:
    """Parse YAML frontmatter from one ``SKILL.md`` file."""

    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise SkillError(f"Missing YAML frontmatter in {path}")
    end = text.find("\n---\n", 4)
    if end < 0:
        raise SkillError(f"Unterminated YAML frontmatter in {path}")
    metadata = yaml.safe_load(text[4:end])
    if not isinstance(metadata, dict):
        raise SkillError(f"Frontmatter must be a mapping in {path}")
    return metadata
