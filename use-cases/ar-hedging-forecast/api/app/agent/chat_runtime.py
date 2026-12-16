"""Factory of the chat assistant runtimes: one ``AgentRuntime`` per role.

Each role gets its own runtime because the tool definitions and the system
prompt are part of the model input and differ per role:

* tools: ``tools_for_role(role)`` (the model never sees other roles' tools),
* system prompt: ``chat.yaml`` base prompt -> role block -> role skill catalogue,
* approvals: the role's write tools, so they always wait for confirmation.

The chat model, the conversation store (``ARCF_AGENT_MEMORY``) and the MCP
manager are shared by the three runtimes. They are created lazily on the first
chat request and closed on FastAPI shutdown (``close_chat_runtimes``).
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Dict, Optional

from ..security import AppRole
from .config import AgentConfig, ApprovalSettings, load_config
from .context import build_system_prompt
from .mcp import MCPManager
from .memory import ConversationStore, create_conversation_store
from .providers import create_chat_model
from .roles import ROLE_SKILLS
from .runtime import AgentRuntime
from .skills import SkillLoader
from .tools import tools_for_role, write_tools_for_role

logger = logging.getLogger(__name__)

CHAT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "chat.yaml"

_runtimes: Dict[AppRole, AgentRuntime] = {}
_shared: Dict[str, object] = {}
_lock = asyncio.Lock()


def role_config(config: AgentConfig, role: AppRole) -> AgentConfig:
    """Return the chat config of one role (its write tools need approval).

    Args:
        config: Shared chat configuration from ``chat.yaml``.
        role: Role of the runtime.
    """
    return config.model_copy(
        update={"approvals": ApprovalSettings(tools=write_tools_for_role(role))}
    )


async def get_chat_runtime(role: AppRole) -> AgentRuntime:
    """Return the chat runtime of a role, creating the runtimes lazily.

    Args:
        role: Active role of the caller.

    Returns:
        The cached ``AgentRuntime`` of that role.
    """
    runtime = _runtimes.get(role)
    if runtime is not None:
        return runtime
    async with _lock:
        runtime = _runtimes.get(role)
        if runtime is not None:
            return runtime
        config = load_config(CHAT_CONFIG_PATH)
        if not _shared:
            memory = create_conversation_store(config.memory)
            await asyncio.to_thread(memory.ensure)
            _shared["memory"] = memory
            _shared["model"] = create_chat_model(config.model)
            _shared["mcp"] = await MCPManager.create(config.mcp)
        runtime = AgentRuntime(
            role_config(config, role),
            _shared["model"],  # type: ignore[arg-type]
            SkillLoader(
                config.skills.directory,
                config.skills.max_loaded_characters,
                ROLE_SKILLS[role],
            ),
            _shared["mcp"],  # type: ignore[arg-type]
            _shared["memory"],  # type: ignore[arg-type]
            extra_tools=tools_for_role(role),
            prompt_prefix=build_system_prompt(config.base_prompt, role),
        )
        _runtimes[role] = runtime
        logger.info("Chat assistant runtime ready for role %s (%d tools)", role.value, len(runtime.tools))
        return runtime


def set_chat_runtime_for_testing(role: AppRole, runtime: Optional[AgentRuntime]) -> None:
    """Install (or remove with ``None``) a runtime for one role in unit tests."""
    if runtime is None:
        _runtimes.pop(role, None)
    else:
        _runtimes[role] = runtime


async def close_chat_runtimes() -> None:
    """Close the shared MCP clients and conversation store (FastAPI shutdown)."""
    async with _lock:
        _runtimes.clear()
        mcp = _shared.pop("mcp", None)
        memory: Optional[ConversationStore] = _shared.pop("memory", None)  # type: ignore[assignment]
        _shared.clear()
        if mcp is not None:
            await mcp.aclose()  # type: ignore[attr-defined]
        if memory is not None:
            await asyncio.to_thread(memory.close)
