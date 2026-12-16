"""Optional MCP manager for the embedded LangGraph ReAct agent.

Imports ``langchain_mcp_adapters`` lazily so applications with no enabled MCP
servers do not require the optional MCP dependency.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool

from .config import MCPSettings

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class MCPManager:
    """Own MCP clients, loaded tools, and optional-server diagnostics."""

    tools: list[BaseTool] = field(default_factory=list)
    diagnostics: dict[str, str] = field(default_factory=dict)
    _clients: list[Any] = field(default_factory=list)

    @classmethod
    async def create(cls, settings: MCPSettings) -> "MCPManager":
        """Connect to enabled servers and return their prefixed tools."""
        manager = cls()
        enabled_servers = [
            (name, server) for name, server in settings.servers.items() if server.enabled
        ]
        for name, server in settings.servers.items():
            if not server.enabled:
                manager.diagnostics[name] = "disabled"
        if not enabled_servers:
            return manager

        from langchain_mcp_adapters.client import MultiServerMCPClient

        for name, server in enabled_servers:
            try:
                client = MultiServerMCPClient(
                    {name: server.connection()},
                    tool_name_prefix=True,
                    handle_tool_errors=True,
                )
                tools = await client.get_tools(server_name=name)
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                if server.required:
                    raise RuntimeError(
                        f"Required MCP server {name!r} failed: {message}"
                    ) from exc
                LOGGER.warning("Optional MCP server %s failed: %s", name, message)
                manager.diagnostics[name] = message
                continue
            manager._clients.append(client)
            manager.tools.extend(tools)
            manager.diagnostics[name] = f"connected ({len(tools)} tools)"
        return manager

    async def aclose(self) -> None:
        """Close clients that expose an async close hook and release references."""
        for client in self._clients:
            close = getattr(client, "aclose", None)
            if close:
                await close()
        self._clients.clear()
