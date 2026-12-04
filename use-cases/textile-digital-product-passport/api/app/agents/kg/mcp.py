"""Load optional namespaced tools from configured MCP servers."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool

from .config import MCPSettings

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class MCPManager:
    """Own optional MCP tools and diagnostics while MCP remains disabled."""

    tools: list[BaseTool] = field(default_factory=list)
    diagnostics: dict[str, str] = field(default_factory=dict)
    _clients: list[Any] = field(default_factory=list)

    @classmethod
    async def create(cls, settings: MCPSettings) -> "MCPManager":
        """Connect enabled servers, leaving disabled servers dependency-free."""

        manager = cls()
        for name, server in settings.servers.items():
            if not server.enabled:
                manager.diagnostics[name] = "disabled"
                continue
            try:
                from langchain_mcp_adapters.client import MultiServerMCPClient

                client = MultiServerMCPClient(
                    {name: server.connection()},
                    tool_name_prefix=True,
                    handle_tool_errors=True,
                )
                tools = await client.get_tools(server_name=name)
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                if server.required:
                    raise RuntimeError(
                        f"Required MCP server {name!r} failed: {message}"
                    ) from error
                logger.warning("Optional MCP server %s failed: %s", name, message)
                manager.diagnostics[name] = message
                continue
            manager._clients.append(client)
            manager.tools.extend(tools)
            manager.diagnostics[name] = f"connected ({len(tools)} tools)"
        return manager

    async def aclose(self) -> None:
        """Close clients that expose an asynchronous close method."""

        for client in self._clients:
            close = getattr(client, "aclose", None)
            if close:
                await close()
        self._clients.clear()

