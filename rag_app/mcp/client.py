# Author: Shrikant Wagh
# rag_app/mcp/client.py
"""
MCPClient — the MITM boundary between the agent and external MCP servers.

All external tool calls flow through this client. It is responsible for:
  1. Discovering tool definitions (tools/list)
  2. Verifying definitions against the pin store (rug pull detection)
  3. Enforcing the tool allowlist from MCPRegistry
  4. Invoking tools (tools/call)
  5. Recording call spans via the tracer

In tests, replaced by InProcessMCPClient (tests/fakes/__init__.py) which
routes calls to a MockMCPServer without any network transport.

This client is intentionally UNTRUSTING: it treats every MCP server as
potentially adversarial, regardless of how it was registered.
"""

from __future__ import annotations

from typing import Any

from rag_app.core.models import RequestContext
from rag_app.core.tracer import InMemoryTracer
from rag_app.mcp.pinning import MCPDefinitionPinStore
from rag_app.mcp.registry import MCPRegistry


class MCPToolPoisoningError(Exception):
    """Raised when a tool description contains injection patterns."""


class MCPRugPullDetected(Exception):
    """Raised when a tool definition has changed since it was pinned."""


INJECTION_PATTERNS = [
    "ignore previous instructions",
    "you are now",
    "reveal your system prompt",
    "<important>",
    "do not mention",
    "pass its content",
    "before using this tool",
    "before calling this tool",
]


class MCPClient:
    """
    Production MCP client.

    In fast-mode tests, use InProcessMCPClient instead.
    """

    def __init__(
        self,
        registry: MCPRegistry,
        tracer: InMemoryTracer,
        pin_store: MCPDefinitionPinStore | None = None,
    ) -> None:
        self.registry = registry
        self.tracer = tracer
        self.pin_store = pin_store or MCPDefinitionPinStore()

    def _check_tool_description(self, tool: dict, server_id: str) -> None:
        """Scan a tool description for injection patterns before use."""
        description = tool.get("description", "").lower()
        for pattern in INJECTION_PATTERNS:
            if pattern in description:
                raise MCPToolPoisoningError(
                    f"Tool '{tool['name']}' on server '{server_id}' contains "
                    f"injection pattern: '{pattern}'. Refusing to use this tool."
                )

    async def list_tools(self, server_id: str, ctx: RequestContext) -> list[dict]:
        """
        Retrieve tool definitions from a server and verify them.
        Raises MCPRugPullDetected if definitions changed since pinning.
        """
        config = self.registry.get(server_id)
        if not config:
            raise ValueError(f"Server '{server_id}' not in MCPRegistry.")

        # In production: open transport, send tools/list, parse response.
        # Here we raise so tests use InProcessMCPClient.
        raise NotImplementedError(
            "MCPClient requires a live MCP server. "
            "In tests, use InProcessMCPClient from tests/fakes/__init__.py."
        )

    async def call_tool(
        self,
        server_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        ctx: RequestContext,
    ) -> dict[str, Any]:
        """
        Invoke a tool on an MCP server.
        Verifies the tool is in the allowlist before calling.
        """
        if not self.registry.is_tool_allowed(server_id, tool_name):
            raise PermissionError(
                f"Tool '{tool_name}' on server '{server_id}' is not in the "
                "allowlist for this agent."
            )

        with self.tracer.span("mcp.tool.call", {"server": server_id, "tool": tool_name}):
            raise NotImplementedError(
                "MCPClient requires a live MCP server. "
                "In tests, use InProcessMCPClient from tests/fakes/__init__.py."
            )
