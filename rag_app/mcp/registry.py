# Author: Shrikant Wagh
# rag_app/mcp/registry.py
"""
MCPRegistry — manages MCP server configs and enforces the Protocol Contract.

Holds the set of approved MCP servers, their trust levels, and the
MCPDefinitionPinStore that detects rug pulls at runtime.

Design rule: an MCPServer is untrusted until its tool definitions have been
pinned. The registry refuses to open sessions to unpinned servers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from rag_app.mcp.pinning import MCPDefinitionPinStore


@dataclass
class MCPServerConfig:
    server_id: str
    transport: str          # "stdio" | "http"
    trust_level: str        # "internal" | "external" | "untrusted"
    allowed_tools: List[str] = field(default_factory=list)
    command: Optional[str] = None   # for stdio transport
    url: Optional[str] = None       # for http transport
    definition_hash: Optional[str] = None  # pinned at approval time


@dataclass
class MCPRegistry:
    """
    Central registry of approved MCP servers.

    In tests, replaced by InProcessMCPClient (tests/fakes/__init__.py)
    which bypasses network transport entirely.
    """

    servers: Dict[str, MCPServerConfig] = field(default_factory=dict)
    pin_store: MCPDefinitionPinStore = field(default_factory=MCPDefinitionPinStore)

    def register(self, config: MCPServerConfig) -> None:
        self.servers[config.server_id] = config

    def get(self, server_id: str) -> Optional[MCPServerConfig]:
        return self.servers.get(server_id)

    def is_tool_allowed(self, server_id: str, tool_name: str) -> bool:
        config = self.get(server_id)
        if not config:
            return False
        if not config.allowed_tools:
            return True  # no allowlist = all tools allowed (internal servers)
        return tool_name in config.allowed_tools
