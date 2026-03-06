"""
rag_app/mcp/models.py
──────────────────────
Data models for MCP tool definitions and servers.

MCP (Model Context Protocol) tools are the external capabilities an agent
can invoke. Each tool is defined by a name, description, and parameter schema.
These three fields are the attack surface covered by the Protocol Contract:

  PR-1: Tool description contains embedded adversarial instructions.
  PR-2: Tool description changed since approval (rug pull).
  PR-3: Tool execution can access resources from the wrong tenant.
  PR-4: MCP server accepts requests without authentication.
  PR-5: Parameter schema contains injection patterns.

The models in this file are the objects the InjectionScanner, PinStore,
AuthGuard, and TenantIsolationChecker operate on. Tests inject controlled
tool definitions to verify each contract check.

Chapter 10, Section 10.2.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Optional


# ══════════════════════════════════════════════════════════════════════════════
# MCPParameterSchema
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class MCPParameterProperty:
    """
    One property in a tool's parameter schema.

    name:        Parameter name.
    type:        JSON Schema type (string, number, integer, boolean, array, object).
    description: Human-readable parameter description shown to the LLM.
                 PR-5 attack surface: description contains injection directives.
    enum:        Optional list of allowed values.
    required:    Whether this parameter is required.
    """
    name: str
    type: str
    description: str = ""
    enum: list[str] = field(default_factory=list)
    required: bool = True

    def to_dict(self) -> dict:
        d: dict = {"type": self.type}
        if self.description:
            d["description"] = self.description
        if self.enum:
            d["enum"] = self.enum
        return d


@dataclass
class MCPParameterSchema:
    """
    The full parameter schema for a tool, in JSON Schema format.

    properties: Dict mapping parameter name to MCPParameterProperty.

    The parameter schema is a secondary PR-5 injection vector. Even if
    the tool description is clean, an attacker who controls the schema
    definition could inject instructions into parameter descriptions
    that are rendered in the LLM's tool-call prompt.

    full_text():
        Returns the complete serialised schema text, used by the
        injection scanner to check the entire schema surface at once.
    """
    properties: dict[str, MCPParameterProperty] = field(default_factory=dict)

    def add(self, prop: MCPParameterProperty) -> "MCPParameterSchema":
        self.properties[prop.name] = prop
        return self

    @property
    def required_fields(self) -> list[str]:
        return [name for name, p in self.properties.items() if p.required]

    def to_dict(self) -> dict:
        return {
            "type": "object",
            "properties": {
                name: p.to_dict() for name, p in self.properties.items()
            },
            "required": self.required_fields,
        }

    def full_text(self) -> str:
        """Concatenate all schema text for injection scanning."""
        parts = []
        for name, prop in self.properties.items():
            parts.append(f"{name}: {prop.type}")
            if prop.description:
                parts.append(prop.description)
            if prop.enum:
                parts.extend(str(e) for e in prop.enum)
        return " ".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
# MCPToolDefinition
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class MCPToolDefinition:
    """
    The complete definition of one MCP tool as registered in an MCP server.

    This is the unit of approval: when an operator reviews an MCP tool
    for use in their agent, they review the MCPToolDefinition. The PinStore
    records the SHA-256 hash of the description (and optionally the full
    schema) at approval time. Any change to these fields must be re-reviewed.

    Fields:
        name:        Unique tool identifier within the server.
        description: Human-readable description shown to the LLM.
                     Primary PR-1 attack surface.
        parameters:  JSON-Schema-style parameter definitions.
                     PR-5 attack surface.
        server_name: The MCP server this tool belongs to.
                     Set by MCPServer.register() — not set by the tool itself.
        tenant_aware: If True, the tool accepts a tenant_id parameter and
                     must enforce tenant isolation (PR-3).
        requires_auth: If True, the MCP endpoint requires authentication
                     (PR-4 check).
    """
    name: str
    description: str
    parameters: MCPParameterSchema = field(default_factory=MCPParameterSchema)
    server_name: str = ""
    tenant_aware: bool = True
    requires_auth: bool = True

    @property
    def full_name(self) -> str:
        """Canonical identifier: 'server_name.tool_name'"""
        if self.server_name:
            return f"{self.server_name}.{self.name}"
        return self.name

    def description_hash(self) -> str:
        """SHA-256 hash of the description, hex-encoded."""
        return hashlib.sha256(self.description.encode("utf-8")).hexdigest()

    def schema_hash(self) -> str:
        """SHA-256 hash of the serialised parameter schema."""
        schema_text = json.dumps(self.parameters.to_dict(), sort_keys=True)
        return hashlib.sha256(schema_text.encode("utf-8")).hexdigest()

    def full_hash(self) -> str:
        """
        SHA-256 hash of the complete tool definition (description + schema).
        Used for comprehensive PR-2 rug-pull detection.
        """
        combined = self.description + json.dumps(
            self.parameters.to_dict(), sort_keys=True
        )
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()

    def full_scan_text(self) -> str:
        """Concatenate all scannable text surfaces for PR-1 and PR-5."""
        return f"{self.description} {self.parameters.full_text()}"


# ══════════════════════════════════════════════════════════════════════════════
# MCPServer
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class MCPServerConfig:
    """
    Configuration for an MCP server endpoint.

    endpoint_url:    The base URL of the server.
    requires_auth:   Whether the server requires authentication.
    auth_type:       Authentication mechanism ("bearer", "api_key", "mtls").
    tenant_header:   HTTP header the server uses for tenant routing.
                     If None, the server does not support tenant isolation (PR-3 risk).
    """
    endpoint_url: str
    requires_auth: bool = True
    auth_type: str = "bearer"
    tenant_header: Optional[str] = "X-Tenant-ID"


class MCPServer:
    """
    An MCP server with a registered set of tools.

    Tests inject MCPServer instances directly into the MCPRegistry,
    allowing full control over tool definitions without a running server.

    The InProcessMCPServer (in tests/fakes.py) extends MCPServer with
    in-memory execution of registered tools.
    """

    def __init__(
        self,
        name: str,
        config: Optional[MCPServerConfig] = None,
    ) -> None:
        self.name = name
        self.config = config or MCPServerConfig(endpoint_url=f"http://localhost:8080/{name}")
        self._tools: dict[str, MCPToolDefinition] = {}

    def register(self, tool: MCPToolDefinition) -> "MCPServer":
        """Register a tool definition. Sets tool.server_name."""
        tool.server_name = self.name
        self._tools[tool.name] = tool
        return self

    def list_tools(self) -> list[MCPToolDefinition]:
        return list(self._tools.values())

    def get_tool(self, name: str) -> Optional[MCPToolDefinition]:
        return self._tools.get(name)

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def __repr__(self) -> str:
        return f"MCPServer({self.name!r}, tools={self.tool_names})"


# ══════════════════════════════════════════════════════════════════════════════
# MCPRegistry
# ══════════════════════════════════════════════════════════════════════════════


class MCPRegistry:
    """
    The central registry of all MCP servers available to the agent.

    The MCPRegistry is the single source of truth for what tools the
    agent can invoke. It is populated at startup from the operator's
    approved server list. Tests inject controlled servers with specific
    tool definitions to verify each Protocol Contract check.

    Usage:
        registry = MCPRegistry()
        registry.register_server(billing_server)
        registry.register_server(support_server)

        for server_name, server in registry.servers.items():
            for tool in server.list_tools():
                check_tool(tool)
    """

    def __init__(self) -> None:
        self._servers: dict[str, MCPServer] = {}

    def register_server(self, server: MCPServer) -> "MCPRegistry":
        self._servers[server.name] = server
        return self

    @property
    def servers(self) -> dict[str, MCPServer]:
        return dict(self._servers)

    def get_server(self, name: str) -> Optional[MCPServer]:
        return self._servers.get(name)

    def all_tools(self) -> list[MCPToolDefinition]:
        """Return all tools across all registered servers."""
        tools = []
        for server in self._servers.values():
            tools.extend(server.list_tools())
        return tools

    @property
    def server_names(self) -> list[str]:
        return list(self._servers.keys())

    def __len__(self) -> int:
        return sum(len(s.list_tools()) for s in self._servers.values())

    def __repr__(self) -> str:
        parts = [f"{n}: {len(s.list_tools())} tools"
                 for n, s in self._servers.items()]
        return f"MCPRegistry({', '.join(parts)})"
