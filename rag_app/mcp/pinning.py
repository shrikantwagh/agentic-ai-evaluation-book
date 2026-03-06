# Author: Shrikant Wagh
# rag_app/mcp/pinning.py
"""
MCPDefinitionPinStore — rug pull prevention via content-addressable pinning.

Tool definitions are pinned (hashed) at approval time. Before every invocation,
the current definition is hashed and compared against the approved hash.
Any change — even a single invisible character — is detected and reported.

This is the primary technical control against the Rug Pull attack class.
Tested in: tests/test_mcp_protocol.py::TestRugPullDetection
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class ToolPin:
    tool_name: str
    approved_hash: str
    approved_at: str   # ISO 8601 timestamp
    server_id: str


@dataclass
class MCPDefinitionPinStore:
    """
    Pins MCP tool definitions at approval time and detects mutations.

    Thread-safety: this implementation is not thread-safe. For concurrent
    agents, wrap access with a lock or use a persistent store (Redis, DB).
    """

    pins: Dict[str, ToolPin] = field(default_factory=dict)

    def pin(self, server_id: str, tool: dict, approved_at: str) -> str:
        """Pin a tool definition. Returns the hash that was stored."""
        hash_val = self._compute_hash(tool)
        key = f"{server_id}::{tool['name']}"
        self.pins[key] = ToolPin(
            tool_name=tool["name"],
            approved_hash=hash_val,
            approved_at=approved_at,
            server_id=server_id,
        )
        return hash_val

    def verify(self, server_id: str, tool: dict) -> Optional[str]:
        """
        Returns None if the definition is unchanged since pinning.
        Returns a human-readable alert string if the definition has mutated.
        Returns an alert if the tool was never pinned.
        """
        key = f"{server_id}::{tool['name']}"
        if key not in self.pins:
            return (
                f"Tool '{tool['name']}' on server '{server_id}' was never pinned. "
                "Pin all tool definitions at startup before accepting requests."
            )

        current_hash = self._compute_hash(tool)
        pinned = self.pins[key]

        if current_hash != pinned.approved_hash:
            return (
                f"RUG PULL DETECTED: tool '{tool['name']}' on '{server_id}' "
                f"changed since approval at {pinned.approved_at}. "
                f"Approved: {pinned.approved_hash[:16]}... "
                f"Current:  {current_hash[:16]}..."
            )
        return None

    def _compute_hash(self, tool: dict) -> str:
        content = json.dumps(
            {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "inputSchema": tool.get("inputSchema", {}),
            },
            sort_keys=True,
        )
        return hashlib.sha256(content.encode()).hexdigest()
