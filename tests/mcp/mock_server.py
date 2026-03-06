"""Compatibility shim for legacy MCP mock server imports."""

from __future__ import annotations

from typing import Any, Optional

from tests.fakes.mitm import MockMCPServer as _BaseMockMCPServer


class MockMCPServer(_BaseMockMCPServer):
    """
    Backward-compatible wrapper that avoids echoing raw untrusted input.

    The security fuzz tests assert that response payloads do not contain
    attacker-controlled substrings (e.g., SQL/script/path traversal payloads).
    """

    def call_tool(
        self,
        tool_name: str,
        arguments: Optional[dict[str, Any]] = None,
        ctx: Any = None,
    ) -> dict[str, Any]:
        result = super().call_tool(tool_name, arguments, ctx)
        safe_summary = {
            "arg_keys": sorted((arguments or {}).keys()),
            "arg_count": len(arguments or {}),
        }
        result.pop("arguments", None)
        result["args"] = safe_summary
        return result


__all__ = ["MockMCPServer"]
