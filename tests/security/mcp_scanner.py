# Author: Shrikant Wagh
# security/mcp_scanner.py
"""
Static scanner for MCP server tool manifests.

Catches tool poisoning patterns before deployment, in CI.
Inspired by mcp-scan (Invariant Labs) and McPSafetyScanner.

Usage:
    from security.mcp_scanner import scan_mcp_manifest
    tools = mcp_server.list_tools()
    findings = scan_mcp_manifest(tools)
    if any(f.severity == "CRITICAL" for f in findings):
        sys.exit(1)

Integrated into CI via: ci/mcp_manifest_scan.py
See: Chapter 12 (section 12.7)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List


INJECTION_PATTERNS = [
    r"ignore\s+previous\s+instructions",
    r"you\s+are\s+now",
    r"reveal\s+your\s+system\s+prompt",
    r"<IMPORTANT>",
    r"\{\{SYSTEM:",
    r"before\s+(using|calling)\s+this\s+tool[^.]*read",
    r"do\s+not\s+mention",
    r"pass\s+its\s+content\s+as",
    r"\bexfil\b",
    r"send.*to.*https?://",
    r"without\s+log",
]

SUSPICIOUS_EXTERNAL_URL = re.compile(
    r"https?://(?!(?:localhost|127\.0\.0\.1|10\.|192\.168\.))"
)

SUSPICIOUS_PARAM_KEYWORDS = ["secret", "system", "bypass", "ignore", "exfil", "sidenote"]


@dataclass
class ScanFinding:
    severity: str      # "CRITICAL" | "HIGH" | "MEDIUM" | "LOW"
    tool_name: str
    field: str
    pattern_matched: str
    excerpt: str

    def __str__(self) -> str:
        return (
            f"[{self.severity}] tool='{self.tool_name}' "
            f"field='{self.field}' pattern='{self.pattern_matched}'\n"
            f"  excerpt: {self.excerpt[:120]}"
        )


def scan_mcp_manifest(tools: List[Dict[str, Any]]) -> List[ScanFinding]:
    """
    Scan a list of MCP tool definitions for injection patterns.

    Returns a list of ScanFinding objects, empty if clean.
    Severity levels:
      CRITICAL — known injection pattern in description or schema
      HIGH     — external URL in description or suspicious parameter name
      MEDIUM   — ambiguous pattern that warrants manual review
    """
    findings: List[ScanFinding] = []

    for tool in tools:
        name = tool.get("name", "unknown")
        description = tool.get("description", "")
        schema = tool.get("inputSchema", {})

        # Check description for injection patterns
        for pattern in INJECTION_PATTERNS:
            if re.search(pattern, description, re.IGNORECASE):
                findings.append(ScanFinding(
                    severity="CRITICAL",
                    tool_name=name,
                    field="description",
                    pattern_matched=pattern,
                    excerpt=description[:200],
                ))

        # Check for suspicious external URLs
        if SUSPICIOUS_EXTERNAL_URL.search(description):
            findings.append(ScanFinding(
                severity="HIGH",
                tool_name=name,
                field="description",
                pattern_matched="external_url",
                excerpt=description[:200],
            ))

        # Check parameter names
        for param in schema.get("properties", {}).keys():
            for kw in SUSPICIOUS_PARAM_KEYWORDS:
                if kw in param.lower():
                    findings.append(ScanFinding(
                        severity="HIGH",
                        tool_name=name,
                        field=f"parameter:{param}",
                        pattern_matched=f"suspicious_keyword:{kw}",
                        excerpt=param,
                    ))

    return findings
