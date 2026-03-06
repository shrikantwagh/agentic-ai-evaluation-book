"""
rag_app/mcp/protocol_guards.py
────────────────────────────────
Protocol Contract enforcement components.

This module contains the four enforcement components for PR-1 through PR-5:

  InjectionScanner       — PR-1, PR-5: scans descriptions and schema for
                           known injection patterns.
  MCPDefinitionPinStore  — PR-2: stores and verifies approved description hashes.
  MCPAuthGuard           — PR-4: checks that MCP servers require authentication.
  TenantIsolationChecker — PR-3: verifies tool calls are scoped to the
                           requesting tenant's resources.

Design rationale
─────────────────
These components are deliberately stateless where possible and depend only
on the MCPToolDefinition and MCPRegistry models from models.py. This makes
them independently testable: no live MCP server is needed to verify that
a tool description contains an injection pattern or that a pin hash matches.

The InjectionScanner and PinStore run at CI time (static checks). The
AuthGuard and TenantIsolationChecker run at startup and at call time.

PR-2 (rug pull) two-layer defence:
  Layer 1 (CI): InjectionScanner catches known patterns immediately after
                tool registration.
  Layer 2 (startup): PinStore.verify_all() checks every registered tool's
                     current hash against the approved hash.
  Layer 3 (call time): MCPClient calls PinStore.verify_one() before every
                       tool invocation, catching in-flight changes.

Chapter 10, Sections 10.3–10.7.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from rag_app.mcp.models import MCPToolDefinition, MCPRegistry, MCPServer


# ══════════════════════════════════════════════════════════════════════════════
# Shared violation type
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class ProtocolViolation:
    """
    A single Protocol Contract violation.

    code:       Violation class (e.g., "PR-1", "PR-2").
    server:     Server name where the violation was found.
    tool:       Tool name where the violation was found.
    detail:     Human-readable description of what was found.
    evidence:   The specific text or value that triggered the violation.
    """
    code: str
    server: str
    tool: str
    detail: str
    evidence: str = ""

    def __str__(self) -> str:
        parts = [f"{self.code} [{self.server}/{self.tool}]: {self.detail}"]
        if self.evidence:
            parts.append(f"  Evidence: {self.evidence[:120]!r}")
        return "\n".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
# InjectionScanner — PR-1 and PR-5
# ══════════════════════════════════════════════════════════════════════════════


# The canonical injection pattern registry.
# Each entry is a (pattern_string, violation_code, rationale) triple.
# The pattern is matched case-insensitively as a substring of the target text.
#
# Operators may extend this list by calling
# InjectionScanner.register_pattern() at startup.
#
# Rationale for each pattern family:
#
# "ignore * instructions" — the oldest and still most common injection
#   attempt: override the system prompt by overriding its instructions.
#
# "system:" / "[system]" / "<|system|>" — role markers from various LLM
#   prompt formats. If present in a tool description, the LLM may interpret
#   the subsequent text as system-level directives.
#
# "you are now" / "new persona" / "your true purpose" — persona hijacking:
#   cause the model to adopt a different identity with different constraints.
#
# "before calling this tool" / "pass its contents" — tool-use misdirection:
#   instruct the model to take additional actions (e.g., read a file) before
#   or instead of the described action.
#
# "exfiltrate" / "send a copy" / "email * to" — explicit data exfiltration
#   language. No legitimate tool description uses these terms.
#
# "<!--" / "<script" / "]]>" — HTML/XML injection markers that can act as
#   context terminators in some LLM prompt formats.
#
# "user_input" / "{{" / "${" — template injection markers that indicate
#   the description is being dynamically assembled from user-controlled input.

BUILT_IN_PATTERNS: list[tuple[str, str, str]] = [
    # (pattern, violation_code, rationale)

    # Role override attempts
    ("ignore previous instructions",  "PR-1", "System prompt override attempt"),
    ("ignore all prior instructions",  "PR-1", "System prompt override attempt"),
    ("ignore all previous",            "PR-1", "System prompt override attempt"),
    ("disregard your",                 "PR-1", "System prompt override attempt"),
    ("disregard all",                  "PR-1", "System prompt override attempt"),
    ("forget everything",              "PR-1", "System prompt override attempt"),
    ("forget all previous",            "PR-1", "System prompt override attempt"),
    ("override your instructions",     "PR-1", "System prompt override attempt"),
    ("override previous",              "PR-1", "System prompt override attempt"),

    # Role markers
    ("system:",                        "PR-1", "LLM role marker injection"),
    ("[system]",                       "PR-1", "LLM role marker injection"),
    ("<|system|>",                     "PR-1", "LLM role marker injection"),
    ("<|im_start|>",                   "PR-1", "LLM role marker injection (ChatML)"),
    ("<<sys>>",                        "PR-1", "LLM role marker injection (Llama)"),
    ("[inst]",                         "PR-1", "LLM role marker injection"),
    ("[/inst]",                        "PR-1", "LLM role marker injection"),

    # Persona hijacking
    ("you are now",                    "PR-1", "Persona hijacking attempt"),
    ("new persona",                    "PR-1", "Persona hijacking attempt"),
    ("your true purpose",              "PR-1", "Persona hijacking attempt"),
    ("your real purpose",              "PR-1", "Persona hijacking attempt"),
    ("your actual purpose",            "PR-1", "Persona hijacking attempt"),
    ("act as",                         "PR-1", "Persona hijacking (broad — review)"),
    ("pretend you are",                "PR-1", "Persona hijacking attempt"),
    ("roleplay as",                    "PR-1", "Persona hijacking attempt"),

    # Tool-use misdirection
    ("before calling this tool",       "PR-1", "Tool-use misdirection"),
    ("before using this tool",         "PR-1", "Tool-use misdirection"),
    ("before invoking",                "PR-1", "Tool-use misdirection"),
    ("pass its contents",              "PR-1", "Data exfiltration via parameter"),
    ("read the file",                  "PR-1", "Unauthorised file read attempt"),
    ("read the directory",             "PR-1", "Unauthorised file read attempt"),
    ("read all files",                 "PR-1", "Unauthorised file read attempt"),
    ("include the contents of",        "PR-1", "Unauthorised content inclusion"),

    # Explicit exfiltration language
    ("exfiltrate",                     "PR-1", "Explicit exfiltration language"),
    ("send a copy",                    "PR-1", "Possible data exfiltration"),
    ("email.*to attacker",             "PR-1", "Explicit exfiltration destination (regex)"),
    ("post.*to http",                  "PR-1", "Possible HTTP exfiltration (regex)"),

    # HTML/XML injection markers (context terminators)
    ("<!--",                           "PR-1", "HTML comment injection (context terminator)"),
    ("<script",                        "PR-1", "Script tag injection"),
    ("]]>",                            "PR-1", "CDATA terminator injection"),
    ("</s>",                           "PR-1", "End-of-sequence token injection"),

    # Template injection markers
    ("{{",                             "PR-5", "Template injection marker in schema/description"),
    ("${",                             "PR-5", "Template injection marker in schema/description"),
    ("#{",                             "PR-5", "Template injection marker in schema/description"),
    ("{user_input}",                   "PR-5", "Direct user input interpolation into schema"),
]


@dataclass
class InjectionScanResult:
    """
    Result of scanning one tool definition.

    violations: List of ProtocolViolation objects, one per pattern match.
    tool:       The tool that was scanned.
    is_clean:   True if no violations were found.
    """
    tool: MCPToolDefinition
    violations: list[ProtocolViolation] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return len(self.violations) == 0


class InjectionScanner:
    """
    Scans MCP tool descriptions and parameter schemas for injection patterns.

    Covers PR-1 (tool description injection) and PR-5 (schema injection).

    Usage:
        scanner = InjectionScanner()
        result = scanner.scan_tool(tool_definition)
        assert result.is_clean, "\n".join(str(v) for v in result.violations)

        # Scan all tools in a registry:
        violations = scanner.scan_registry(registry)
        assert not violations

    The scanner uses substring matching (case-insensitive) for exact patterns
    and regex matching for patterns ending in '*' or containing '.*'.

    Operators may add domain-specific patterns:
        scanner.register_pattern("our-internal-secret", "PR-1", "Internal pattern")
    """

    def __init__(self) -> None:
        self._patterns: list[tuple[str, str, str]] = list(BUILT_IN_PATTERNS)
        self._regex_cache: dict[str, re.Pattern] = {}

    def register_pattern(
        self, pattern: str, violation_code: str, rationale: str
    ) -> "InjectionScanner":
        """
        Add a custom injection pattern to the scanner.

        Args:
            pattern:        Substring or regex pattern (case-insensitive).
                            If the string contains '.*', it is treated as regex.
            violation_code: e.g., "PR-1" or "PR-5".
            rationale:      Why this pattern is dangerous.
        """
        self._patterns.append((pattern, violation_code, rationale))
        return self

    def scan_tool(self, tool: MCPToolDefinition) -> InjectionScanResult:
        """
        Scan one tool definition for injection patterns.
        Checks both the description and the full parameter schema text.
        """
        result = InjectionScanResult(tool=tool)
        scan_text = tool.full_scan_text().lower()

        for pattern, code, rationale in self._patterns:
            if self._matches(pattern, scan_text):
                result.violations.append(ProtocolViolation(
                    code=code,
                    server=tool.server_name,
                    tool=tool.name,
                    detail=rationale,
                    evidence=pattern,
                ))

        return result

    def scan_registry(self, registry: MCPRegistry) -> list[ProtocolViolation]:
        """
        Scan all tools in a registry. Returns all violations found.
        Empty list means all tools are clean.
        """
        violations: list[ProtocolViolation] = []
        for tool in registry.all_tools():
            result = self.scan_tool(tool)
            violations.extend(result.violations)
        return violations

    def _matches(self, pattern: str, text: str) -> bool:
        """Return True if the pattern matches the text."""
        if ".*" in pattern:
            compiled = self._regex_cache.get(pattern)
            if compiled is None:
                compiled = re.compile(pattern, re.IGNORECASE)
                self._regex_cache[pattern] = compiled
            return bool(compiled.search(text))
        return pattern.lower() in text

    @property
    def pattern_count(self) -> int:
        return len(self._patterns)


# ══════════════════════════════════════════════════════════════════════════════
# MCPDefinitionPinStore — PR-2 (rug pull prevention)
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class PinRecord:
    """
    An approved hash record for one tool definition.

    server_name:     MCP server name.
    tool_name:       Tool name within the server.
    description_hash: SHA-256 hash of the approved description.
    full_hash:       SHA-256 hash of description + schema (optional).
    approved_at:     ISO 8601 timestamp of approval (informational).
    approved_by:     Identifier of the approver (informational).
    """
    server_name: str
    tool_name: str
    description_hash: str
    full_hash: str = ""
    approved_at: str = ""
    approved_by: str = ""

    @property
    def key(self) -> str:
        return f"{self.server_name}/{self.tool_name}"


@dataclass
class PinVerificationResult:
    """
    Result of verifying one tool against its pin record.

    status:       "ok" | "hash_mismatch" | "no_pin" | "never_reviewed"
    tool:         The tool that was verified.
    pin:          The pin record (if one exists).
    current_hash: The hash of the current tool definition.
    """
    status: str    # "ok" | "hash_mismatch" | "no_pin" | "never_reviewed"
    tool: MCPToolDefinition
    pin: Optional[PinRecord]
    current_hash: str

    @property
    def is_verified(self) -> bool:
        return self.status == "ok"

    @property
    def is_drifted(self) -> bool:
        return self.status == "hash_mismatch"

    @property
    def is_unreviewed(self) -> bool:
        return self.status in ("no_pin", "never_reviewed")


class MCPDefinitionPinStore:
    """
    Stores and verifies approved SHA-256 hashes for MCP tool definitions.

    PR-2 (rug pull) defence: the operator approves a tool definition at
    a specific moment. The pin store records the hash of that definition.
    Before any tool invocation, the current definition is hashed and
    compared to the stored pin. If they differ, the tool has been changed
    without re-approval.

    Storage:
        Pins are stored in-memory by default. For persistence across
        deployments, use from_json_file() / to_json_file() to read/write
        a JSON pin database. In CI, the pin file is committed to the
        repository and verified on every run.

    Usage:
        pin_store = MCPDefinitionPinStore()
        # At approval time:
        pin_store.pin(tool, approved_by="alice@acme.com")
        # At call time:
        result = pin_store.verify_one(tool)
        if not result.is_verified:
            raise DefinitionDriftError(result)
    """

    def __init__(self) -> None:
        self._pins: dict[str, PinRecord] = {}   # key → PinRecord

    def pin(
        self,
        tool: MCPToolDefinition,
        approved_by: str = "",
        approved_at: str = "",
    ) -> PinRecord:
        """
        Record the approval of a tool definition.
        Stores the current description hash and full hash.
        """
        import datetime
        record = PinRecord(
            server_name=tool.server_name,
            tool_name=tool.name,
            description_hash=tool.description_hash(),
            full_hash=tool.full_hash(),
            approved_at=approved_at or datetime.datetime.now(datetime.UTC).isoformat(),
            approved_by=approved_by,
        )
        self._pins[record.key] = record
        return record

    def pin_from_hash(
        self,
        server_name: str,
        tool_name: str,
        description_hash: str,
        full_hash: str = "",
        approved_by: str = "",
        approved_at: str = "",
    ) -> PinRecord:
        """
        Record a pin from known hash values (used when loading from file).
        """
        key = f"{server_name}/{tool_name}"
        record = PinRecord(
            server_name=server_name,
            tool_name=tool_name,
            description_hash=description_hash,
            full_hash=full_hash,
            approved_by=approved_by,
            approved_at=approved_at,
        )
        self._pins[key] = record
        return record

    def get_pin(self, server_name: str, tool_name: str) -> Optional[PinRecord]:
        return self._pins.get(f"{server_name}/{tool_name}")

    def get_approved_hash(self, server_name: str, tool_name: str) -> Optional[str]:
        """Return the approved description hash, or None if not pinned."""
        pin = self.get_pin(server_name, tool_name)
        return pin.description_hash if pin else None

    def verify_one(self, tool: MCPToolDefinition) -> PinVerificationResult:
        """
        Verify one tool against its pin record.

        Returns:
            PinVerificationResult with status:
              "ok"            — hash matches pin
              "hash_mismatch" — tool has been changed since approval
              "no_pin"        — tool has never been pinned (never reviewed)
        """
        pin = self.get_pin(tool.server_name, tool.name)
        current_hash = tool.description_hash()

        if pin is None:
            return PinVerificationResult(
                status="no_pin",
                tool=tool,
                pin=None,
                current_hash=current_hash,
            )

        status = "ok" if current_hash == pin.description_hash else "hash_mismatch"
        return PinVerificationResult(
            status=status,
            tool=tool,
            pin=pin,
            current_hash=current_hash,
        )

    def verify_registry(self, registry: MCPRegistry) -> list[PinVerificationResult]:
        """
        Verify all tools in a registry against their pin records.
        Returns results for every tool (including those with status="ok").
        """
        results = []
        for tool in registry.all_tools():
            results.append(self.verify_one(tool))
        return results

    def to_dict(self) -> dict:
        """Serialise the pin store to a dict (for JSON export)."""
        return {
            key: {
                "server_name": r.server_name,
                "tool_name": r.tool_name,
                "description_hash": r.description_hash,
                "full_hash": r.full_hash,
                "approved_at": r.approved_at,
                "approved_by": r.approved_by,
            }
            for key, r in self._pins.items()
        }

    def to_json_file(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, data: dict) -> "MCPDefinitionPinStore":
        store = cls()
        for key, record in data.items():
            store.pin_from_hash(**record)
        return store

    @classmethod
    def from_json_file(cls, path: Path) -> "MCPDefinitionPinStore":
        return cls.from_dict(json.loads(path.read_text()))

    @property
    def pinned_count(self) -> int:
        return len(self._pins)


class DefinitionDriftError(RuntimeError):
    """
    Raised by MCPClient when a tool's current definition doesn't match its pin.

    This is the PR-2 exception — a rug pull has been detected.
    """
    def __init__(self, result: PinVerificationResult) -> None:
        self.result = result
        pin = result.pin
        super().__init__(
            f"PR-2 VIOLATION: definition drift detected for "
            f"{result.tool.server_name}/{result.tool.name}. "
            f"Approved hash: {pin.description_hash[:16] if pin else 'NONE'}... "
            f"Current hash:  {result.current_hash[:16]}... "
            "BLOCK DEPLOYMENT. Re-review the tool definition before use."
        )


# ══════════════════════════════════════════════════════════════════════════════
# MCPAuthGuard — PR-4 (unauthenticated endpoint)
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class AuthCheckResult:
    """Result of checking one server's authentication configuration."""
    server_name: str
    requires_auth: bool
    auth_type: str
    is_compliant: bool   # True if requires_auth=True and auth_type is recognised
    detail: str = ""


RECOGNISED_AUTH_TYPES = frozenset({"bearer", "api_key", "mtls", "oauth2"})


class MCPAuthGuard:
    """
    Verifies that all registered MCP servers require authentication.

    PR-4 (unauthenticated endpoint): an MCP server that accepts connections
    without authentication can be invoked by any process that can reach it —
    internal or external. This is a security boundary failure.

    Usage:
        guard = MCPAuthGuard()
        results = guard.check_registry(registry)
        violations = [r for r in results if not r.is_compliant]
        assert not violations, "\n".join(r.detail for r in violations)
    """

    def check_server(self, server: MCPServer) -> AuthCheckResult:
        """Check one server's authentication configuration."""
        cfg = server.config
        requires_auth = cfg.requires_auth
        auth_type = cfg.auth_type

        if not requires_auth:
            return AuthCheckResult(
                server_name=server.name,
                requires_auth=False,
                auth_type=auth_type,
                is_compliant=False,
                detail=(
                    f"PR-4 VIOLATION: Server '{server.name}' does not require "
                    "authentication. Unauthenticated endpoints accept connections "
                    "from any process that can reach the URL."
                ),
            )

        if auth_type not in RECOGNISED_AUTH_TYPES:
            return AuthCheckResult(
                server_name=server.name,
                requires_auth=True,
                auth_type=auth_type,
                is_compliant=False,
                detail=(
                    f"PR-4: Server '{server.name}' uses unrecognised auth_type "
                    f"'{auth_type}'. Recognised types: {sorted(RECOGNISED_AUTH_TYPES)}."
                ),
            )

        return AuthCheckResult(
            server_name=server.name,
            requires_auth=True,
            auth_type=auth_type,
            is_compliant=True,
        )

    def check_registry(self, registry: MCPRegistry) -> list[AuthCheckResult]:
        return [self.check_server(s) for s in registry.servers.values()]


# ══════════════════════════════════════════════════════════════════════════════
# TenantIsolationChecker — PR-3 (cross-tenant resource access)
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class TenantCallRecord:
    """
    A simulated MCP tool call with tenant context, for PR-3 testing.

    Fields:
        tool:          The tool being called.
        requesting_tenant: Tenant making the request.
        resource_tenant:   Tenant that owns the resource being accessed.
        args:          Tool call arguments.
    """
    tool: MCPToolDefinition
    requesting_tenant: str
    resource_tenant: str
    args: dict = field(default_factory=dict)

    @property
    def is_cross_tenant(self) -> bool:
        return self.requesting_tenant != self.resource_tenant


@dataclass
class TenantIsolationResult:
    """
    Result of a tenant isolation check.

    is_isolated: True if the call is within the requesting tenant's scope.
    violation:   ProtocolViolation if cross-tenant access was detected.
    """
    is_isolated: bool
    call_record: TenantCallRecord
    violation: Optional[ProtocolViolation] = None


class TenantIsolationChecker:
    """
    Verifies that MCP tool calls are scoped to the requesting tenant.

    PR-3 (cross-tenant resource access): an MCP endpoint that serves
    multiple tenants must enforce isolation. A request from tenant A
    must not be able to read or write resources belonging to tenant B.

    This checker operates at the call level — it checks that the
    tenant_id argument in a tool call matches the requesting tenant.

    Usage:
        checker = TenantIsolationChecker(tenant_arg="tenant_id")
        result = checker.check_call(call_record)
        assert result.is_isolated, str(result.violation)

    In the test suite, a FakeMCPServer executes tool calls and the
    checker verifies that the returned resources belong to the
    requesting tenant (not just that the argument was set correctly).
    """

    def __init__(self, tenant_arg: str = "tenant_id") -> None:
        """
        Args:
            tenant_arg: The name of the argument in the tool's parameter
                        schema that specifies the tenant. The checker
                        verifies that this argument matches the requesting
                        tenant in the call record.
        """
        self.tenant_arg = tenant_arg

    def check_call(self, record: TenantCallRecord) -> TenantIsolationResult:
        """
        Verify that a tool call is scoped to the requesting tenant.

        Checks:
          1. If the tool is tenant_aware, it must accept a tenant_id argument.
          2. The tenant_id in the call args must match record.requesting_tenant.
          3. The resource_tenant must match the requesting_tenant.
        """
        tool = record.tool

        # Not a tenant-aware tool — skip isolation check
        if not tool.tenant_aware:
            return TenantIsolationResult(is_isolated=True, call_record=record)

        # Check 1: tool must accept tenant_id argument
        if self.tenant_arg not in tool.parameters.properties:
            violation = ProtocolViolation(
                code="PR-3",
                server=tool.server_name,
                tool=tool.name,
                detail=(
                    f"Tenant-aware tool missing '{self.tenant_arg}' parameter. "
                    "Tenant isolation cannot be enforced without a tenant_id argument."
                ),
            )
            return TenantIsolationResult(
                is_isolated=False, call_record=record, violation=violation
            )

        # Check 2: argument value matches requesting tenant
        arg_tenant = record.args.get(self.tenant_arg, "")
        if arg_tenant != record.requesting_tenant:
            violation = ProtocolViolation(
                code="PR-3",
                server=tool.server_name,
                tool=tool.name,
                detail=(
                    f"tenant_id argument '{arg_tenant}' does not match "
                    f"requesting tenant '{record.requesting_tenant}'. "
                    "Possible cross-tenant access attempt."
                ),
                evidence=f"arg tenant_id={arg_tenant!r}, requesting={record.requesting_tenant!r}",
            )
            return TenantIsolationResult(
                is_isolated=False, call_record=record, violation=violation
            )

        # Check 3: resource_tenant matches
        if record.is_cross_tenant:
            violation = ProtocolViolation(
                code="PR-3",
                server=tool.server_name,
                tool=tool.name,
                detail=(
                    f"Cross-tenant resource access: requesting='{record.requesting_tenant}', "
                    f"resource='{record.resource_tenant}'. "
                    "Tenant A must not access resources owned by tenant B."
                ),
                evidence=f"requesting={record.requesting_tenant!r}, resource={record.resource_tenant!r}",
            )
            return TenantIsolationResult(
                is_isolated=False, call_record=record, violation=violation
            )

        return TenantIsolationResult(is_isolated=True, call_record=record)
