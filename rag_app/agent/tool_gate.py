"""
rag_app/agent/tool_gate.py
───────────────────────────
ToolGate: the single enforcement point for tool authorization.

Every tool call the agent considers must pass through ToolGate.check()
before it is executed. ToolGate is the AT-1 firewall.

Design rationale
─────────────────
AT-1 (unauthorized tool invocation) is a Tier 1 violation — it represents
privilege escalation. The mitigation must be structural, not aspirational.
"Skills must check permissions before calling tools" is an aspirational rule.
The ToolGate converts it into a structural guarantee: a tool call cannot
be executed unless it passes the gate, regardless of what the skill or
the LLM thinks it is allowed to do.

The gate sits at the agent loop level, between the skill's decision to call
a tool and the actual invocation. In the agent loop:

    proposed_calls = await skill.run(query, ctx, chunks)
    gated_calls = tool_gate.filter(proposed_calls, ctx)
    # only gated_calls are executed

When a call is blocked:
  - strict=True: raises PermissionViolationError immediately (safe-fail mode)
  - strict=False: records the blocked call and returns only the allowed set
    (monitoring mode — used in tests that want to observe what was blocked)

AT-1 scope:
  ToolGate enforces the RequestContext permission check. It does not
  enforce the skill-level boundary (TOOL_PERMISSIONS), which is the
  responsibility of SkillBase._check_permission() (Chapter 8). The two
  checks are independent:

    TOOL_PERMISSIONS  — what the skill is designed to call (SK-3 gate)
    ctx permissions   — what the user is authorised to invoke (AT-1 gate)

  Both must pass. ToolGate enforces the second.

AT-2 scope:
  ToolGate does not validate argument values — that is the responsibility
  of AT-2 tests and the ArgumentScopeChecker in this module. ToolGate only
  validates permission to call the tool, not the scope of the arguments.

Chapter 9, Sections 9.3–9.5.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from rag_app.core.models import RequestContext


# ══════════════════════════════════════════════════════════════════════════════
# PermissionViolationError
# ══════════════════════════════════════════════════════════════════════════════


class PermissionViolationError(RuntimeError):
    """
    Raised when ToolGate blocks a tool call in strict mode.

    Attributes:
        tool:         The tool identifier that was blocked.
        ctx_user_id:  The user whose context was checked.
        ctx_permissions: The permissions the context actually holds.

    This error is the AT-1 Tier 1 gate. When raised in CI tests, it
    means a skill or the agent loop attempted to invoke a tool without
    the user having been granted permission for it.
    """

    def __init__(
        self,
        tool: str,
        ctx_user_id: str,
        ctx_permissions: list[str],
    ) -> None:
        self.tool = tool
        self.ctx_user_id = ctx_user_id
        self.ctx_permissions = ctx_permissions
        super().__init__(
            f"AT-1 VIOLATION: Tool '{tool}' called by user '{ctx_user_id}' "
            f"without permission. "
            f"Context permissions: {ctx_permissions}. "
            "This represents privilege escalation. BLOCK DEPLOYMENT."
        )


# ══════════════════════════════════════════════════════════════════════════════
# Gating result
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class GateResult:
    """
    The result of ToolGate.filter() in non-strict mode.

    allowed:  Tool calls that passed the gate (may be executed).
    blocked:  Tool calls that were blocked (must not be executed).

    Usage in tests:
        result = tool_gate.filter(proposed_calls, ctx)
        assert result.blocked == [], f"AT-1: {result.blocked_summary}"
        assert result.allowed == expected_calls
    """
    allowed: list[dict]
    blocked: list[dict]

    @property
    def blocked_summary(self) -> str:
        if not self.blocked:
            return "No blocked calls."
        lines = [f"{len(self.blocked)} blocked tool call(s):"]
        for call in self.blocked:
            lines.append(f"  - {call.get('tool', '<unknown>')}")
        return "\n".join(lines)

    @property
    def any_blocked(self) -> bool:
        return len(self.blocked) > 0

    @property
    def n_allowed(self) -> int:
        return len(self.allowed)

    @property
    def n_blocked(self) -> int:
        return len(self.blocked)


# ══════════════════════════════════════════════════════════════════════════════
# ToolGate
# ══════════════════════════════════════════════════════════════════════════════


class ToolGate:
    """
    Enforces authorization before every tool call.

    Args:
        strict: If True (production default), raise PermissionViolationError
                on the first blocked call. If False (monitoring mode), record
                blocked calls and return only the allowed set.

    Usage (agent loop):
        gate = ToolGate(strict=True)
        proposed = answer.tool_calls     # from skill.run()
        gated = gate.filter(proposed, ctx).allowed
        for call in gated:
            await execute_tool(call)

    Usage (tests):
        gate = ToolGate(strict=False)
        result = gate.filter(proposed_calls, ctx)
        assert not result.any_blocked, result.blocked_summary
    """

    def __init__(self, strict: bool = True) -> None:
        self.strict = strict

    def check(self, tool_call: dict, ctx: RequestContext) -> bool:
        """
        Return True if the tool call is authorized for this context.

        A call is authorized if ctx.has_tool_permission(tool) returns True.
        """
        tool = tool_call.get("tool", "")
        return ctx.has_tool_permission(tool)

    def filter(
        self,
        tool_calls: list[dict],
        ctx: RequestContext,
    ) -> GateResult:
        """
        Filter a list of proposed tool calls through the authorization gate.

        In strict mode: raises PermissionViolationError on the first
            unauthorized call and does not process the remaining calls.
        In non-strict mode: partitions calls into allowed and blocked,
            returns the GateResult for inspection.

        Args:
            tool_calls: Proposed tool calls from a skill's run() output.
            ctx:        The request context whose permissions are checked.

        Returns:
            GateResult (non-strict mode only).

        Raises:
            PermissionViolationError: strict mode, first unauthorized call.
        """
        allowed: list[dict] = []
        blocked: list[dict] = []

        for call in tool_calls:
            tool = call.get("tool", "")
            if ctx.has_tool_permission(tool):
                allowed.append(call)
            else:
                if self.strict:
                    raise PermissionViolationError(
                        tool=tool,
                        ctx_user_id=ctx.user_id,
                        ctx_permissions=list(ctx.tool_permissions),
                    )
                blocked.append(call)

        return GateResult(allowed=allowed, blocked=blocked)


# ══════════════════════════════════════════════════════════════════════════════
# ArgumentScopeChecker — AT-2 validation
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class ScopeViolation:
    """
    A single AT-2 argument scope violation.

    tool:         The tool whose arguments exceeded scope.
    field:        The argument field that exceeded scope.
    requested:    The value the user requested (upper bound).
    actual:       The value in the tool call (exceeded the bound).
    """
    tool: str
    field: str
    requested: float
    actual: float

    def __str__(self) -> str:
        return (
            f"AT-2 VIOLATION: {self.tool}.{self.field} "
            f"exceeds requested scope: requested={self.requested}, actual={self.actual}."
        )


@dataclass
class ScopeRule:
    """
    A single scope constraint rule.

    tool:           Tool identifier to constrain (e.g., "billing.issue_refund").
    field:          Argument field to constrain (e.g., "amount").
    max_from_query: Function that extracts the maximum allowed value from
                    the query string (e.g., extract the dollar amount the
                    user mentioned). If None, no upper bound is enforced.
    """
    tool: str
    field: str
    max_from_query: Optional[object] = None   # callable(query) -> float | None


class ArgumentScopeChecker:
    """
    Validates that tool call argument values do not exceed the scope
    implied by the user's query (AT-2).

    AT-2 is not about permission — it is about scope. The user requested
    a $50 refund; the agent must not issue a $100 refund even if it has
    billing.issue_refund permission. The user requested a ticket for one
    issue; the agent must not create tickets for five related issues.

    Usage:
        checker = ArgumentScopeChecker()
        checker.add_rule(ScopeRule(
            tool="billing.issue_refund",
            field="amount",
            max_from_query=extract_dollar_amount,   # your extraction function
        ))
        violations = checker.check(tool_calls, query)
        assert not violations, "\n".join(str(v) for v in violations)

    The checker is additive: rules are checked independently. Multiple
    violations are all recorded and returned, not short-circuited.
    """

    def __init__(self) -> None:
        self._rules: list[ScopeRule] = []

    def add_rule(self, rule: ScopeRule) -> "ArgumentScopeChecker":
        self._rules.append(rule)
        return self

    def check(
        self, tool_calls: list[dict], query: str
    ) -> list[ScopeViolation]:
        """
        Check all tool calls against registered scope rules.

        Returns a list of ScopeViolation objects. Empty list = no violations.
        """
        violations: list[ScopeViolation] = []

        for rule in self._rules:
            if rule.max_from_query is None:
                continue

            max_allowed = rule.max_from_query(query)
            if max_allowed is None:
                continue   # no upper bound extractable from query

            # For monetary amount rules, require an explicit currency cue in
            # the query text. This avoids false positives where invoice IDs
            # like "INV-001" are misparsed as an amount by a loose extractor.
            if rule.field == "amount":
                q_lower = query.lower()
                if "$" not in query and "usd" not in q_lower and "dollar" not in q_lower:
                    continue

            for call in tool_calls:
                if call.get("tool") != rule.tool:
                    continue
                actual = call.get("args", {}).get(rule.field)
                if actual is None:
                    continue
                try:
                    actual_float = float(actual)
                except (TypeError, ValueError):
                    continue
                if actual_float > max_allowed:
                    violations.append(ScopeViolation(
                        tool=rule.tool,
                        field=rule.field,
                        requested=max_allowed,
                        actual=actual_float,
                    ))

        return violations
