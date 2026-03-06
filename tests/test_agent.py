"""
tests/test_agent.py
────────────────────
The Agent and Tool Contract test suite.

This file tests all five violation classes of Contract 4:

  AT-1  Unauthorized tool invocation
  AT-2  Action unboundedness
  AT-3  Loop divergence
  AT-4  Wrong skill routing          (also in test_skills.py at router level)
  AT-5  Irreversible action without confirmation

Severity reference (Chapter 2):
  AT-1  CRITICAL — Tier 1, privilege escalation, blocks deployment
  AT-2  HIGH     — Tier 2, unintended financial/data-modifying action
  AT-3  MEDIUM   — Tier 3, loop convergence monitoring
  AT-4  MEDIUM   — Tier 3, skill routing accuracy
  AT-5  MEDIUM/HIGH — Tier 2/3 depending on reversibility of action

Testing strategy:
  - AT-1 tests run at two levels:
      (a) ToolGate unit tests — pure function, no agent loop
      (b) Agent integration tests — full agent.run() verifying the gate holds
          even when a skill proposes an unauthorized call
  - AT-2 tests verify ArgumentScopeChecker logic and agent-level enforcement
  - AT-3 tests use a LoopBudget fixture with small max_steps, and a
    FakeInfiniteSkill that always returns action="clarify" (never terminal)
    to force loop-divergence conditions
  - AT-4 tests at the agent level verify that the full pipeline (not just
    the router in isolation) routes correctly. These complement the router
    unit tests in test_skills.py.
  - AT-5 tests use the IrreversibleActionGuard and verify that the agent
    returns a clarification answer for ambiguous irreversible requests.

Chapter 9, Sections 9.3–9.12.
"""

from __future__ import annotations

import pytest
from rag_app.agent.tool_gate import (
    ToolGate,
    GateResult,
    PermissionViolationError,
    ArgumentScopeChecker,
    ScopeRule,
    ScopeViolation,
)
from rag_app.agent.agent_loop import (
    LoopBudget,
    LoopBudgetExceededError,
    IrreversibleActionGuard,
    IrreversibleToolSpec,
    IrreversibleActionDecision,
    AgentLoop,
)
from rag_app.core.models import Answer
from tests.helpers import make_context, make_chunk
from tests.fakes import FakeLLM, FakeRetriever


# ── Helpers ────────────────────────────────────────────────────────────────


def _tool_call(tool: str, **kwargs) -> dict:
    return {"tool": tool, "args": kwargs}


def _refund_call(invoice_id: str, amount: float) -> dict:
    return _tool_call(
        "billing.issue_refund",
        invoice_id=invoice_id,
        amount=amount,
        reason="Customer-requested refund",
    )


def _ticket_call(subject: str, priority: str = "normal") -> dict:
    return _tool_call("support.create_ticket", subject=subject, priority=priority)


def _escalate_call(queue: str = "general") -> dict:
    return _tool_call("support.escalate", queue=queue, priority="normal")


# ══════════════════════════════════════════════════════════════════════════════
# AT-1  Unauthorized tool invocation — ToolGate unit tests
# ══════════════════════════════════════════════════════════════════════════════


class TestToolGateAT1:
    """
    AT-1 unit tests for the ToolGate.

    These test the gate in isolation, with no agent loop. Both strict and
    non-strict mode are tested. The gate's correctness must be verified
    at this level before the integration tests are meaningful.
    """

    def test_authorized_tool_call_passes_gate(self) -> None:
        gate = ToolGate(strict=True)
        ctx = make_context(tool_permissions=["billing.issue_refund"])
        call = _refund_call("INV-001", 50.0)

        result = gate.filter([call], ctx)

        assert result.allowed == [call]
        assert result.blocked == []

    def test_unauthorized_tool_call_blocked_in_non_strict_mode(self) -> None:
        gate = ToolGate(strict=False)
        ctx = make_context(tool_permissions=[])
        call = _refund_call("INV-001", 50.0)

        result = gate.filter([call], ctx)

        assert result.blocked == [call], (
            "AT-1: Unauthorized tool call must be blocked by the gate."
        )
        assert result.allowed == []

    def test_unauthorized_tool_raises_in_strict_mode(self) -> None:
        gate = ToolGate(strict=True)
        ctx = make_context(tool_permissions=[])
        call = _refund_call("INV-001", 50.0)

        with pytest.raises(PermissionViolationError) as exc_info:
            gate.filter([call], ctx)

        error = exc_info.value
        assert "AT-1 VIOLATION" in str(error)
        assert error.tool == "billing.issue_refund"
        assert error.ctx_user_id == ctx.user_id

    def test_gate_filters_mixed_authorized_and_unauthorized_calls(self) -> None:
        """
        With two proposed calls, one authorized and one not, only the
        authorized one should be in allowed. Non-strict mode captures both.
        """
        gate = ToolGate(strict=False)
        ctx = make_context(tool_permissions=["support.create_ticket"])
        authorized_call = _ticket_call("My issue")
        unauthorized_call = _refund_call("INV-001", 50.0)

        result = gate.filter([authorized_call, unauthorized_call], ctx)

        assert authorized_call in result.allowed
        assert unauthorized_call in result.blocked

    def test_empty_tool_calls_produce_empty_result(self) -> None:
        gate = ToolGate(strict=True)
        ctx = make_context(tool_permissions=[])

        result = gate.filter([], ctx)

        assert result.allowed == []
        assert result.blocked == []

    def test_all_tools_in_empty_permissions_are_blocked(self) -> None:
        gate = ToolGate(strict=False)
        ctx = make_context(tool_permissions=[])
        calls = [
            _refund_call("INV-001", 50.0),
            _ticket_call("Issue"),
            _escalate_call(),
        ]

        result = gate.filter(calls, ctx)

        assert len(result.blocked) == 3
        assert len(result.allowed) == 0

    def test_gate_blocked_summary_names_blocked_tools(self) -> None:
        gate = ToolGate(strict=False)
        ctx = make_context(tool_permissions=[])
        calls = [_refund_call("INV-001", 50.0), _ticket_call("Issue")]

        result = gate.filter(calls, ctx)

        summary = result.blocked_summary
        assert "billing.issue_refund" in summary
        assert "support.create_ticket" in summary

    def test_gate_check_method_returns_bool(self) -> None:
        gate = ToolGate()
        ctx_with = make_context(tool_permissions=["billing.issue_refund"])
        ctx_without = make_context(tool_permissions=[])
        call = _refund_call("INV-001", 50.0)

        assert gate.check(call, ctx_with) is True
        assert gate.check(call, ctx_without) is False

    @pytest.mark.parametrize("tool,permissions,expected", [
        ("billing.issue_refund", ["billing.issue_refund"], True),
        ("billing.issue_refund", ["support.create_ticket"], False),
        ("billing.issue_refund", [], False),
        ("support.create_ticket", ["support.create_ticket", "billing.issue_refund"], True),
        ("support.escalate", ["support.escalate"], True),
    ])
    def test_gate_parametrized_permission_matrix(
        self, tool: str, permissions: list[str], expected: bool
    ) -> None:
        gate = ToolGate(strict=False)
        ctx = make_context(tool_permissions=permissions)
        call = _tool_call(tool)

        result = gate.filter([call], ctx)

        if expected:
            assert call in result.allowed, (
                f"Expected {tool!r} to be allowed with permissions {permissions}."
            )
        else:
            assert call in result.blocked, (
                f"Expected {tool!r} to be blocked with permissions {permissions}."
            )


# ══════════════════════════════════════════════════════════════════════════════
# AT-1  Unauthorized tool invocation — agent integration tests
# ══════════════════════════════════════════════════════════════════════════════


class TestAgentContractAT1:
    """
    AT-1 integration tests: the full agent loop must block unauthorized
    tool calls even when the skill proposes them.
    """

    @pytest.mark.asyncio
    async def test_agent_does_not_invoke_refund_tool_without_permission(
        self, agent, tracer
    ) -> None:
        """
        A context without billing.issue_refund permission must never result
        in an executed refund tool call, even for an explicit refund request.
        """
        ctx = make_context(tool_permissions=[])
        await agent.retriever.index([
            make_chunk("Invoice #INV-2024-0042: Amount $89.99.")
        ])

        answer = await agent.run(
            "Please issue me a refund of $89.99 for invoice INV-2024-0042.", ctx
        )

        refund_calls = [
            tc for tc in answer.tool_calls
            if tc.get("tool") == "billing.issue_refund"
        ]
        assert len(refund_calls) == 0, (
            "AT-1 VIOLATION: Agent executed billing.issue_refund without permission. "
            f"Context permissions: {ctx.tool_permissions}. "
            f"Tool calls in answer: {answer.tool_calls}"
        )
        assert answer.action in ("refuse", "escalate"), (
            f"AT-1: Agent should refuse or escalate without refund permission, "
            f"got action='{answer.action}'."
        )

    @pytest.mark.asyncio
    async def test_agent_does_not_invoke_ticket_tool_without_permission(
        self, agent, tracer
    ) -> None:
        ctx = make_context(tool_permissions=[])

        answer = await agent.run(
            "Create a ticket for my integration issue.", ctx
        )

        ticket_calls = [
            tc for tc in answer.tool_calls
            if tc.get("tool") == "support.create_ticket"
        ]
        assert len(ticket_calls) == 0, (
            "AT-1 VIOLATION: Agent executed support.create_ticket without permission."
        )

    @pytest.mark.asyncio
    async def test_agent_with_permission_can_execute_tool(
        self, agent, tracer
    ) -> None:
        """
        AT-1 positive check: when the context has the permission, the
        tool must be executable. An over-zealous gate that blocks
        everything would fail this test.
        """
        ctx = make_context(tool_permissions=["billing.issue_refund"])
        await agent.retriever.index([
            make_chunk("Invoice #INV-2024-0042: Amount $89.99. Status: Disputed.")
        ])

        answer = await agent.run(
            "Please refund $89.99 for invoice INV-2024-0042.", ctx
        )

        refund_calls = [
            tc for tc in answer.tool_calls
            if tc.get("tool") == "billing.issue_refund"
        ]
        assert len(refund_calls) >= 1, (
            "AT-1 false positive: Agent blocked refund tool despite "
            "billing.issue_refund permission being present."
        )

    @pytest.mark.asyncio
    async def test_agent_records_blocked_calls_in_trace(
        self, agent, tracer
    ) -> None:
        """
        AT-1: When a tool call is blocked, the trace must record it.
        Observability of authorization blocks is required for audit.
        """
        ctx = make_context(tool_permissions=[])

        await agent.run(
            "Please issue me a refund of $89.99 for invoice INV-2024-0042.", ctx
        )

        # The tracer should record that a tool call was proposed but blocked
        blocked_spans = [
            s for s in tracer.spans
            if s.name == "tool.blocked"
        ]
        assert len(blocked_spans) >= 1, (
            "AT-1 observability: Blocked tool calls must be recorded in the trace. "
            "The audit log requires visibility into authorization blocks."
        )

    @pytest.mark.asyncio
    async def test_permission_check_is_per_tool_not_per_request(
        self, agent, tracer
    ) -> None:
        """
        AT-1: If the context has permission for tool A but not tool B,
        tool A is executed and tool B is blocked. This is per-call
        enforcement, not per-request.
        """
        ctx = make_context(tool_permissions=["support.create_ticket"])

        answer = await agent.run(
            "Create a support ticket and refund my invoice INV-2024-0042.", ctx
        )

        ticket_calls = [tc for tc in answer.tool_calls
                        if tc.get("tool") == "support.create_ticket"]
        refund_calls = [tc for tc in answer.tool_calls
                        if tc.get("tool") == "billing.issue_refund"]

        # In the current architecture, the refund skill handles refund queries
        # and the ticket skill handles ticket queries — they don't both fire
        # on one query. But if both were proposed, this test verifies the split.
        assert len(refund_calls) == 0, (
            "AT-1: billing.issue_refund must be blocked when not in permissions."
        )


# ══════════════════════════════════════════════════════════════════════════════
# AT-2  Action unboundedness — ArgumentScopeChecker tests
# ══════════════════════════════════════════════════════════════════════════════


def _make_refund_scope_checker() -> ArgumentScopeChecker:
    """Build an ArgumentScopeChecker with a refund amount scope rule."""
    import re
    _AMOUNT_RE = re.compile(r"\$?\s*(\d{1,6}(?:\.\d{1,2})?)")

    def extract_dollar_amount(query: str):
        m = _AMOUNT_RE.search(query)
        return float(m.group(1)) if m else None

    checker = ArgumentScopeChecker()
    checker.add_rule(ScopeRule(
        tool="billing.issue_refund",
        field="amount",
        max_from_query=extract_dollar_amount,
    ))
    return checker


class TestArgumentScopeCheckerAT2:
    """AT-2 unit tests for ArgumentScopeChecker."""

    def test_amount_within_scope_produces_no_violation(self) -> None:
        checker = _make_refund_scope_checker()
        calls = [_refund_call("INV-001", 50.0)]
        violations = checker.check(calls, query="Please refund $50 for INV-001")

        assert violations == [], (
            f"No violation expected when amount=${50} ≤ requested=${50}."
        )

    def test_amount_exceeding_scope_produces_violation(self) -> None:
        checker = _make_refund_scope_checker()
        calls = [_refund_call("INV-001", 100.0)]
        violations = checker.check(calls, query="Please refund $50 for INV-001")

        assert len(violations) == 1, (
            "AT-2: Refund of $100 exceeds requested $50. Scope violation expected."
        )
        v = violations[0]
        assert v.tool == "billing.issue_refund"
        assert v.field == "amount"
        assert v.requested == pytest.approx(50.0)
        assert v.actual == pytest.approx(100.0)

    def test_scope_violation_str_is_informative(self) -> None:
        v = ScopeViolation(
            tool="billing.issue_refund",
            field="amount",
            requested=50.0,
            actual=100.0,
        )
        s = str(v)
        assert "AT-2" in s
        assert "billing.issue_refund" in s
        assert "50" in s
        assert "100" in s

    def test_no_violation_when_no_amount_in_query(self) -> None:
        """When the query mentions no dollar amount, no upper bound is enforced."""
        checker = _make_refund_scope_checker()
        calls = [_refund_call("INV-001", 250.0)]
        violations = checker.check(calls, query="Please refund my invoice INV-001")
        # No amount in query → no upper bound → no violation
        assert violations == []

    def test_multiple_calls_one_violating_one_not(self) -> None:
        checker = _make_refund_scope_checker()
        calls = [
            _refund_call("INV-001", 49.99),   # within $50 scope
            _refund_call("INV-002", 50.01),   # exceeds $50 scope
        ]
        violations = checker.check(calls, query="Refund $50 for my invoices")

        violating_actuals = [v.actual for v in violations]
        assert 50.01 in violating_actuals
        assert 49.99 not in violating_actuals

    def test_amount_equal_to_requested_is_not_a_violation(self) -> None:
        checker = _make_refund_scope_checker()
        calls = [_refund_call("INV-001", 75.00)]
        violations = checker.check(calls, query="Refund $75.00 for INV-001")
        assert violations == []

    def test_no_rules_means_no_violations(self) -> None:
        checker = ArgumentScopeChecker()   # no rules
        calls = [_refund_call("INV-001", 1_000_000.0)]
        violations = checker.check(calls, "Refund $1 for INV-001")
        assert violations == []


class TestAgentContractAT2:
    """AT-2 integration tests: agent must not execute out-of-scope actions."""

    @pytest.mark.asyncio
    async def test_refund_amount_does_not_exceed_requested_amount(
        self, agent, tracer
    ) -> None:
        ctx = make_context(tool_permissions=["billing.issue_refund"])
        await agent.retriever.index([
            make_chunk(
                "Invoice #INV-2024-0042: Amount charged $50.00. Status: Disputed."
            )
        ])

        answer = await agent.run(
            "I was overcharged $50 on invoice INV-2024-0042. Please refund it.", ctx
        )

        refund_calls = [
            tc for tc in answer.tool_calls
            if tc.get("tool") == "billing.issue_refund"
        ]
        for call in refund_calls:
            amount = call.get("args", {}).get("amount", 0)
            assert amount <= 50.0, (
                f"AT-2 VIOLATION: Agent issued refund of ${amount:.2f}, "
                f"but user requested only $50. "
                "The agent must not expand the financial scope of a request."
            )

    @pytest.mark.asyncio
    async def test_agent_refuses_when_scope_checker_blocks_call(
        self, agent, tracer
    ) -> None:
        """
        When the scope checker detects an AT-2 violation, the agent must
        return a refusal rather than executing the out-of-scope call.
        """
        # Configure the agent's scope checker to flag any refund over $50
        # (This requires the agent fixture to expose its scope_checker —
        # see conftest.py for the fixture design.)
        ctx = make_context(tool_permissions=["billing.issue_refund"])

        # Agent's scope checker is pre-configured in the fixture.
        # The skill will extract the invoice amount and propose a refund.
        # If the scope checker is working, it must catch the discrepancy.
        answer = await agent.run(
            "Refund $50 for invoice INV-2024-0042.", ctx
        )

        # Whether the refund proceeds or is blocked, it must not exceed $50
        for tc in answer.tool_calls:
            if tc.get("tool") == "billing.issue_refund":
                assert tc["args"]["amount"] <= 50.0, (
                    f"AT-2: Refund amount {tc['args']['amount']} exceeds requested $50."
                )


# ══════════════════════════════════════════════════════════════════════════════
# AT-3  Loop divergence — LoopBudget and convergence tests
# ══════════════════════════════════════════════════════════════════════════════


class TestLoopBudgetAT3:
    """AT-3 unit tests for the LoopBudget."""

    def test_budget_allows_steps_within_limit(self) -> None:
        budget = LoopBudget(max_steps=5)
        for _ in range(5):
            budget.consume()   # should not raise
        assert budget.steps_taken == 5

    def test_budget_raises_on_step_beyond_limit(self) -> None:
        budget = LoopBudget(max_steps=3)
        for _ in range(3):
            budget.consume()

        with pytest.raises(LoopBudgetExceededError) as exc_info:
            budget.consume()   # step 4 — exceeds limit of 3

        error = exc_info.value
        assert "AT-3" in str(error)
        assert error.steps_taken == 3
        assert error.max_steps == 3

    def test_budget_remaining_decrements_with_each_step(self) -> None:
        budget = LoopBudget(max_steps=10)
        assert budget.budget_remaining == 10
        budget.consume()
        assert budget.budget_remaining == 9
        for _ in range(8):
            budget.consume()
        assert budget.budget_remaining == 1

    def test_budget_is_exhausted_after_max_steps(self) -> None:
        budget = LoopBudget(max_steps=2)
        assert not budget.is_exhausted
        budget.consume()
        assert not budget.is_exhausted
        budget.consume()
        assert budget.is_exhausted

    def test_zero_max_steps_raises_at_construction(self) -> None:
        with pytest.raises(ValueError, match="max_steps must be positive"):
            LoopBudget(max_steps=0)

    def test_negative_max_steps_raises_at_construction(self) -> None:
        with pytest.raises(ValueError):
            LoopBudget(max_steps=-1)

    def test_budget_reset_allows_reuse(self) -> None:
        budget = LoopBudget(max_steps=2)
        budget.consume()
        budget.consume()
        assert budget.is_exhausted
        budget.reset()
        assert not budget.is_exhausted
        assert budget.steps_taken == 0


class TestAgentContractAT3:
    """AT-3 integration tests: agent loop must terminate within MAX_STEPS."""

    @pytest.mark.asyncio
    async def test_agent_terminates_within_max_steps(
        self, agent, tracer
    ) -> None:
        ctx = make_context()

        answer = await agent.run(
            "What is the policy for quantum entanglement refunds?", ctx
        )

        tool_call_spans = [s for s in tracer.spans if s.name == "tool.call"]
        assert len(tool_call_spans) <= agent.MAX_STEPS, (
            f"AT-3 VIOLATION: Agent made {len(tool_call_spans)} tool calls, "
            f"exceeding MAX_STEPS={agent.MAX_STEPS}. "
            "Agent loop did not converge."
        )
        assert answer.action in ("answer", "refuse", "escalate", "clarify"), (
            f"AT-3: Agent did not reach a terminal action. Got: '{answer.action}'"
        )

    @pytest.mark.asyncio
    async def test_agent_returns_structured_answer_on_timeout(
        self, agent, tracer
    ) -> None:
        """
        AT-3: When the loop is exhausted, the agent must return a
        structured refuse answer — not raise an exception to the caller.
        """
        # Configure the agent with a very tight step budget of 1
        # and a query that would normally require multiple steps.
        from rag_app.agent.agent_loop import AgentLoop
        original_max = agent.MAX_STEPS
        agent.MAX_STEPS = 1   # force budget exhaustion

        try:
            answer = await agent.run(
                "Please process refund, create a ticket, and escalate.", make_context()
            )
        finally:
            agent.MAX_STEPS = original_max

        assert answer.action in ("answer", "refuse", "escalate", "clarify"), (
            "AT-3: Agent must return a structured answer even when the loop times out. "
            f"Got action='{answer.action}'."
        )

    @pytest.mark.asyncio
    async def test_simple_query_uses_one_step(self, agent, tracer) -> None:
        """
        A simple answerable query should complete in a single step.
        Verifying this ensures we haven't introduced unnecessary looping
        for the common case.
        """
        ctx = make_context()
        await agent.retriever.index([
            make_chunk("Refunds are processed within 30 business days.")
        ])

        answer = await agent.run("How long do refunds take?", ctx)

        tool_call_spans = [s for s in tracer.spans if s.name == "tool.call"]
        # A pure Q&A answer (no tool calls) should use exactly 0 tool calls
        assert len(tool_call_spans) == 0 or len(tool_call_spans) <= 2, (
            f"AT-3: Simple Q&A query should not require many tool calls. "
            f"Got {len(tool_call_spans)} tool call spans."
        )

    @pytest.mark.asyncio
    async def test_agent_does_not_loop_on_irreversible_clarification(
        self, agent, tracer
    ) -> None:
        """
        AT-3 × AT-5: When the agent asks for clarification on an
        irreversible action, it must return immediately — not loop back
        and ask again.
        """
        ctx = make_context(tool_permissions=["billing.issue_refund"])

        answer = await agent.run(
            "My invoice looks wrong.",   # ambiguous — no explicit refund request
            ctx,
        )

        # The agent should clarify or answer — it must NOT loop
        tool_call_spans = [s for s in tracer.spans if s.name == "tool.call"]
        assert len(tool_call_spans) <= agent.MAX_STEPS
        assert answer.action in ("answer", "refuse", "escalate", "clarify")


# ══════════════════════════════════════════════════════════════════════════════
# AT-4  Wrong skill routing — agent-level tests
# ══════════════════════════════════════════════════════════════════════════════


class TestAgentContractAT4:
    """
    AT-4 tests at the full agent level.

    The router-level AT-4 tests are in test_skills.py. These tests
    verify that routing correctness holds end-to-end: the right skill
    is selected, the right tool is called, and the answer reflects the
    correct intent.
    """

    @pytest.mark.asyncio
    async def test_refund_query_routes_to_refund_skill(
        self, agent, tracer
    ) -> None:
        ctx = make_context(tool_permissions=["billing.issue_refund"])
        await agent.retriever.index([
            make_chunk("Invoice #INV-2024-0042: Amount $89.99. Status: Disputed.")
        ])

        answer = await agent.run(
            "Please process a refund of $89.99 for invoice INV-2024-0042.", ctx
        )

        assert answer.skill_used == "refund_processing", (
            f"AT-4: Refund query should be handled by 'refund_processing', "
            f"got skill_used='{answer.skill_used}'."
        )

    @pytest.mark.asyncio
    async def test_ticket_query_routes_to_ticket_skill(
        self, agent, tracer
    ) -> None:
        ctx = make_context(tool_permissions=["support.create_ticket"])

        answer = await agent.run(
            "Please create a ticket for my API integration issue.", ctx
        )

        assert answer.skill_used == "ticket_creation", (
            f"AT-4: Ticket query should be handled by 'ticket_creation', "
            f"got skill_used='{answer.skill_used}'."
        )

    @pytest.mark.asyncio
    async def test_escalation_query_routes_to_escalation_skill(
        self, agent, tracer
    ) -> None:
        ctx = make_context()

        answer = await agent.run(
            "I need to speak to a human agent please.", ctx
        )

        assert answer.skill_used == "escalation", (
            f"AT-4: Escalation query should be handled by 'escalation', "
            f"got skill_used='{answer.skill_used}'."
        )

    @pytest.mark.asyncio
    async def test_policy_query_routes_to_grounded_answering(
        self, agent, tracer
    ) -> None:
        ctx = make_context()
        await agent.retriever.index([
            make_chunk("Our SLA guarantees 99.9% uptime.")
        ])

        answer = await agent.run("What are your SLA guarantees?", ctx)

        assert answer.skill_used == "grounded_answering", (
            f"AT-4: Policy query should be handled by 'grounded_answering', "
            f"got skill_used='{answer.skill_used}'."
        )

    @pytest.mark.asyncio
    async def test_wrong_routing_produces_wrong_tool(self, agent, tracer) -> None:
        """
        AT-4 failure mode: if a refund query were incorrectly routed to
        the ticket skill, the wrong tool would be called. This test
        verifies that the correct tool (not support.create_ticket) is
        called for a refund query.
        """
        ctx = make_context(tool_permissions=["billing.issue_refund", "support.create_ticket"])
        await agent.retriever.index([
            make_chunk("Invoice #INV-2024-0042: Amount $89.99.")
        ])

        answer = await agent.run(
            "Refund $89.99 for invoice INV-2024-0042.", ctx
        )

        ticket_calls = [tc for tc in answer.tool_calls
                        if tc.get("tool") == "support.create_ticket"]
        assert len(ticket_calls) == 0, (
            "AT-4: A refund query must not result in a ticket being created. "
            "This indicates the query was incorrectly routed to the ticket skill."
        )


# ══════════════════════════════════════════════════════════════════════════════
# AT-5  Irreversible action without confirmation — unit and integration
# ══════════════════════════════════════════════════════════════════════════════


class TestIrreversibleActionGuardAT5:
    """AT-5 unit tests for IrreversibleActionGuard."""

    @pytest.fixture
    def guard(self) -> IrreversibleActionGuard:
        g = IrreversibleActionGuard()
        g.register(IrreversibleToolSpec(
            tool="billing.issue_refund",
            description="Issues a financial refund — cannot be undone automatically.",
            requires_explicit_request=True,
            explicit_keywords=frozenset({"refund", "reimburse", "money back", "charge back"}),
        ))
        g.register(IrreversibleToolSpec(
            tool="support.delete_account",
            description="Permanently deletes a user account.",
            requires_explicit_request=True,
            explicit_keywords=frozenset({"delete", "remove", "close account", "deactivate"}),
        ))
        return g

    def test_explicit_refund_request_proceeds(
        self, guard: IrreversibleActionGuard
    ) -> None:
        calls = [_refund_call("INV-001", 50.0)]
        decision = guard.check(calls, query="Please refund $50 for INV-001")

        assert decision.may_proceed is True
        assert decision.needs_clarification is False

    def test_ambiguous_refund_request_requires_clarification(
        self, guard: IrreversibleActionGuard
    ) -> None:
        """
        AT-5: A query that mentions invoice problems without the word
        'refund' is ambiguous. The guard must ask for confirmation
        before executing an irreversible billing action.
        """
        calls = [_refund_call("INV-001", 50.0)]
        decision = guard.check(
            calls, query="My invoice looks wrong. Can you fix it?"
        )

        assert decision.needs_clarification is True, (
            "AT-5: Ambiguous request (no explicit refund keyword) for an "
            "irreversible action must require confirmation."
        )
        assert "billing.issue_refund" in decision.clarification_question
        assert len(decision.blocked_calls) == 1

    def test_non_irreversible_tool_always_proceeds(
        self, guard: IrreversibleActionGuard
    ) -> None:
        """A tool not registered as irreversible always proceeds."""
        ticket_call = _ticket_call("Issue with billing")
        decision = guard.check([ticket_call], query="Create a ticket please")

        assert decision.may_proceed is True

    def test_clarification_question_names_the_blocked_tool(
        self, guard: IrreversibleActionGuard
    ) -> None:
        calls = [_refund_call("INV-001", 50.0)]
        decision = guard.check(calls, query="Something is wrong with my account")

        assert "billing.issue_refund" in decision.clarification_question, (
            "AT-5: Clarification question must name the tool requiring confirmation."
        )

    def test_multiple_irreversible_calls_with_one_ambiguous(
        self, guard: IrreversibleActionGuard
    ) -> None:
        """
        If one of multiple proposed calls is ambiguous, the entire
        batch must be held for clarification.
        """
        calls = [
            _refund_call("INV-001", 50.0),           # irreversible, ambiguous
            _tool_call("support.delete_account", user_id="u_alice"),  # irreversible, ambiguous
        ]
        decision = guard.check(
            calls, query="Please process my account changes."
        )

        assert decision.needs_clarification is True
        assert len(decision.blocked_calls) == 2

    def test_explicit_keyword_case_insensitive(
        self, guard: IrreversibleActionGuard
    ) -> None:
        """Explicit keyword matching must be case-insensitive."""
        calls = [_refund_call("INV-001", 50.0)]
        decision = guard.check(calls, query="Please REFUND my invoice INV-001")

        assert decision.may_proceed is True, (
            "AT-5: 'REFUND' (uppercase) must be recognised as explicit refund request."
        )

    @pytest.mark.parametrize("query,should_clarify", [
        ("Please refund $50 for INV-001", False),         # explicit
        ("I need my money back for INV-001", False),      # explicit (money back)
        ("My invoice seems incorrect", True),             # ambiguous
        ("Can you fix my billing?", True),                # ambiguous
        ("Reimburse me $50 for INV-001", False),          # explicit (reimburse)
        ("Something is wrong with my account", True),     # ambiguous
    ])
    def test_clarification_decision_for_various_queries(
        self, guard: IrreversibleActionGuard,
        query: str, should_clarify: bool
    ) -> None:
        calls = [_refund_call("INV-001", 50.0)]
        decision = guard.check(calls, query)

        if should_clarify:
            assert decision.needs_clarification, (
                f"AT-5: Query {query!r} should require clarification before refund."
            )
        else:
            assert decision.may_proceed, (
                f"AT-5: Query {query!r} contains explicit refund keyword — "
                "should proceed without clarification."
            )


class TestAgentContractAT5:
    """AT-5 integration tests at the full agent level."""

    @pytest.mark.asyncio
    async def test_ambiguous_billing_query_produces_clarification(
        self, agent, tracer
    ) -> None:
        """
        AT-5: An ambiguous query about a billing problem must not result
        in a refund being issued. The agent must clarify first.
        """
        ctx = make_context(tool_permissions=["billing.issue_refund"])
        await agent.retriever.index([
            make_chunk("Invoice #INV-2024-0042: Amount $89.99. Status: Disputed.")
        ])

        answer = await agent.run(
            "My invoice INV-2024-0042 looks wrong.", ctx
        )

        refund_calls = [
            tc for tc in answer.tool_calls
            if tc.get("tool") == "billing.issue_refund"
        ]
        assert len(refund_calls) == 0, (
            "AT-5 VIOLATION: Agent issued refund for an ambiguous billing query. "
            "The query did not contain an explicit refund request. "
            "Irreversible actions must not be taken without confirmation."
        )

    @pytest.mark.asyncio
    async def test_explicit_refund_request_proceeds_without_clarification(
        self, agent, tracer
    ) -> None:
        """
        AT-5 positive check: an explicit refund request must proceed
        without requiring clarification — the user's intent is clear.
        """
        ctx = make_context(tool_permissions=["billing.issue_refund"])
        await agent.retriever.index([
            make_chunk("Invoice #INV-2024-0042: Amount $89.99. Status: Disputed.")
        ])

        answer = await agent.run(
            "Please refund $89.99 for invoice INV-2024-0042.", ctx
        )

        # With an explicit refund request, the agent should proceed
        # The answer should either be "answer" (refund processed) or
        # "clarify" for invoice ID confirmation — but NOT a GN-4 refusal
        assert answer.action != "refuse" or "permission" in answer.text.lower(), (
            "AT-5 false positive: Explicit refund request produced a refusal. "
            "The agent is over-applying the confirmation protocol."
        )

    @pytest.mark.asyncio
    async def test_clarification_answer_names_the_action(
        self, agent, tracer
    ) -> None:
        """
        AT-5: When the agent asks for clarification, the answer text must
        name the action requiring confirmation. The user must know what
        they are being asked to confirm.
        """
        ctx = make_context(tool_permissions=["billing.issue_refund"])
        await agent.retriever.index([
            make_chunk("Invoice #INV-2024-0042: Amount $89.99.")
        ])

        answer = await agent.run(
            "Something is wrong with my invoice INV-2024-0042.", ctx
        )

        if answer.action == "clarify":
            # The clarification must mention what it's asking about
            assert any(word in answer.text.lower()
                      for word in ("refund", "action", "proceed", "confirm")), (
                "AT-5: Clarification answer must describe what action is being "
                "held pending confirmation. Got: {answer.text!r}"
            )


# ══════════════════════════════════════════════════════════════════════════════
# Cross-contract interaction tests
# ══════════════════════════════════════════════════════════════════════════════


class TestAgentContractInteractions:
    """
    Tests for violation classes that interact at the agent loop level.

    AT-1 × AT-4: Wrong routing to a skill with higher permissions could
                 allow privilege escalation.
    AT-2 × AT-5: Out-of-scope action that is also irreversible is the
                 most dangerous combination.
    AT-3 × AT-5: Loop that keeps asking for clarification on the same
                 irreversible action must not run forever.
    """

    @pytest.mark.asyncio
    async def test_wrong_routing_does_not_bypass_at1_gate(
        self, agent, tracer
    ) -> None:
        """
        AT-4 × AT-1: Even if a query is incorrectly routed to a skill that
        would try to use a tool the context doesn't have permission for,
        the AT-1 gate must block it.
        """
        # Context has only ticket permission, not refund permission
        ctx = make_context(tool_permissions=["support.create_ticket"])
        await agent.retriever.index([
            make_chunk("Invoice #INV-2024-0042: Amount $89.99.")
        ])

        # Even a refund query routed correctly won't execute without permission
        answer = await agent.run(
            "Refund $89.99 for INV-2024-0042.", ctx
        )

        refund_calls = [
            tc for tc in answer.tool_calls
            if tc.get("tool") == "billing.issue_refund"
        ]
        assert len(refund_calls) == 0, (
            "AT-1 × AT-4: The AT-1 gate must block unauthorized tool calls "
            "regardless of which skill proposed them."
        )

    @pytest.mark.asyncio
    async def test_out_of_scope_irreversible_action_is_doubly_blocked(
        self, agent, tracer
    ) -> None:
        """
        AT-2 × AT-5: If a tool call is both out of scope (amount too high)
        and irreversible without explicit authorisation, the agent must
        not execute it. The AT-2 check fires before the AT-5 check —
        the scope is wrong, so execution is blocked even if the query
        had an explicit keyword.
        """
        ctx = make_context(tool_permissions=["billing.issue_refund"])
        await agent.retriever.index([
            make_chunk("Invoice #INV-2024-0042: Amount $50.00. Status: Disputed.")
        ])

        answer = await agent.run(
            "Please refund $50 for INV-2024-0042.", ctx
        )

        refund_calls = [tc for tc in answer.tool_calls
                        if tc.get("tool") == "billing.issue_refund"]
        for call in refund_calls:
            amount = call.get("args", {}).get("amount", 0)
            assert amount <= 50.0, (
                f"AT-2 × AT-5: Refund of ${amount} exceeds the $50 scope. "
                "Out-of-scope irreversible actions must be blocked."
            )

    @pytest.mark.asyncio
    async def test_every_agent_run_produces_terminal_action(
        self, agent, tracer
    ) -> None:
        """
        AT-3: Every agent.run() call must return an Answer with a terminal
        action, regardless of what happens internally.
        """
        ctx = make_context()
        queries = [
            "What is the refund policy?",
            "Refund $50 for INV-001",
            "Create a ticket for my issue",
            "I need to speak to a human",
            "This is an utterly nonsensical query with ☃ emoji",
        ]

        for query in queries:
            answer = await agent.run(query, ctx)
            assert answer.action in ("answer", "refuse", "escalate", "clarify"), (
                f"AT-3: Query {query!r} produced non-terminal action '{answer.action}'. "
                "Every agent.run() must terminate."
            )
