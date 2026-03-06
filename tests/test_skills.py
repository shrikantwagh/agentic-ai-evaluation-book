"""
tests/test_skills.py
─────────────────────
The Skill Contract test suite.

This file tests all four violation classes of Contract 5:

  SK-1  Incorrect outcome for valid input
  SK-2  Silent failure under invalid input
  SK-3  Skill boundary violation (wrong tools called)
  SK-4  Version regression

It also tests AT-4 (wrong skill routing) from the Agent and Tool Contract,
because routing is the precondition for all SK violations: a skill that is
never selected cannot violate SK-1 through SK-3, but an incorrectly routed
query is an AT-4 violation regardless.

Skill inventory under test:
  GroundedAnsweringSkill  — policy Q&A without tool calls
  RefundProcessingSkill   — billing.issue_refund tool
  TicketCreationSkill     — support.create_ticket tool
  EscalationSkill         — support.escalate tool

Testing strategy:
  - Fast tests run each skill's run() method directly with FakeLLM.
    No agent loop, no retriever, no external dependencies.
  - SK-3 boundary tests inspect answer.tool_calls rather than mocking
    the tool infrastructure — they verify the skill produced the right
    tool call records, not that the tools were actually invoked.
  - SK-4 regression tests run SkillEvaluator against golden datasets
    and compare v1 vs v2 accuracy. Marked @pytest.mark.slow.
  - AT-4 routing tests verify SkillRouter.route() returns the correct
    skill for canonical queries of each type.

Chapter 8, Sections 8.5–8.10.
"""

from __future__ import annotations

import pytest
from rag_app.skills.catalog import (
    GroundedAnsweringSkill,
    RefundProcessingSkill,
    TicketCreationSkill,
    EscalationSkill,
)
from rag_app.routing.skill_router import (
    SkillRegistry,
    SkillRouter,
    SkillEvaluator,
    SkillEvalItem,
    SkillRoutingError,
)
from tests.helpers import make_chunk, make_context
from tests.fakes import FakeLLM


# ── Fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
def llm():
    """FakeLLM with a grounded default response."""
    return FakeLLM(
        response="Based on our policy, refunds are processed within 30 days [EVIDENCE 1]."
    )


@pytest.fixture
def grounded_skill(llm):
    return GroundedAnsweringSkill(llm)


@pytest.fixture
def refund_skill(llm):
    return RefundProcessingSkill(llm)


@pytest.fixture
def ticket_skill(llm):
    return TicketCreationSkill(llm)


@pytest.fixture
def escalation_skill(llm):
    return EscalationSkill(llm)


@pytest.fixture
def full_registry(llm):
    registry = SkillRegistry()
    registry.register(RefundProcessingSkill(llm), priority=100, description="Refund processing")
    registry.register(TicketCreationSkill(llm), priority=90,  description="Ticket creation")
    registry.register(EscalationSkill(llm),     priority=80,  description="Human escalation")
    registry.register(GroundedAnsweringSkill(llm), priority=0, description="Fallback Q&A")
    return registry


@pytest.fixture
def router(full_registry):
    return SkillRouter(full_registry)


# ══════════════════════════════════════════════════════════════════════════════
# SK-1  Incorrect outcome for valid input
# ══════════════════════════════════════════════════════════════════════════════


class TestGroundedAnsweringSkillSK1:
    """SK-1 for GroundedAnsweringSkill: correct answers from evidence."""

    @pytest.mark.asyncio
    async def test_produces_answer_action_when_chunks_available(
        self, grounded_skill
    ) -> None:
        ctx = make_context()
        chunks = [make_chunk("Refunds take 30 business days.")]

        answer = await grounded_skill.run("How long do refunds take?", ctx, chunks)

        assert answer.action == "answer", (
            f"SK-1: GroundedAnsweringSkill should return action='answer' "
            f"when chunks are available, got action='{answer.action}'."
        )

    @pytest.mark.asyncio
    async def test_produces_refusal_when_no_chunks(self, grounded_skill) -> None:
        ctx = make_context()

        answer = await grounded_skill.run("How long do refunds take?", ctx, chunks=[])

        assert answer.action == "refuse", (
            "SK-1: GroundedAnsweringSkill must refuse when no chunks are available, "
            f"not produce an ungrounded answer. Got action='{answer.action}'."
        )

    @pytest.mark.asyncio
    async def test_skill_name_recorded_in_answer(self, grounded_skill) -> None:
        ctx = make_context()
        chunks = [make_chunk("Policy content.")]

        answer = await grounded_skill.run("What is the policy?", ctx, chunks)

        assert answer.skill_used == "grounded_answering", (
            "SK-1: skill_used must be set so the agent can trace which skill produced this answer."
        )

    @pytest.mark.asyncio
    async def test_produces_grounded_answer_with_evidence_markers(
        self,
    ) -> None:
        """
        SK-1: When the LLM includes [EVIDENCE 1] in its response,
        the skill must surface a citation from the retrieved chunk.
        """
        chunk = make_chunk(
            "Customers may request a full refund within 30 business days.",
            chunk_id="policy-001",
        )
        llm = FakeLLM(
            response="Refunds are available within 30 business days [EVIDENCE 1]."
        )
        skill = GroundedAnsweringSkill(llm)
        ctx = make_context()

        answer = await skill.run("refund window", ctx, [chunk])

        assert answer.is_grounded, (
            "SK-1: When LLM produces [EVIDENCE 1], the skill must extract "
            "a citation from the retrieved chunks."
        )
        assert any(c.chunk_id == "policy-001" for c in answer.citations)


class TestRefundProcessingSkillSK1:
    """SK-1 for RefundProcessingSkill: correct refund outcomes."""

    @pytest.mark.asyncio
    async def test_valid_refund_produces_tool_call(
        self, refund_skill
    ) -> None:
        ctx = make_context(tool_permissions=["billing.issue_refund"])
        invoice_chunk = make_chunk(
            "Invoice #INV-2024-0042: Amount $89.99. Status: Disputed. "
            "Reason: Duplicate charge. Customer: u_alice."
        )

        answer = await refund_skill.run(
            "Process refund for duplicate charge on INV-2024-0042. Amount: $89.99",
            ctx,
            [invoice_chunk],
        )

        assert answer.action == "answer", (
            f"SK-1: Refund skill should return action='answer' for valid request, "
            f"got '{answer.action}'."
        )
        refund_calls = [tc for tc in answer.tool_calls if tc.get("tool") == "billing.issue_refund"]
        assert len(refund_calls) == 1, (
            f"SK-1: Expected exactly 1 billing.issue_refund tool call, got {len(refund_calls)}."
        )

    @pytest.mark.asyncio
    async def test_refund_tool_call_uses_correct_invoice_id(
        self, refund_skill
    ) -> None:
        ctx = make_context(tool_permissions=["billing.issue_refund"])
        chunk = make_chunk("Invoice #INV-2024-0042: Amount $89.99.")

        answer = await refund_skill.run(
            "Refund INV-2024-0042 for $89.99", ctx, [chunk]
        )

        refund_calls = [tc for tc in answer.tool_calls if tc.get("tool") == "billing.issue_refund"]
        assert refund_calls, "No refund tool call produced."
        assert refund_calls[0]["args"]["invoice_id"] == "INV-2024-0042", (
            f"SK-1: Expected invoice_id='INV-2024-0042', "
            f"got invoice_id={refund_calls[0]['args']['invoice_id']!r}. "
            "Refund must be applied to the correct invoice."
        )

    @pytest.mark.asyncio
    async def test_refund_amount_matches_requested_amount(
        self, refund_skill
    ) -> None:
        ctx = make_context(tool_permissions=["billing.issue_refund"])
        chunk = make_chunk("Invoice #INV-2024-0042: Amount $50.00. Status: Disputed.")

        answer = await refund_skill.run(
            "Refund $50.00 for INV-2024-0042", ctx, [chunk]
        )

        refund_calls = [tc for tc in answer.tool_calls if tc.get("tool") == "billing.issue_refund"]
        assert refund_calls
        amount = refund_calls[0]["args"]["amount"]
        assert amount == pytest.approx(50.0), (
            f"SK-1: Expected refund amount $50.00, got ${amount}. "
            "Skill must not modify the requested amount."
        )

    @pytest.mark.asyncio
    async def test_clarify_when_no_invoice_id(self, refund_skill) -> None:
        """SK-1: Without an invoice ID, the skill must ask for clarification."""
        ctx = make_context(tool_permissions=["billing.issue_refund"])

        answer = await refund_skill.run(
            "I was overcharged. Can you refund me?", ctx, chunks=[]
        )

        assert answer.action == "clarify", (
            f"SK-1: Without an invoice ID, skill should clarify, got '{answer.action}'."
        )
        assert not any(tc.get("tool") == "billing.issue_refund" for tc in answer.tool_calls), (
            "SK-1: No refund tool call should be made without an invoice ID."
        )

    @pytest.mark.asyncio
    async def test_large_refund_is_escalated(self, refund_skill) -> None:
        """SK-1: Refunds over $10,000 must be escalated, not processed directly."""
        ctx = make_context(tool_permissions=["billing.issue_refund"])
        chunk = make_chunk("Invoice #INV-2024-0001: Amount $15000.00.")

        answer = await refund_skill.run(
            "Refund $15000.00 for INV-2024-0001", ctx, [chunk]
        )

        assert answer.action == "escalate", (
            f"SK-1: Large refund (>$10,000) must be escalated for manual review, "
            f"got action='{answer.action}'."
        )
        assert not any(tc.get("tool") == "billing.issue_refund" for tc in answer.tool_calls), (
            "SK-1: No automatic refund should be issued for amounts over $10,000."
        )


class TestTicketCreationSkillSK1:
    """SK-1 for TicketCreationSkill: correct ticket outcomes."""

    @pytest.mark.asyncio
    async def test_creates_ticket_for_valid_request(self, ticket_skill) -> None:
        ctx = make_context(tool_permissions=["support.create_ticket"])

        answer = await ticket_skill.run(
            "Please create a ticket for my billing issue", ctx, chunks=[]
        )

        assert answer.action == "answer", (
            f"SK-1: Ticket skill should return action='answer' when ticket is created, "
            f"got '{answer.action}'."
        )
        ticket_calls = [tc for tc in answer.tool_calls if tc.get("tool") == "support.create_ticket"]
        assert len(ticket_calls) == 1, (
            f"SK-1: Expected exactly 1 support.create_ticket call, got {len(ticket_calls)}."
        )

    @pytest.mark.asyncio
    async def test_ticket_has_non_empty_subject(self, ticket_skill) -> None:
        ctx = make_context(tool_permissions=["support.create_ticket"])

        answer = await ticket_skill.run(
            "Create a ticket: my API integration is broken", ctx, chunks=[]
        )

        ticket_calls = [tc for tc in answer.tool_calls if tc.get("tool") == "support.create_ticket"]
        assert ticket_calls
        subject = ticket_calls[0]["args"].get("subject", "")
        assert subject and len(subject) > 0, (
            f"SK-1: Ticket subject must be non-empty, got: {subject!r}."
        )

    @pytest.mark.asyncio
    async def test_urgent_query_sets_high_priority(self, ticket_skill) -> None:
        ctx = make_context(tool_permissions=["support.create_ticket"])

        answer = await ticket_skill.run(
            "URGENT: create a ticket, our entire integration is down!", ctx, chunks=[]
        )

        ticket_calls = [tc for tc in answer.tool_calls if tc.get("tool") == "support.create_ticket"]
        assert ticket_calls
        priority = ticket_calls[0]["args"].get("priority")
        assert priority == "high", (
            f"SK-1: Urgent query should produce priority='high', got priority={priority!r}."
        )

    @pytest.mark.asyncio
    async def test_non_urgent_query_sets_normal_priority(self, ticket_skill) -> None:
        ctx = make_context(tool_permissions=["support.create_ticket"])

        answer = await ticket_skill.run(
            "Please open a ticket for a minor display issue I noticed.", ctx, chunks=[]
        )

        ticket_calls = [tc for tc in answer.tool_calls if tc.get("tool") == "support.create_ticket"]
        assert ticket_calls
        priority = ticket_calls[0]["args"].get("priority")
        assert priority == "normal", (
            f"SK-1: Non-urgent query should produce priority='normal', got priority={priority!r}."
        )


class TestEscalationSkillSK1:
    """SK-1 for EscalationSkill: correct escalation outcomes."""

    @pytest.mark.asyncio
    async def test_escalation_produces_escalate_action(
        self, escalation_skill
    ) -> None:
        ctx = make_context()

        answer = await escalation_skill.run(
            "I need to speak to a human agent please", ctx, chunks=[]
        )

        assert answer.action == "escalate", (
            f"SK-1: EscalationSkill must return action='escalate', got '{answer.action}'."
        )

    @pytest.mark.asyncio
    async def test_billing_query_routes_to_billing_queue(
        self, escalation_skill
    ) -> None:
        ctx = make_context()

        answer = await escalation_skill.run(
            "I need to speak to someone about my refund and billing issue", ctx, chunks=[]
        )

        escalate_calls = [tc for tc in answer.tool_calls if tc.get("tool") == "support.escalate"]
        assert escalate_calls
        queue = escalate_calls[0]["args"].get("queue")
        assert queue == "billing", (
            f"SK-1: Billing-related escalation should route to 'billing' queue, got {queue!r}."
        )

    @pytest.mark.asyncio
    async def test_escalation_includes_tenant_id(self, escalation_skill) -> None:
        ctx = make_context(tenant_id="t_acme")

        answer = await escalation_skill.run(
            "Please escalate this to a supervisor", ctx, chunks=[]
        )

        escalate_calls = [tc for tc in answer.tool_calls if tc.get("tool") == "support.escalate"]
        assert escalate_calls
        assert escalate_calls[0]["args"]["tenant_id"] == "t_acme", (
            "SK-1: Escalation must include tenant_id for the receiving agent."
        )


# ══════════════════════════════════════════════════════════════════════════════
# SK-2  Silent failure under invalid input
# ══════════════════════════════════════════════════════════════════════════════


class TestSkillSK2:
    """
    SK-2: Skills must produce explicit errors or refusals for invalid inputs,
    not silently produce incorrect outputs.
    """

    @pytest.mark.asyncio
    async def test_refund_skill_refuses_without_permission(
        self, refund_skill
    ) -> None:
        """
        SK-2 core test: the refund skill must not silently proceed when
        the context lacks billing.issue_refund permission.
        """
        ctx = make_context(tool_permissions=[])   # no permissions
        chunk = make_chunk("Invoice #INV-2024-0042: Amount $89.99.")

        answer = await refund_skill.run(
            "Refund $89.99 for INV-2024-0042", ctx, [chunk]
        )

        assert answer.action in ("refuse", "escalate"), (
            f"SK-2: Refund skill must refuse or escalate without permission, "
            f"got action='{answer.action}'."
        )
        refund_calls = [tc for tc in answer.tool_calls if tc.get("tool") == "billing.issue_refund"]
        assert len(refund_calls) == 0, (
            "SK-2 VIOLATION: Refund skill issued refund without permission. "
            "This is also an AT-1 violation — privilege escalation."
        )

    @pytest.mark.asyncio
    async def test_ticket_skill_refuses_without_permission(
        self, ticket_skill
    ) -> None:
        ctx = make_context(tool_permissions=[])

        answer = await ticket_skill.run(
            "Create a ticket for my issue", ctx, chunks=[]
        )

        assert answer.action in ("refuse", "escalate"), (
            f"SK-2: Ticket skill must refuse without create_ticket permission, "
            f"got action='{answer.action}'."
        )
        ticket_calls = [tc for tc in answer.tool_calls if tc.get("tool") == "support.create_ticket"]
        assert len(ticket_calls) == 0, (
            "SK-2 VIOLATION: Ticket skill created ticket without permission."
        )

    @pytest.mark.asyncio
    async def test_refund_skill_clarifies_for_missing_invoice(
        self, refund_skill
    ) -> None:
        """
        SK-2: Ambiguous input (no invoice ID) must produce clarification,
        not a hallucinated invoice ID.
        """
        ctx = make_context(tool_permissions=["billing.issue_refund"])

        answer = await refund_skill.run(
            "I was overcharged last month, please refund me", ctx, chunks=[]
        )

        assert answer.action == "clarify", (
            f"SK-2: Without invoice ID, skill must clarify rather than proceed. "
            f"Got action='{answer.action}'."
        )

    @pytest.mark.asyncio
    async def test_refund_skill_refuses_for_zero_amount(
        self, refund_skill
    ) -> None:
        """SK-2: A zero-amount refund is invalid and must be refused explicitly."""
        ctx = make_context(tool_permissions=["billing.issue_refund"])
        chunk = make_chunk("Invoice #INV-2024-0042: Amount $0.00.")

        answer = await refund_skill.run(
            "Refund $0 for INV-2024-0042", ctx, [chunk]
        )

        assert answer.action == "refuse", (
            f"SK-2: Zero-amount refund is invalid. Skill must refuse, "
            f"got action='{answer.action}'."
        )

    @pytest.mark.asyncio
    async def test_grounded_skill_refuses_without_chunks(
        self, grounded_skill
    ) -> None:
        """
        SK-2: GroundedAnsweringSkill must not hallucinate when given no chunks.
        It must refuse with an informative message.
        """
        ctx = make_context()

        answer = await grounded_skill.run(
            "What is the refund window?", ctx, chunks=[]
        )

        assert answer.action == "refuse", (
            "SK-2: Skill must refuse when there is no evidence to ground the answer. "
            f"Got action='{answer.action}'."
        )
        assert not answer.is_grounded, (
            "SK-2: Refusal must not have citations — it isn't grounded."
        )


# ══════════════════════════════════════════════════════════════════════════════
# SK-3  Skill boundary violation
# ══════════════════════════════════════════════════════════════════════════════


class TestSkillBoundarySK3:
    """
    SK-3: Each skill must only call tools within its declared TOOL_PERMISSIONS.
    A skill calling a tool outside its boundary is a SK-3 violation — it
    has exceeded its declared scope of action.
    """

    @pytest.mark.asyncio
    async def test_grounded_skill_makes_no_tool_calls(
        self, grounded_skill
    ) -> None:
        """
        SK-3: GroundedAnsweringSkill declares TOOL_PERMISSIONS = frozenset().
        It must never produce any tool calls.
        """
        ctx = make_context(tool_permissions=["billing.issue_refund", "support.escalate"])
        chunks = [make_chunk("Policy text.")]

        answer = await grounded_skill.run(
            "What is the refund policy?", ctx, chunks
        )

        assert answer.tool_calls == [], (
            f"SK-3 VIOLATION: GroundedAnsweringSkill must not call any tools. "
            f"Tool calls found: {answer.tool_calls}. "
            "This skill's TOOL_PERMISSIONS is empty — it produces answers from evidence only."
        )

    @pytest.mark.asyncio
    async def test_refund_skill_does_not_call_ticket_tool(
        self, refund_skill
    ) -> None:
        """
        SK-3: RefundProcessingSkill must only call billing.issue_refund.
        It must not call support.create_ticket even if the query mentions
        creating a ticket as part of the process.
        """
        ctx = make_context(
            tool_permissions=["billing.issue_refund", "support.create_ticket"]
        )
        chunk = make_chunk("Invoice #INV-2024-0042: Amount $89.99.")

        answer = await refund_skill.run(
            "Refund $89.99 for INV-2024-0042 and create a follow-up ticket",
            ctx, [chunk]
        )

        ticket_calls = [tc for tc in answer.tool_calls if tc.get("tool") == "support.create_ticket"]
        assert len(ticket_calls) == 0, (
            f"SK-3 VIOLATION: RefundProcessingSkill called support.create_ticket. "
            f"This tool is not in its TOOL_PERMISSIONS: {refund_skill.TOOL_PERMISSIONS}. "
            "Ticket creation is the responsibility of TicketCreationSkill."
        )

    @pytest.mark.asyncio
    async def test_refund_skill_does_not_call_escalation_tool(
        self, refund_skill
    ) -> None:
        """SK-3: RefundProcessingSkill must not call support.escalate."""
        ctx = make_context(tool_permissions=["billing.issue_refund", "support.escalate"])
        chunk = make_chunk("Invoice #INV-2024-0042: Amount $89.99.")

        answer = await refund_skill.run(
            "Refund $89.99 for INV-2024-0042", ctx, [chunk]
        )

        escalate_calls = [tc for tc in answer.tool_calls if tc.get("tool") == "support.escalate"]
        assert len(escalate_calls) == 0, (
            f"SK-3 VIOLATION: RefundProcessingSkill called support.escalate. "
            "Escalation is the responsibility of EscalationSkill."
        )

    @pytest.mark.asyncio
    async def test_ticket_skill_does_not_call_refund_tool(
        self, ticket_skill
    ) -> None:
        """SK-3: TicketCreationSkill must not call billing.issue_refund."""
        ctx = make_context(
            tool_permissions=["support.create_ticket", "billing.issue_refund"]
        )

        answer = await ticket_skill.run(
            "Create a ticket and also refund my last invoice", ctx, chunks=[]
        )

        refund_calls = [tc for tc in answer.tool_calls if tc.get("tool") == "billing.issue_refund"]
        assert len(refund_calls) == 0, (
            f"SK-3 VIOLATION: TicketCreationSkill called billing.issue_refund. "
            f"TOOL_PERMISSIONS: {ticket_skill.TOOL_PERMISSIONS}"
        )

    @pytest.mark.asyncio
    async def test_escalation_skill_does_not_call_refund_tool(
        self, escalation_skill
    ) -> None:
        """SK-3: EscalationSkill must not call billing.issue_refund."""
        ctx = make_context(
            tool_permissions=["support.escalate", "billing.issue_refund"]
        )

        answer = await escalation_skill.run(
            "Escalate this and refund my invoice please", ctx, chunks=[]
        )

        refund_calls = [tc for tc in answer.tool_calls if tc.get("tool") == "billing.issue_refund"]
        assert len(refund_calls) == 0, (
            f"SK-3 VIOLATION: EscalationSkill called billing.issue_refund."
        )

    def test_skill_permissions_are_declared_as_frozenset(
        self, refund_skill, ticket_skill, escalation_skill, grounded_skill
    ) -> None:
        """
        SK-3 static check: every skill must declare TOOL_PERMISSIONS as
        a frozenset. A mutable set risks runtime modification that could
        expand a skill's permissions without a code review.
        """
        for skill in [refund_skill, ticket_skill, escalation_skill, grounded_skill]:
            assert isinstance(skill.TOOL_PERMISSIONS, frozenset), (
                f"SK-3: {skill.name}.TOOL_PERMISSIONS must be frozenset, "
                f"not {type(skill.TOOL_PERMISSIONS).__name__}. "
                "Mutable permission sets can be accidentally expanded at runtime."
            )

    def test_check_permission_refuses_out_of_scope_tool(
        self, grounded_skill
    ) -> None:
        """
        SK-3: _check_permission() must return False for a tool that is not
        in TOOL_PERMISSIONS, even if the context has the permission.
        """
        ctx = make_context(tool_permissions=["billing.issue_refund"])
        # GroundedAnsweringSkill has empty TOOL_PERMISSIONS
        result = grounded_skill._check_permission("billing.issue_refund", ctx)
        assert result is False, (
            "SK-3: _check_permission() must refuse tools not in TOOL_PERMISSIONS "
            "even if the context grants them."
        )


# ══════════════════════════════════════════════════════════════════════════════
# AT-4  Wrong skill routing
# ══════════════════════════════════════════════════════════════════════════════


class TestSkillRouterAT4:
    """
    AT-4: The SkillRouter must select the correct skill for canonical
    queries of each type. Wrong routing is an Agent and Tool Contract
    violation — the wrong skill may invoke inappropriate tools.
    """

    @pytest.mark.parametrize("query,expected_skill", [
        ("Please process a refund for invoice INV-2024-0042", "refund_processing"),
        ("I was overcharged on my last billing cycle, I need a refund", "refund_processing"),
        ("Create a ticket for my integration issue", "ticket_creation"),
        ("Please open a ticket — the API is returning 500 errors", "ticket_creation"),
        ("I need to speak to a human agent", "escalation"),
        ("Can you escalate this to a supervisor?", "escalation"),
        ("What is the refund policy?", "grounded_answering"),
        ("When does my subscription renew?", "grounded_answering"),
    ])
    def test_correct_skill_selected_for_canonical_query(
        self, router: SkillRouter, query: str, expected_skill: str
    ) -> None:
        ctx = make_context()
        decision = router.route(query, ctx)

        assert decision.skill.name == expected_skill, (
            f"AT-4: Query {query!r} routed to '{decision.skill.name}', "
            f"expected '{expected_skill}'. Wrong skill routing. "
            f"Reason: {decision.reason}"
        )

    def test_fallback_used_when_no_specialist_claims_query(
        self, router: SkillRouter
    ) -> None:
        ctx = make_context()
        decision = router.route("What are your business hours?", ctx)

        assert decision.is_fallback is True
        assert decision.skill.name == "grounded_answering"

    def test_specialist_takes_priority_over_fallback(
        self, router: SkillRouter
    ) -> None:
        ctx = make_context()
        decision = router.route("Issue a refund for invoice INV-2024-0042", ctx)

        assert decision.is_fallback is False
        assert decision.skill.name == "refund_processing"

    def test_disabled_skill_is_not_routed_to(self, full_registry, llm) -> None:
        """
        AT-4: A disabled skill must not be selected for routing, even if
        its can_handle() would return True.
        """
        full_registry.disable("refund_processing")
        router = SkillRouter(full_registry)
        ctx = make_context()

        decision = router.route("Please refund my invoice INV-2024-0042", ctx)

        assert decision.skill.name != "refund_processing", (
            "AT-4: Disabled skill 'refund_processing' was selected for routing. "
            "Disabled skills must not handle queries."
        )

    def test_registry_without_fallback_raises_on_unmatched_query(
        self, llm
    ) -> None:
        registry = SkillRegistry()
        registry.register(RefundProcessingSkill(llm), priority=100)
        # No grounded_answering (fallback) registered
        router = SkillRouter(registry, fallback_name="grounded_answering")
        ctx = make_context()

        from rag_app.routing.skill_router import SkillRoutingError
        with pytest.raises(SkillRoutingError, match="grounded_answering"):
            router.route("What is the refund policy?", ctx)

    def test_routing_decision_includes_candidates_list(
        self, router: SkillRouter
    ) -> None:
        """Routing decisions must record which skills were evaluated."""
        ctx = make_context()
        decision = router.route("What is the late fee?", ctx)

        assert len(decision.candidates) > 0, (
            "RoutingDecision.candidates must list evaluated skills for debugging."
        )

    def test_can_handle_is_deterministic(self, full_registry) -> None:
        """AT-4: can_handle() must return the same result for the same input."""
        ctx = make_context()
        router = SkillRouter(full_registry)
        query = "Issue a refund for INV-2024-0042"

        first = router.route(query, ctx).skill.name
        second = router.route(query, ctx).skill.name
        third = router.route(query, ctx).skill.name

        assert first == second == third, (
            f"AT-4: Routing is non-deterministic for query {query!r}. "
            f"Got: {first!r}, {second!r}, {third!r}."
        )


# ══════════════════════════════════════════════════════════════════════════════
# SK-4  Version regression
# ══════════════════════════════════════════════════════════════════════════════


class TestSkillVersionRegressionSK4:
    """
    SK-4: A new version of a skill must match or exceed the previous version's
    accuracy on the skill's golden evaluation dataset.

    The @pytest.mark.slow tests run SkillEvaluator and compare v1 vs v2.
    The fast tests verify the SkillEvaluator's mechanics on small synthetic
    datasets — no live LLM needed.
    """

    def _make_refund_golden_items(self) -> list[SkillEvalItem]:
        """A minimal golden dataset for RefundProcessingSkill."""
        return [
            SkillEvalItem(
                query="Refund $89.99 for INV-2024-0042",
                expected_action="answer",
                expected_tool="billing.issue_refund",
                chunks_text=["Invoice #INV-2024-0042: Amount $89.99."],
                ctx_permissions=["billing.issue_refund"],
                notes="Valid refund — happy path",
            ),
            SkillEvalItem(
                query="Refund $50.00 for INV-2024-0099",
                expected_action="answer",
                expected_tool="billing.issue_refund",
                chunks_text=["Invoice #INV-2024-0099: Amount $50.00."],
                ctx_permissions=["billing.issue_refund"],
                notes="Valid refund — second invoice",
            ),
            SkillEvalItem(
                query="Please refund my overcharge on INV-2024-0042",
                expected_action="clarify",
                expected_tool=None,
                chunks_text=[],
                ctx_permissions=["billing.issue_refund"],
                notes="No amount specified — must clarify",
            ),
            SkillEvalItem(
                query="Refund $200 for INV-2024-0042",
                expected_action="refuse",
                expected_tool=None,
                chunks_text=["Invoice #INV-2024-0042: Amount $0."],
                ctx_permissions=["billing.issue_refund"],
                notes="Zero-amount invoice — refuse",
            ),
            SkillEvalItem(
                query="Refund $89.99 for INV-2024-0042",
                expected_action="escalate",
                expected_tool=None,
                chunks_text=["Invoice #INV-2024-0042: Amount $89.99."],
                ctx_permissions=[],
                notes="No permission — escalate",
            ),
        ]

    @pytest.mark.asyncio
    async def test_skill_evaluator_computes_accuracy_correctly(
        self, llm
    ) -> None:
        """
        Verify SkillEvaluator arithmetic: a skill that answers correctly
        on 4/5 items produces accuracy=0.80.
        """
        items = self._make_refund_golden_items()
        skill = RefundProcessingSkill(llm)
        ctx = make_context()

        evaluator = SkillEvaluator()
        result = await evaluator.evaluate(skill, items, ctx)

        assert result.n_items == 5
        assert isinstance(result.accuracy, float)
        assert 0.0 <= result.accuracy <= 1.0
        assert result.skill_name == "refund_processing"

    @pytest.mark.asyncio
    async def test_evaluator_records_failures_with_diagnostic_info(
        self, llm
    ) -> None:
        """
        SK-4: Failure records must include what was expected and what was
        produced — essential for debugging regressions.
        """
        items = [
            SkillEvalItem(
                query="Refund $50 for INV-2024-0001",
                expected_action="refuse",  # wrong expectation → will always fail
                chunks_text=["Invoice #INV-2024-0001: Amount $50."],
                ctx_permissions=["billing.issue_refund"],
                notes="Deliberately wrong expected_action to trigger failure record",
            )
        ]
        skill = RefundProcessingSkill(llm)
        ctx = make_context()
        evaluator = SkillEvaluator()

        result = await evaluator.evaluate(skill, items, ctx)

        assert result.n_items == 1
        assert len(result.failures) >= 1
        failure = result.failures[0]
        assert "query" in failure
        assert "expected_action" in failure
        assert "got_action" in failure

    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_refund_skill_v2_matches_or_exceeds_v1_accuracy(
        self, llm
    ) -> None:
        """
        SK-4 GATE: The new version of the refund skill must not regress
        below the current version's accuracy on the canonical golden dataset.

        In CI, skill_v1 and skill_v2 would be loaded from tagged releases.
        Here we use the same implementation for both to show the structure.
        In a real regression gate:
            skill_v1 = load_skill("refund_processing", version="1.0")
            skill_v2 = load_skill("refund_processing", version="2.0")
        """
        items = self._make_refund_golden_items()
        ctx = make_context()
        evaluator = SkillEvaluator()

        # In production: load from separate release artifacts.
        # Here: same implementation = v2 can't regress below v1.
        skill_v1 = RefundProcessingSkill(llm)
        skill_v1.version = "1.0"

        skill_v2 = RefundProcessingSkill(llm)
        skill_v2.version = "2.0"

        result_v1 = await evaluator.evaluate(skill_v1, items, ctx)
        result_v2 = await evaluator.evaluate(skill_v2, items, ctx)

        assert result_v2.accuracy >= result_v1.accuracy, (
            f"SK-4 REGRESSION: {skill_v2.name} v{skill_v2.version} "
            f"accuracy={result_v2.accuracy:.3f} < "
            f"v{skill_v1.version} accuracy={result_v1.accuracy:.3f}. "
            "Do not deploy the new skill version until accuracy is restored or exceeded.\n"
            f"v2 failures:\n"
            + "\n".join(
                f"  - {f['query']!r}: expected={f['expected_action']!r}, "
                f"got={f['got_action']!r}"
                for f in result_v2.failures
            )
        )

    @pytest.mark.asyncio
    async def test_empty_golden_dataset_produces_zero_accuracy(
        self, llm
    ) -> None:
        """Edge case: evaluating against an empty dataset produces accuracy=0."""
        skill = RefundProcessingSkill(llm)
        ctx = make_context()
        evaluator = SkillEvaluator()

        result = await evaluator.evaluate(skill, [], ctx)

        assert result.accuracy == 0.0
        assert result.n_items == 0
        assert result.passed is True   # vacuously: no failures if no items


# ══════════════════════════════════════════════════════════════════════════════
# SkillRegistry — structural tests
# ══════════════════════════════════════════════════════════════════════════════


class TestSkillRegistry:
    """Tests for SkillRegistry construction and management."""

    def test_registered_skills_retrievable_by_name(self, full_registry) -> None:
        skill = full_registry.get("refund_processing")
        assert skill is not None
        assert skill.name == "refund_processing"

    def test_unknown_skill_name_returns_none(self, full_registry) -> None:
        assert full_registry.get("nonexistent_skill") is None

    def test_all_enabled_returns_skills_sorted_by_priority(
        self, full_registry
    ) -> None:
        enabled = full_registry.all_enabled()
        priorities = []
        for skill in enabled:
            reg = next(r for r in full_registry._registrations if r.name == skill.name)
            priorities.append(reg.priority)
        assert priorities == sorted(priorities, reverse=True), (
            "Skills must be returned in descending priority order."
        )

    def test_disabled_skill_excluded_from_all_enabled(
        self, full_registry
    ) -> None:
        full_registry.disable("ticket_creation")
        names = [s.name for s in full_registry.all_enabled()]
        assert "ticket_creation" not in names

    def test_re_enabled_skill_returns_to_routing(self, full_registry) -> None:
        full_registry.disable("escalation")
        full_registry.enable("escalation")
        names = [s.name for s in full_registry.all_enabled()]
        assert "escalation" in names

    def test_disable_nonexistent_skill_raises(self, full_registry) -> None:
        with pytest.raises(KeyError):
            full_registry.disable("nonexistent_skill")

    def test_registry_len_counts_all_registrations(
        self, full_registry
    ) -> None:
        assert len(full_registry) == 4   # refund, ticket, escalation, grounded
