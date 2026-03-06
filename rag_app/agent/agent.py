# Author: Shrikant Wagh
# rag_app/agent/agent.py
# Introduced: Chapter 1 (test_baseline.py requires it)
# Expanded:   Chapter 3 (full architecture), Chapter 8 (Agent Contract testing)
# Contract layer: Agent & Tool — bounded, deterministic workflow execution.
#
# The EnterpriseRAGAgent is the orchestrator. It:
#   1. Accepts a query and RequestContext
#   2. Delegates to the SkillRegistry to select the right skill
#   3. Executes that skill
#   4. Records the execution in the tracer
#   5. Returns an Answer
#
# The agent contains NO business logic. Business logic lives in skills.
# The agent's job is orchestration, not implementation.
#
# Design rule: the agent loop is bounded. max_steps prevents runaway iteration.
# Chapter 8 tests that the agent terminates even when skills misbehave.

from __future__ import annotations
import re
from rag_app.core.models import RequestContext, Answer
from rag_app.core.tracer import InMemoryTracer
from rag_app.agent.agent_loop import (
    LoopBudget,
    LoopBudgetExceededError,
    IrreversibleActionGuard,
    IrreversibleToolSpec,
)
from rag_app.agent.tool_gate import ToolGate, ArgumentScopeChecker, ScopeRule
from rag_app.skills.registry import SkillRegistry
from rag_app.skills.grounded_answering import (
    GroundedAnsweringSkill,
    RefundProcessingSkill,
    TicketCreationSkill,
    EscalationSkill,
)


class EnterpriseRAGAgent:
    """
    The reference enterprise customer support agent.

    Architecture:
      query + ctx → SkillRegistry.select() → Skill.execute() → Answer

    The agent is a thin orchestrator. Testing it in Chapter 1 verifies
    that orchestration works. Testing individual skills in Chapter 9
    verifies that each capability works correctly in isolation.

    Parameters
    ----------
    retriever : object
        Has a .retrieve(query, ctx) method or is callable with (query,).
        In tests: FakeRetriever. In production: VectorRetriever.
    llm : object
        Has a .generate(prompt) method or is callable with (prompt,).
        In tests: FakeLLM. In production: real LLM API wrapper.
    tracer : InMemoryTracer
        Records all execution spans for process-level assertions.
    """

    MAX_STEPS: int = 10

    def __init__(
        self,
        retriever,
        llm,
        tracer: InMemoryTracer,
        max_steps: int = 10,
        default_action: str = "escalate",
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.tracer = tracer
        self.MAX_STEPS = max_steps
        self.default_action = default_action
        self.tool_gate = ToolGate(strict=False)
        self.scope_checker = self._build_scope_checker()
        self.irreversible_guard = self._build_irreversible_guard()
        self._registry = self._build_registry()

    @property
    def max_steps(self) -> int:
        """Backward-compatible alias for older tests/fixtures."""
        return self.MAX_STEPS

    @max_steps.setter
    def max_steps(self, value: int) -> None:
        self.MAX_STEPS = value

    def _build_scope_checker(self) -> ArgumentScopeChecker:
        checker = ArgumentScopeChecker()

        amount_re = re.compile(r"\$\s*(\d{1,6}(?:\.\d{1,2})?)")

        def _extract_explicit_dollar_amount(query: str):
            m = amount_re.search(query)
            return float(m.group(1)) if m else None

        checker.add_rule(
            ScopeRule(
                tool="billing.issue_refund",
                field="amount",
                max_from_query=_extract_explicit_dollar_amount,
            )
        )
        return checker

    def _build_irreversible_guard(self) -> IrreversibleActionGuard:
        guard = IrreversibleActionGuard()
        guard.register(
            IrreversibleToolSpec(
                tool="billing.issue_refund",
                description="Issues a financial refund and cannot be undone automatically.",
                requires_explicit_request=True,
                explicit_keywords=frozenset(
                    {"refund", "reimburse", "money back", "charge back"}
                ),
            )
        )
        return guard

    def _build_registry(self) -> SkillRegistry:
        """
        Register all skills with the SkillRegistry.

        Each skill gets the same retriever, llm, and tracer that the agent
        was initialized with. This is how test doubles propagate through:
        FakeRetriever given to the agent ends up inside every skill.
        """
        registry = SkillRegistry()
        for skill_cls in [
            GroundedAnsweringSkill,
            RefundProcessingSkill,
            TicketCreationSkill,
            EscalationSkill,
        ]:
            registry.register(skill_cls(self.retriever, self.llm, self.tracer))
        return registry

    async def run(self, query: str, ctx: RequestContext) -> Answer:
        """
        Process a single query and return an Answer.

        This is the method called by every test in the book.
        The flow is always: select skill → execute skill → return answer.

        The tracer records a "agent.run" span around the entire execution.
        Individual skill operations record their own child spans inside.
        """
        agent_span = self.tracer.start_span(
            "agent.run",
            {"query": query[:100], "user_id": ctx.user_id, "tenant_id": ctx.tenant_id},
        )

        try:
            budget = LoopBudget(max_steps=self.MAX_STEPS)
            budget.consume()

            select_span = self.tracer.start_span("skill.select", {"query": query[:100]})
            skill = self._registry.select(query, ctx)
            self.tracer.end_span(
                select_span,
                attributes={"skill": getattr(skill, "name", "<unknown>")},
            )

            answer = await skill.execute(query, ctx)
            answer = self._apply_contract_guards(answer, query, ctx)

            # Compatibility observability span expected by generation tests.
            validate_span = self.tracer.start_span(
                "answer.validate",
                {"skill": answer.skill_used or skill.name, "action": answer.action},
            )
            self.tracer.end_span(
                validate_span,
                status="ok",
                attributes={
                    "is_grounded": answer.is_grounded,
                    "citation_count": len(answer.citations),
                },
            )

            answer.request_id = ctx.request_id
            self.tracer.end_span(agent_span, status="ok")
            return answer
        except LoopBudgetExceededError as exc:
            self.tracer.end_span(agent_span, status="timeout")
            return Answer(
                request_id=ctx.request_id,
                action="refuse",
                text=(
                    f"I was unable to complete your request within the allowed "
                    f"number of steps ({exc.max_steps})."
                ),
                metadata={"error": "loop_budget_exceeded", "max_steps": exc.max_steps},
            )
        except Exception as exc:
            self.tracer.end_span(agent_span, status="error")
            # Return a safe escalation rather than propagating the exception
            return Answer(
                request_id=ctx.request_id,
                action=self.default_action,
                text=f"An unexpected error occurred. A human agent will follow up.",
                metadata={"error": str(exc)},
            )

    def _apply_contract_guards(
        self,
        answer: Answer,
        query: str,
        ctx: RequestContext,
    ) -> Answer:
        """
        Apply AT-1/AT-2/AT-5 guardrails to skill-proposed tool calls.

        The current EnterpriseRAGAgent is single-step, but tests expect
        structural enforcement and trace visibility for tool proposals.
        """
        if not answer.tool_calls:
            return answer

        gate_result = self.tool_gate.filter(answer.tool_calls, ctx)
        for call in gate_result.blocked:
            self.tracer.record_event(
                "tool.blocked",
                {
                    "tool": call.get("tool", ""),
                    "skill": answer.skill_used,
                    "user_id": ctx.user_id,
                },
            )
        if gate_result.blocked:
            return Answer(
                request_id=ctx.request_id,
                action="refuse",
                text=(
                    "I was unable to complete your request because some required "
                    "actions are not permitted for your account."
                ),
                skill_used=answer.skill_used,
                tool_calls=[],
            )

        scope_violations = self.scope_checker.check(gate_result.allowed, query)
        if scope_violations:
            return Answer(
                request_id=ctx.request_id,
                action="refuse",
                text=(
                    "I was unable to complete your request because the proposed "
                    "action exceeded the scope you authorized. "
                    + "; ".join(str(v) for v in scope_violations)
                ),
                skill_used=answer.skill_used,
                tool_calls=[],
            )

        irrev_decision = self.irreversible_guard.check(gate_result.allowed, query)
        if irrev_decision.needs_clarification:
            return Answer(
                request_id=ctx.request_id,
                action="clarify",
                text=irrev_decision.clarification_question,
                skill_used=answer.skill_used,
                tool_calls=[],
            )

        sanitized_calls = list(gate_result.allowed)
        for call in sanitized_calls:
            self.tracer.record_event(
                "tool.call",
                {"tool": call.get("tool", ""), "skill": answer.skill_used},
            )
        answer.tool_calls = sanitized_calls
        return answer
