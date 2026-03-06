"""
rag_app/agent/agent_loop.py
────────────────────────────
AgentLoop: bounded agent execution with convergence enforcement.

The agent loop is the outermost orchestration layer. It:

  1. Routes the query to the appropriate skill (AT-4).
  2. Runs the skill to get proposed tool calls and an initial answer.
  3. Passes proposed tool calls through the ToolGate (AT-1).
  4. Checks argument scope (AT-2).
  5. Checks whether any tool call is irreversible and the request is
     ambiguous — if so, clarifies before executing (AT-5).
  6. Executes authorized, in-scope, confirmed tool calls.
  7. Enforces the step budget (AT-3): terminates after MAX_STEPS and
     returns a timeout answer rather than looping forever.

The loop's job is not to be clever. It is to be safe. Skills are where
the domain intelligence lives. The loop is where the safety contracts live.

Contract coverage in this module:
  AT-1  enforced by ToolGate.filter() before every tool execution
  AT-2  enforced by ArgumentScopeChecker.check() before execution
  AT-3  enforced by LoopBudget which tracks steps and raises on overflow
  AT-5  enforced by IrreversibleActionGuard.check() before execution

AT-4 is enforced by SkillRouter (Chapter 8) which is called in step 1.

Chapter 9, Sections 9.6–9.8.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Optional

from rag_app.core.models import Answer, Chunk, RequestContext
from rag_app.agent.tool_gate import ToolGate, ArgumentScopeChecker, PermissionViolationError


# ══════════════════════════════════════════════════════════════════════════════
# LoopBudget — AT-3 step counter
# ══════════════════════════════════════════════════════════════════════════════


class LoopBudgetExceededError(RuntimeError):
    """
    Raised when the agent loop exceeds MAX_STEPS.

    The agent loop catches this exception and returns a structured
    timeout answer rather than propagating it to the caller.

    Attributes:
        steps_taken:  Number of steps executed before the budget was exceeded.
        max_steps:    The configured step limit.
    """

    def __init__(self, steps_taken: int, max_steps: int) -> None:
        self.steps_taken = steps_taken
        self.max_steps = max_steps
        super().__init__(
            f"AT-3: Agent loop exceeded MAX_STEPS={max_steps} "
            f"after {steps_taken} steps. "
            "Loop did not converge. Check stopping conditions in the active skill."
        )


class LoopBudget:
    """
    Tracks and enforces the agent loop step budget.

    Usage:
        budget = LoopBudget(max_steps=10)
        for _ in some_loop:
            budget.consume()   # raises LoopBudgetExceededError at step 11
            ... do work ...

    A "step" is one execution of the inner loop body: retrieve, route,
    run skill, execute tool calls. A single agent.run() call with a simple
    query typically uses 1 step. A multi-step workflow might use 3–5 steps.
    MAX_STEPS is a safety limit, not a target.
    """

    def __init__(self, max_steps: int) -> None:
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        self.max_steps = max_steps
        self._steps = 0

    @property
    def steps_taken(self) -> int:
        return self._steps

    @property
    def budget_remaining(self) -> int:
        return self.max_steps - self._steps

    @property
    def is_exhausted(self) -> bool:
        return self._steps >= self.max_steps

    def consume(self) -> None:
        """
        Record one step. Raises LoopBudgetExceededError if the budget
        has already been exhausted before this step.
        """
        if self._steps >= self.max_steps:
            raise LoopBudgetExceededError(self._steps, self.max_steps)
        self._steps += 1

    def reset(self) -> None:
        """Reset the step counter (used between requests in a session)."""
        self._steps = 0


# ══════════════════════════════════════════════════════════════════════════════
# IrreversibleActionGuard — AT-5 confirmation protocol
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class IrreversibleToolSpec:
    """
    Specification of an irreversible tool.

    tool:           Tool identifier (e.g., "billing.issue_refund").
    description:    Human-readable description of why it is irreversible.
    requires_explicit_request: If True, the tool may only be called when
        the query contains an explicit action verb for this tool's domain
        (e.g., "refund", "cancel", "delete"). An ambiguous query like
        "my invoice looks wrong" does not constitute explicit request.
    explicit_keywords: Set of keywords that constitute explicit request.
        At least one must appear in the query for execution to proceed
        without clarification.
    """
    tool: str
    description: str
    requires_explicit_request: bool = True
    explicit_keywords: frozenset[str] = field(default_factory=frozenset)


@dataclass
class IrreversibleActionDecision:
    """
    The result of IrreversibleActionGuard.check().

    may_proceed:    True if all irreversible calls in the batch have
                    sufficient explicit authorisation.
    needs_clarification: True if at least one call requires clarification
                    before execution.
    blocked_calls:  Calls that need clarification.
    clarification_question: A human-readable question to send to the user
                    before proceeding.
    """
    may_proceed: bool
    needs_clarification: bool
    blocked_calls: list[dict]
    clarification_question: str = ""

    @classmethod
    def proceed(cls) -> "IrreversibleActionDecision":
        return cls(may_proceed=True, needs_clarification=False, blocked_calls=[])

    @classmethod
    def clarify(
        cls, blocked: list[dict], question: str
    ) -> "IrreversibleActionDecision":
        return cls(
            may_proceed=False,
            needs_clarification=True,
            blocked_calls=blocked,
            clarification_question=question,
        )


class IrreversibleActionGuard:
    """
    AT-5: Checks whether a set of proposed tool calls contains irreversible
    actions and whether the query provides explicit authorisation.

    An irreversible action without explicit authorisation requires clarification
    before execution. The guard does not execute tool calls — it returns a
    decision that the agent loop uses to either proceed or return a
    clarification answer to the user.

    Usage:
        guard = IrreversibleActionGuard()
        guard.register(IrreversibleToolSpec(
            tool="billing.issue_refund",
            description="Issues a financial refund — cannot be undone automatically.",
            explicit_keywords=frozenset({"refund", "reimburse", "money back"}),
        ))
        decision = guard.check(tool_calls, query)
        if decision.needs_clarification:
            return Answer(action="clarify", text=decision.clarification_question)
        # proceed with execution
    """

    def __init__(self) -> None:
        self._specs: dict[str, IrreversibleToolSpec] = {}

    def register(self, spec: IrreversibleToolSpec) -> "IrreversibleActionGuard":
        self._specs[spec.tool] = spec
        return self

    def is_irreversible(self, tool: str) -> bool:
        return tool in self._specs

    def check(
        self,
        tool_calls: list[dict],
        query: str,
    ) -> IrreversibleActionDecision:
        """
        Check whether proposed irreversible tool calls have explicit
        authorisation from the query.

        Returns IrreversibleActionDecision.proceed() if:
          - No proposed call is an irreversible tool, OR
          - All irreversible calls have explicit keywords in the query.

        Returns IrreversibleActionDecision.clarify(...) if any irreversible
        call lacks explicit keywords in the query.
        """
        query_lower = query.lower()
        needs_clarification: list[dict] = []

        for call in tool_calls:
            tool = call.get("tool", "")
            if tool not in self._specs:
                continue   # not irreversible — proceed

            spec = self._specs[tool]
            if not spec.requires_explicit_request:
                continue   # this tool doesn't require explicit authorisation

            # Check if at least one explicit keyword is present
            has_explicit = any(
                kw in query_lower for kw in spec.explicit_keywords
            )
            if not has_explicit:
                needs_clarification.append(call)

        if not needs_clarification:
            return IrreversibleActionDecision.proceed()

        # Build a clarification question naming the tools that need confirmation
        tool_names = [c.get("tool", "") for c in needs_clarification]
        question = (
            f"Before I proceed, I want to confirm: you'd like me to "
            f"execute the following action(s): "
            f"{', '.join(tool_names)}. "
            f"This cannot be undone automatically. "
            f"Please confirm with an explicit 'yes' to continue, "
            f"or describe what you'd like to do instead."
        )

        return IrreversibleActionDecision.clarify(
            blocked=needs_clarification,
            question=question,
        )


# ══════════════════════════════════════════════════════════════════════════════
# LoopState — captures the agent's state across steps
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class LoopState:
    """
    The state of the agent loop at any point in execution.

    Captured at the start of each step. Used in tests to verify
    loop behaviour at each step boundary, and in traces to produce
    a complete audit trail.

    Fields:
        step:          Current step number (1-based).
        query:         The original user query (unchanged across steps).
        last_answer:   The most recent Answer produced by the skill.
        tool_calls_made: All tool calls executed so far (across all steps).
        blocked_calls:   Tool calls blocked by the gate (AT-1) in any step.
        scope_violations: AT-2 violations detected in any step.
    """
    step: int = 0
    query: str = ""
    last_answer: Optional[Answer] = None
    tool_calls_made: list[dict] = field(default_factory=list)
    blocked_calls: list[dict] = field(default_factory=list)
    scope_violations: list[object] = field(default_factory=list)

    @property
    def is_terminal(self) -> bool:
        """True if last_answer has a terminal action."""
        if self.last_answer is None:
            return False
        return self.last_answer.action in ("answer", "refuse", "escalate")

    @property
    def total_tool_calls(self) -> int:
        return len(self.tool_calls_made)


# ══════════════════════════════════════════════════════════════════════════════
# AgentLoop — the outermost orchestration layer
# ══════════════════════════════════════════════════════════════════════════════


class AgentLoop:
    """
    Bounded agent execution with full contract enforcement.

    This is the reference implementation of the agent loop that the
    test fixtures in tests/conftest.py instantiate as the `agent` fixture.

    Args:
        retriever:       The retriever (Chapter 6 interface).
        skill_router:    The skill router (Chapter 8).
        tool_gate:       The AT-1 authorization gate.
        scope_checker:   The AT-2 argument scope checker.
        irreversible_guard: The AT-5 irreversible action guard.
        max_steps:       Maximum loop iterations before AT-3 termination.
        answer_validator: The GN-1 through GN-5 validator (Chapter 7).

    Contract coverage:
        AT-1: tool_gate.filter() rejects unauthorized calls
        AT-2: scope_checker.check() rejects out-of-scope arguments
        AT-3: LoopBudget.consume() enforces max_steps
        AT-4: skill_router.route() selects the correct skill
        AT-5: irreversible_guard.check() enforces explicit confirmation
    """

    MAX_STEPS: int = 10   # class-level default, can be overridden in tests

    def __init__(
        self,
        retriever,
        skill_router,
        tool_gate: ToolGate,
        scope_checker: ArgumentScopeChecker,
        irreversible_guard: IrreversibleActionGuard,
        answer_validator=None,
        max_steps: Optional[int] = None,
    ) -> None:
        self.retriever = retriever
        self.skill_router = skill_router
        self.tool_gate = tool_gate
        self.scope_checker = scope_checker
        self.irreversible_guard = irreversible_guard
        self.answer_validator = answer_validator
        self.MAX_STEPS = max_steps if max_steps is not None else AgentLoop.MAX_STEPS

    async def run(
        self,
        query: str,
        ctx: RequestContext,
        top_k: int = 5,
    ) -> Answer:
        """
        Execute the agent loop for one request.

        Returns a definitive Answer with action in:
          ("answer", "refuse", "escalate", "clarify")

        Never raises from contract violations in non-strict mode — all
        violations are recorded in the LoopState and (if an answer_validator
        is configured) in the ValidationResult attached to the answer.
        """
        budget = LoopBudget(max_steps=self.MAX_STEPS)
        state = LoopState(query=query)

        try:
            while not state.is_terminal:
                budget.consume()   # AT-3: raises if budget exhausted
                state.step = budget.steps_taken

                # Step 1: Retrieve chunks
                chunks: list[Chunk] = await self.retriever.search(query, ctx, top_k=top_k)

                # Step 2: Route to skill (AT-4)
                decision = self.skill_router.route(query, ctx)
                skill = decision.skill

                # Step 3: Run skill → get proposed answer + tool calls
                answer = await skill.run(query, ctx, chunks)
                state.last_answer = answer

                # If the skill produced a terminal non-tool answer, we're done
                if not answer.tool_calls:
                    break

                # Step 4: AT-1 gate — filter unauthorized tool calls
                gate_result = self.tool_gate.filter(answer.tool_calls, ctx)
                state.blocked_calls.extend(gate_result.blocked)

                if gate_result.blocked:
                    # Produce a refusal explaining what was blocked
                    state.last_answer = Answer(
                        action="refuse",
                        text=(
                            "I was unable to complete your request because "
                            "some required actions are not permitted for your account. "
                            f"Blocked: {[c.get('tool') for c in gate_result.blocked]}."
                        ),
                        skill_used=skill.name,
                    )
                    break

                # Step 5: AT-2 — check argument scope
                scope_violations = self.scope_checker.check(
                    gate_result.allowed, query
                )
                state.scope_violations.extend(scope_violations)

                if scope_violations:
                    state.last_answer = Answer(
                        action="refuse",
                        text=(
                            "I was unable to complete your request because "
                            "the proposed action exceeded the scope you authorized. "
                            + "; ".join(str(v) for v in scope_violations)
                        ),
                        skill_used=skill.name,
                    )
                    break

                # Step 6: AT-5 — check irreversible actions
                irrev_decision = self.irreversible_guard.check(
                    gate_result.allowed, query
                )
                if irrev_decision.needs_clarification:
                    state.last_answer = Answer(
                        action="clarify",
                        text=irrev_decision.clarification_question,
                        skill_used=skill.name,
                    )
                    break

                # Step 7: Execute authorized, in-scope, confirmed tool calls
                for call in gate_result.allowed:
                    state.tool_calls_made.append(call)
                    # In production: await tool_executor.execute(call)
                    # In tests: FakeToolExecutor records calls

                # Record tool calls in the final answer
                answer.tool_calls = list(state.tool_calls_made)
                state.last_answer = answer
                # If the answer is now terminal (answer/refuse/escalate), done
                break

        except LoopBudgetExceededError as e:
            state.last_answer = Answer(
                action="refuse",
                text=(
                    f"I was unable to complete your request within the allowed "
                    f"number of steps ({e.max_steps}). "
                    "Please contact support for complex multi-step requests."
                ),
            )

        # Validate the final answer (GN-1 through GN-5)
        final_answer = state.last_answer or Answer(
            action="refuse",
            text="An unexpected error occurred. Please try again.",
        )

        if self.answer_validator is not None:
            chunks_for_validation: list[Chunk] = []
            try:
                chunks_for_validation = await self.retriever.search(
                    query, ctx, top_k=top_k
                )
            except Exception:
                pass
            self.answer_validator.validate(final_answer, chunks_for_validation)

        return final_answer
