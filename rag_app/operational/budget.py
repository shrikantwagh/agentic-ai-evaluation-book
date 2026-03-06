"""
rag_app/operational/budget.py
──────────────────────────────
Token budget tracking (OP-3) and observability span verification (OP-4).

OP-3: Token/cost regressions
──────────────────────────────
The TokenBudget tracks token consumption per query and across a run,
comparing against configured upper bounds. Token overruns are cost
regressions — they don't degrade quality, but they create unbudgeted
API expense that compounds at scale.

The budget enforces two levels:
  per_query_limit:  Maximum tokens for a single agent.run() call.
                    Catches single-query blowouts (e.g., a skill that
                    requests enormous context windows).
  run_mean_limit:   Maximum mean tokens across all queries in an eval run.
                    Catches systematic increases that are small per-query
                    but significant at volume.

OP-4: Observability gaps
─────────────────────────
The SpanCoverageChecker verifies that an agent run produces the expected
set of span types in the InMemoryTracer. A span type that is absent from
the trace represents an observability gap: when a production failure occurs
in that component, there will be no trace evidence to diagnose it.

Required spans for a complete trace:
  "skill.select"    — which skill handled the query
  "retrieval.call"  — retrieval was attempted
  "llm.generate"    — the LLM was called
  "answer.validate" — the answer validation ran

Optional spans (present only when the event occurred):
  "tool.call"       — a tool was invoked
  "tool.blocked"    — a tool call was blocked (AT-1)
  "skill.fallback"  — routing fell back to the default skill

Chapter 12, Sections 12.5–12.6.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ══════════════════════════════════════════════════════════════════════════════
# TokenBudget — OP-3
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class TokenRecord:
    """Token consumption record for one agent.run() call."""
    query: str
    prompt_tokens: int
    completion_tokens: int
    item_id: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class BudgetViolation:
    """One token budget violation."""
    violation_type: str    # "per_query" | "run_mean"
    limit: int
    actual: float
    query: str = ""

    def __str__(self) -> str:
        if self.violation_type == "per_query":
            return (
                f"OP-3 per-query budget exceeded: limit={self.limit}, "
                f"actual={int(self.actual)} tokens. "
                f"Query: {self.query[:60]!r}"
            )
        return (
            f"OP-3 run-mean budget exceeded: limit={self.limit}, "
            f"actual={self.actual:.1f} mean tokens/query."
        )


class TokenBudget:
    """
    Tracks token consumption and checks against configured limits.

    Args:
        per_query_limit:  Maximum tokens for a single query. None = no limit.
        run_mean_limit:   Maximum mean tokens across the evaluation run. None = no limit.

    Usage in tests:
        budget = TokenBudget(per_query_limit=4000, run_mean_limit=2000)
        for item in golden_dataset:
            answer = await agent.run(item.query, ctx)
            record = TokenRecord(
                query=item.query,
                prompt_tokens=answer.prompt_tokens,
                completion_tokens=answer.completion_tokens,
            )
            per_query_violations = budget.check_record(record)
            budget.add_record(record)

        run_violations = budget.check_run_mean()
        all_violations = per_query_violations + run_violations
    """

    def __init__(
        self,
        per_query_limit: Optional[int] = None,
        run_mean_limit: Optional[int] = None,
    ) -> None:
        self.per_query_limit = per_query_limit
        self.run_mean_limit = run_mean_limit
        self._records: list[TokenRecord] = []

    def add_record(self, record: TokenRecord) -> None:
        self._records.append(record)

    def check_record(self, record: TokenRecord) -> list[BudgetViolation]:
        """Check one record against per-query limit. Return violations."""
        violations = []
        if (
            self.per_query_limit is not None
            and record.total_tokens > self.per_query_limit
        ):
            violations.append(BudgetViolation(
                violation_type="per_query",
                limit=self.per_query_limit,
                actual=record.total_tokens,
                query=record.query,
            ))
        return violations

    def check_run_mean(self) -> list[BudgetViolation]:
        """Check the mean across all accumulated records against run_mean_limit."""
        if not self._records or self.run_mean_limit is None:
            return []
        mean = sum(r.total_tokens for r in self._records) / len(self._records)
        if mean > self.run_mean_limit:
            return [BudgetViolation(
                violation_type="run_mean",
                limit=self.run_mean_limit,
                actual=mean,
            )]
        return []

    @property
    def total_tokens(self) -> int:
        return sum(r.total_tokens for r in self._records)

    @property
    def mean_tokens(self) -> float:
        if not self._records:
            return 0.0
        return self.total_tokens / len(self._records)

    @property
    def max_tokens(self) -> int:
        if not self._records:
            return 0
        return max(r.total_tokens for r in self._records)

    @property
    def record_count(self) -> int:
        return len(self._records)


# ══════════════════════════════════════════════════════════════════════════════
# SpanCoverageChecker — OP-4
# ══════════════════════════════════════════════════════════════════════════════


# The canonical set of span names that must be present in every agent run trace.
# These represent the minimum observability coverage required to diagnose
# production failures. A trace missing any of these spans cannot be used to
# identify where the agent failed.
REQUIRED_SPAN_NAMES: frozenset[str] = frozenset({
    "skill.select",     # which skill was selected to handle the query
    "retrieval.call",   # retrieval was called (even if 0 chunks returned)
    "llm.generate",     # the LLM was called (the generation step)
    "answer.validate",  # the AnswerValidator ran on the response
})

# Span names that are expected when specific events occur.
# These are checked conditionally based on what the agent did.
CONDITIONAL_SPAN_NAMES: dict[str, str] = {
    "tool.call":     "A tool was executed by the agent loop.",
    "tool.blocked":  "A tool call was blocked by the ToolGate (AT-1).",
    "skill.fallback": "The router fell back to the default grounded-answering skill.",
}


@dataclass
class SpanCoverageResult:
    """
    Result of checking span coverage for one agent run.

    missing_required:  Required span names that were not found.
    present_spans:     All span names found in the trace.
    is_complete:       True if all required spans are present.
    """
    missing_required: set[str]
    present_spans: set[str]

    @property
    def is_complete(self) -> bool:
        return len(self.missing_required) == 0

    def diagnostic_message(self) -> str:
        if self.is_complete:
            return "Span coverage complete."
        return (
            f"OP-4 VIOLATION: {len(self.missing_required)} required span(s) missing: "
            f"{sorted(self.missing_required)}. "
            f"Observed spans: {sorted(self.present_spans)}. "
            "Add tracing instrumentation to the missing event types."
        )


class SpanCoverageChecker:
    """
    Verifies that an agent run trace contains all required span types.

    Usage:
        checker = SpanCoverageChecker()
        result = checker.check(tracer)
        assert result.is_complete, result.diagnostic_message()

    Custom required spans:
        checker = SpanCoverageChecker(
            required=REQUIRED_SPAN_NAMES | {"custom.event"}
        )
    """

    def __init__(
        self,
        required: frozenset[str] = REQUIRED_SPAN_NAMES,
    ) -> None:
        self.required = required

    def check(self, tracer) -> SpanCoverageResult:
        """
        Check span coverage for the spans in tracer.

        Args:
            tracer: An InMemoryTracer (or any object with a .spans attribute
                    where each span has a .name property).
        """
        present = {s.name for s in tracer.spans}
        missing = self.required - present
        return SpanCoverageResult(
            missing_required=missing,
            present_spans=present,
        )

    def check_conditional(
        self,
        tracer,
        expected_tool_calls: bool = False,
        expected_blocked_calls: bool = False,
        expected_fallback: bool = False,
    ) -> list[str]:
        """
        Check that conditional spans are present when their conditions hold.

        Returns a list of diagnostic messages for missing conditional spans.
        """
        present = {s.name for s in tracer.spans}
        issues = []

        if expected_tool_calls and "tool.call" not in present:
            issues.append(
                "OP-4: tool.call span missing but tool execution was expected."
            )
        if expected_blocked_calls and "tool.blocked" not in present:
            issues.append(
                "OP-4: tool.blocked span missing but blocked tool calls were expected."
            )
        if expected_fallback and "skill.fallback" not in present:
            issues.append(
                "OP-4: skill.fallback span missing but routing fallback was expected."
            )
        return issues
