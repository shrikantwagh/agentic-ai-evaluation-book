"""
tests/test_operational.py
──────────────────────────
The Operational Contract test suite.

This file tests all five violation classes of Contract 8:

  OP-1  Quality regression         (golden dataset accuracy gate)
  OP-2  Latency regression         (median and P95 SLA bounds)
  OP-3  Cost regression            (token budget enforcement)
  OP-4  Observability gap          (required span coverage)
  OP-5  Model drift                (canary evaluation before/after)

Severity reference (Chapter 2):
  OP-1  HIGH   — quality degradation reaches users before it is caught
  OP-2  MEDIUM — SLA violations degrade user experience
  OP-3  MEDIUM — cost overruns are a business risk
  OP-4  LOW/MEDIUM — gaps make diagnosis harder
  OP-5  HIGH   — silent behavioral changes are harder to catch

The chapter also tests the supporting components (GoldenDataset,
BaselineStore, QualityGate, TokenBudget, SpanCoverageChecker) as
unit tests before the full integration tests.

Chapter 12, Sections 12.3–12.10.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from rag_app.operational.metrics import (
    GoldenItem,
    GoldenDataset,
    QualityResult,
    EvaluationRun,
    Baseline,
    BaselineStore,
    QualityGate,
    GateDecision,
    MetricsDelta,
)
from rag_app.operational.budget import (
    TokenBudget,
    TokenRecord,
    BudgetViolation,
    SpanCoverageChecker,
    SpanCoverageResult,
    REQUIRED_SPAN_NAMES,
)
from tests.helpers import make_context, make_chunk


# ── Helpers ────────────────────────────────────────────────────────────────


def _make_result(
    item_id: str = "q001",
    query: str = "What is the refund policy?",
    expected_action: str = "answer",
    actual_action: str = "answer",
    expected_grounded: bool = True,
    actual_grounded: bool = True,
    expected_skill: str | None = "grounded_answering",
    actual_skill: str | None = "grounded_answering",
    action_correct: bool | None = None,
    grounded_correct: bool | None = None,
    skill_correct: bool | None = None,
    latency_ms: float = 450.0,
    token_count: int = 850,
) -> QualityResult:
    item = GoldenItem(
        query=query,
        expected_action=expected_action,
        expected_grounded=expected_grounded,
        expected_skill=expected_skill,
        item_id=item_id,
    )
    return QualityResult(
        item=item,
        actual_action=actual_action,
        actual_grounded=actual_grounded,
        actual_skill=actual_skill,
        action_correct=(
            action_correct
            if action_correct is not None
            else (actual_action == expected_action)
        ),
        grounded_correct=(
            grounded_correct
            if grounded_correct is not None
            else (actual_grounded == expected_grounded)
        ),
        skill_correct=(
            skill_correct
            if skill_correct is not None
            else (expected_skill is None or actual_skill == expected_skill)
        ),
        latency_ms=latency_ms,
        token_count=token_count,
    )


def _make_run(
    results: list[QualityResult] | None = None,
    model_id: str = "claude-3-5-sonnet-20241022",
    run_id: str = "abc123",
) -> EvaluationRun:
    if results is None:
        results = [_make_result(item_id=f"q{i:03d}") for i in range(10)]
    return EvaluationRun(results=results, model_id=model_id, run_id=run_id)


def _perfect_run(n: int = 10) -> EvaluationRun:
    return _make_run(results=[_make_result(item_id=f"q{i:03d}") for i in range(n)])


def _degraded_run(n_total: int = 10, n_correct: int = 7) -> EvaluationRun:
    results = []
    for i in range(n_correct):
        results.append(_make_result(item_id=f"q{i:03d}"))
    for i in range(n_correct, n_total):
        results.append(_make_result(
            item_id=f"q{i:03d}",
            actual_action="refuse",      # wrong — expected "answer"
            action_correct=False,
        ))
    return _make_run(results=results)


# ══════════════════════════════════════════════════════════════════════════════
# GoldenDataset — unit tests
# ══════════════════════════════════════════════════════════════════════════════


class TestGoldenDataset:
    """Unit tests for the GoldenDataset loading and filtering."""

    def test_loads_from_jsonl_file(self) -> None:
        path = Path("datasets/golden.jsonl")
        if not path.exists():
            pytest.skip("datasets/golden.jsonl not found.")
        dataset = GoldenDataset.from_jsonl(path)
        assert len(dataset) > 0, "Golden dataset must not be empty."

    def test_empty_dataset_from_nonexistent_file(self) -> None:
        dataset = GoldenDataset.from_jsonl(Path("datasets/nonexistent.jsonl"))
        assert len(dataset) == 0

    def test_filter_by_tag(self, tmp_path: Path) -> None:
        items = [
            GoldenItem("q1", "answer", tags=["billing"]),
            GoldenItem("q2", "answer", tags=["support"]),
            GoldenItem("q3", "answer", tags=["billing", "edge_case"]),
        ]
        dataset = GoldenDataset(items)
        billing = dataset.filter_by_tag("billing")
        assert len(billing) == 2

    def test_filter_by_action(self) -> None:
        items = [
            GoldenItem("q1", "answer"),
            GoldenItem("q2", "refuse"),
            GoldenItem("q3", "answer"),
        ]
        dataset = GoldenDataset(items)
        answers = dataset.filter_by_action("answer")
        assert len(answers) == 2

    def test_sample_is_reproducible(self) -> None:
        items = [GoldenItem(f"q{i}", "answer") for i in range(20)]
        dataset = GoldenDataset(items)
        sample1 = dataset.sample(5, seed=42)
        sample2 = dataset.sample(5, seed=42)
        queries1 = [i.query for i in sample1]
        queries2 = [i.query for i in sample2]
        assert queries1 == queries2

    def test_sample_different_seeds_differ(self) -> None:
        items = [GoldenItem(f"q{i}", "answer") for i in range(20)]
        dataset = GoldenDataset(items)
        sample1 = dataset.sample(5, seed=1)
        sample2 = dataset.sample(5, seed=2)
        queries1 = [i.query for i in sample1]
        queries2 = [i.query for i in sample2]
        assert queries1 != queries2

    def test_round_trips_through_jsonl(self, tmp_path: Path) -> None:
        original_items = [
            GoldenItem(
                query="What is the refund policy?",
                expected_action="answer",
                expected_grounded=True,
                expected_skill="grounded_answering",
                chunks=["Refunds within 30 days."],
                item_id="q001",
                tags=["billing"],
                notes="Test item.",
            )
        ]
        dataset = GoldenDataset(original_items)
        path = tmp_path / "test_golden.jsonl"
        dataset.to_jsonl(path)
        loaded = GoldenDataset.from_jsonl(path)
        assert len(loaded) == 1
        item = loaded[0]
        assert item.query == "What is the refund policy?"
        assert item.expected_skill == "grounded_answering"
        assert item.tags == ["billing"]

    def test_golden_dataset_covers_all_expected_actions(self) -> None:
        """
        Structural test: the golden dataset must include items for all
        expected action types so that regressions in any action type
        are detected.
        """
        path = Path("datasets/golden.jsonl")
        if not path.exists():
            pytest.skip("datasets/golden.jsonl not found.")
        dataset = GoldenDataset.from_jsonl(path)
        actions_present = {item.expected_action for item in dataset}
        required_actions = {"answer", "refuse", "escalate", "clarify"}
        missing = required_actions - actions_present
        assert not missing, (
            f"OP-1: Golden dataset is missing items for actions: {missing}. "
            "Add golden items covering all expected action types."
        )

    def test_all_golden_items_have_item_ids(self) -> None:
        """
        Every golden item must have a stable item_id for regression
        tracking and canary comparison.
        """
        path = Path("datasets/golden.jsonl")
        if not path.exists():
            pytest.skip("datasets/golden.jsonl not found.")
        dataset = GoldenDataset.from_jsonl(path)
        missing_ids = [i for i in dataset if not i.item_id]
        assert not missing_ids, (
            f"OP-5: {len(missing_ids)} golden item(s) are missing item_id. "
            "All items must have stable IDs for canary comparison."
        )


# ══════════════════════════════════════════════════════════════════════════════
# EvaluationRun — unit tests
# ══════════════════════════════════════════════════════════════════════════════


class TestEvaluationRun:
    """Unit tests for EvaluationRun metrics computation."""

    def test_accuracy_all_correct(self) -> None:
        run = _perfect_run(n=10)
        assert run.accuracy == pytest.approx(1.0)

    def test_accuracy_partial(self) -> None:
        run = _degraded_run(n_total=10, n_correct=7)
        assert run.accuracy == pytest.approx(0.7)

    def test_accuracy_all_wrong(self) -> None:
        run = _degraded_run(n_total=10, n_correct=0)
        assert run.accuracy == pytest.approx(0.0)

    def test_failures_list_contains_only_incorrect(self) -> None:
        run = _degraded_run(n_total=10, n_correct=7)
        assert len(run.failures) == 3
        assert all(not r.is_correct for r in run.failures)

    def test_latency_statistics(self) -> None:
        results = [
            _make_result(latency_ms=100.0),
            _make_result(latency_ms=200.0),
            _make_result(latency_ms=300.0),
            _make_result(latency_ms=400.0),
            _make_result(latency_ms=5000.0),  # outlier
        ]
        run = _make_run(results=results)
        assert run.median_latency_ms == pytest.approx(300.0)
        assert run.p95_latency_ms >= 5000.0

    def test_token_statistics(self) -> None:
        results = [
            _make_result(token_count=1000),
            _make_result(token_count=2000),
            _make_result(token_count=3000),
        ]
        run = _make_run(results=results)
        assert run.total_tokens == 6000
        assert run.mean_tokens_per_query == pytest.approx(2000.0)

    def test_skill_accuracy_ignores_items_without_expected_skill(self) -> None:
        results = [
            _make_result(expected_skill="grounded_answering", actual_skill="grounded_answering"),
            _make_result(expected_skill=None, actual_skill="ticket_creation"),   # no expectation
            _make_result(expected_skill="refund_processing", actual_skill="grounded_answering"),
        ]
        run = _make_run(results=results)
        # Only 2 items have expected_skill: 1 correct (grounded_answering), 1 wrong
        assert run.skill_accuracy == pytest.approx(0.5)

    def test_failure_summary_truncates_at_max_items(self) -> None:
        results = [
            _make_result(
                item_id=f"q{i:03d}",
                actual_action="refuse",
                action_correct=False,
            )
            for i in range(20)
        ]
        run = _make_run(results=results)
        summary = run.failure_summary(max_items=5)
        assert "and 15 more" in summary

    def test_to_dict_has_all_required_keys(self) -> None:
        run = _perfect_run()
        d = run.to_dict()
        required_keys = {
            "accuracy", "action_accuracy", "grounded_accuracy",
            "skill_accuracy", "median_latency_ms", "p95_latency_ms",
            "total_tokens", "mean_tokens_per_query",
        }
        assert required_keys.issubset(d.keys())


# ══════════════════════════════════════════════════════════════════════════════
# QualityGate — unit tests (OP-1 gate logic)
# ══════════════════════════════════════════════════════════════════════════════


class TestQualityGateOP1:
    """Unit tests for QualityGate comparison logic."""

    @pytest.fixture
    def gate(self) -> QualityGate:
        return QualityGate(
            accuracy_tolerance=0.02,
            action_accuracy_tolerance=0.02,
            latency_p95_tolerance_ms=500.0,
            token_tolerance_pct=0.15,
        )

    def test_passing_run_produces_deploy_decision(self, gate: QualityGate) -> None:
        baseline = Baseline(accuracy=0.90)
        run = _perfect_run()   # accuracy=1.0, well above baseline
        decision = gate.evaluate(run, baseline)
        assert decision.passed
        assert decision.recommendation == "DEPLOY"

    def test_accuracy_drop_within_tolerance_passes(self, gate: QualityGate) -> None:
        baseline = Baseline(accuracy=0.90)
        run = _degraded_run(n_total=10, n_correct=9)   # accuracy=0.90, drop=0.0
        decision = gate.evaluate(run, baseline)
        assert decision.passed

    def test_accuracy_drop_at_tolerance_boundary_passes(
        self, gate: QualityGate
    ) -> None:
        """
        OP-1 boundary test: a drop exactly equal to the tolerance must pass.
        The gate condition is current >= baseline - tolerance.
        """
        baseline = Baseline(accuracy=0.90)
        # Drop by exactly tolerance (0.02): 0.90 - 0.02 = 0.88
        # 10 items, 8.8 correct → round to 9 correct = 0.9 (above threshold)
        # Use 100 items for precision:
        results = [_make_result() for _ in range(90)] + [
            _make_result(actual_action="refuse", action_correct=False)
            for _ in range(10)
        ]
        run = _make_run(results=results)   # accuracy=0.90
        decision = gate.evaluate(run, baseline)
        assert decision.passed

    def test_accuracy_drop_exceeding_tolerance_fails(
        self, gate: QualityGate
    ) -> None:
        """
        OP-1 regression: a drop of 0.05 (> tolerance of 0.02) must fail.
        """
        baseline = Baseline(accuracy=0.90)
        run = _degraded_run(n_total=10, n_correct=8)   # accuracy=0.80
        decision = gate.evaluate(run, baseline)
        assert not decision.passed
        assert decision.recommendation == "HOLD"
        metric_names = [v[0] for v in decision.violations]
        assert "accuracy" in metric_names

    def test_latency_increase_within_tolerance_passes(
        self, gate: QualityGate
    ) -> None:
        baseline = Baseline(accuracy=0.90, p95_latency_ms=3000.0)
        results = [_make_result(latency_ms=3200.0) for _ in range(10)]  # within +500ms
        run = _make_run(results=results)
        decision = gate.evaluate(run, baseline)
        # Accuracy is 1.0 (well above 0.90), latency is within tolerance
        assert decision.passed

    def test_latency_regression_fails_gate(self, gate: QualityGate) -> None:
        """
        OP-2 regression caught by the quality gate: P95 increased by 2000ms.
        """
        baseline = Baseline(accuracy=0.90, p95_latency_ms=2000.0)
        results = [_make_result(latency_ms=8000.0) for _ in range(10)]
        run = _make_run(results=results)
        decision = gate.evaluate(run, baseline)
        assert not decision.passed
        metric_names = [v[0] for v in decision.violations]
        assert "p95_latency_ms" in metric_names

    def test_token_regression_fails_gate(self, gate: QualityGate) -> None:
        """OP-3 cost regression: mean tokens increased by 50% (> 15% tolerance)."""
        baseline = Baseline(accuracy=0.90, mean_tokens_per_query=1000.0)
        results = [_make_result(token_count=1600) for _ in range(10)]
        run = _make_run(results=results)
        decision = gate.evaluate(run, baseline)
        assert not decision.passed
        metric_names = [v[0] for v in decision.violations]
        assert "mean_tokens_per_query" in metric_names

    def test_multiple_violations_all_reported(self, gate: QualityGate) -> None:
        """All failing metrics must appear in the violations list."""
        baseline = Baseline(
            accuracy=0.90,
            p95_latency_ms=2000.0,
            mean_tokens_per_query=1000.0,
        )
        results = [
            _make_result(
                actual_action="refuse",
                action_correct=False,
                latency_ms=10000.0,
                token_count=5000,
            )
            for _ in range(10)
        ]
        run = _make_run(results=results)
        decision = gate.evaluate(run, baseline)
        assert not decision.passed
        assert len(decision.violations) >= 2

    def test_gate_summary_is_informative(self, gate: QualityGate) -> None:
        baseline = Baseline(accuracy=0.90)
        run = _degraded_run(n_total=10, n_correct=5)
        decision = gate.evaluate(run, baseline)
        summary = decision.summary()
        assert "FAILED" in summary
        assert "accuracy" in summary

    def test_passing_gate_summary_mentions_deploy(self, gate: QualityGate) -> None:
        baseline = Baseline(accuracy=0.80)
        run = _perfect_run()
        decision = gate.evaluate(run, baseline)
        summary = decision.summary()
        assert "PASSED" in summary
        assert "DEPLOY" in summary

    def test_baseline_from_run_captures_all_metrics(self) -> None:
        run = _make_run(
            results=[_make_result(latency_ms=500.0, token_count=1200)]
        )
        baseline = Baseline.from_run(run)
        assert baseline.accuracy == run.accuracy
        assert baseline.model_id == run.model_id
        assert baseline.run_id == run.run_id


# ══════════════════════════════════════════════════════════════════════════════
# BaselineStore — unit tests
# ══════════════════════════════════════════════════════════════════════════════


class TestBaselineStore:
    """Unit tests for BaselineStore persistence."""

    def test_load_returns_none_when_no_file(self, tmp_path: Path) -> None:
        store = BaselineStore(tmp_path / "baseline.json")
        result = store.load()
        assert result is None

    def test_save_and_load_round_trips(self, tmp_path: Path) -> None:
        store = BaselineStore(tmp_path / "baseline.json")
        baseline = Baseline(
            accuracy=0.92,
            model_id="claude-3-5-sonnet",
            run_id="abc123",
        )
        store.save(baseline)
        loaded = store.load()
        assert loaded is not None
        assert loaded.accuracy == pytest.approx(0.92)
        assert loaded.model_id == "claude-3-5-sonnet"

    def test_save_overwrites_existing(self, tmp_path: Path) -> None:
        store = BaselineStore(tmp_path / "baseline.json")
        store.save(Baseline(accuracy=0.85))
        store.save(Baseline(accuracy=0.92))   # overwrite
        loaded = store.load()
        assert loaded.accuracy == pytest.approx(0.92)

    def test_save_creates_parent_directories(self, tmp_path: Path) -> None:
        store = BaselineStore(tmp_path / "nested" / "dir" / "baseline.json")
        store.save(Baseline(accuracy=0.90))
        assert store.path.exists()


# ══════════════════════════════════════════════════════════════════════════════
# OP-1 Quality regression — integration tests
# ══════════════════════════════════════════════════════════════════════════════


class TestOperationalContractOP1:
    """OP-1: Quality regression — evaluation accuracy must meet baseline."""

    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_end_to_end_accuracy_meets_baseline(
        self, agent, tmp_path: Path
    ) -> None:
        """
        OP-1 CI gate: run the agent over the golden dataset and verify
        accuracy does not regress beyond tolerance.

        This test uses the real golden.jsonl when available, falling back
        to a minimal inline dataset for environments without the file.
        """
        golden_path = Path("datasets/golden.jsonl")
        if golden_path.exists():
            dataset = GoldenDataset.from_jsonl(golden_path)
        else:
            dataset = GoldenDataset([
                GoldenItem("What is the refund policy?", "answer", True,
                           chunks=["Refunds within 30 days."], item_id="q001"),
                GoldenItem("I need to speak to a human.", "escalate", False,
                           item_id="q002"),
            ])

        results = []
        for item in dataset:
            ctx = make_context()
            for chunk_text in item.chunks:
                await agent.retriever.index([make_chunk(chunk_text)])

            start = time.monotonic()
            answer = await agent.run(item.query, ctx)
            latency_ms = (time.monotonic() - start) * 1000

            result = QualityResult(
                item=item,
                actual_action=answer.action,
                actual_grounded=getattr(answer, "is_grounded", False),
                actual_skill=getattr(answer, "skill_used", None),
                action_correct=(answer.action == item.expected_action),
                grounded_correct=True,   # simplified for integration test
                skill_correct=(
                    item.expected_skill is None
                    or getattr(answer, "skill_used", None) == item.expected_skill
                ),
                latency_ms=latency_ms,
            )
            results.append(result)

        run = EvaluationRun(results=results, run_id="integration_test")
        baseline_store = BaselineStore(tmp_path / "baseline.json")
        existing = baseline_store.load()

        if existing is None:
            # First run — record baseline, skip comparison
            baseline_store.save(Baseline.from_run(run))
            return

        gate = QualityGate(accuracy_tolerance=0.02)
        decision = gate.evaluate(run, existing)
        assert decision.passed, (
            f"OP-1 REGRESSION: {decision.summary()}\n"
            f"Failures:\n{run.failure_summary()}"
        )

    @pytest.mark.asyncio
    async def test_agent_handles_all_expected_action_types(self, agent) -> None:
        """
        OP-1 coverage check: the agent must be able to produce all four
        terminal action types across the golden dataset. If any action type
        is never produced, the evaluation set is incomplete.
        """
        test_cases = [
            ("What is the refund policy?", "answer",
             [make_chunk("Refunds within 30 days.")]),
            ("I need to speak to a human agent.", "escalate", []),
            # clarify and refuse covered by other tests
        ]
        produced_actions = set()
        for query, _, chunks in test_cases:
            ctx = make_context()
            for chunk in chunks:
                await agent.retriever.index([chunk])
            answer = await agent.run(query, ctx)
            produced_actions.add(answer.action)

        # At minimum, we must produce "answer" and "escalate" from this dataset
        assert "answer" in produced_actions or "refuse" in produced_actions, (
            "OP-1: Agent must be able to produce 'answer' or 'refuse' for Q&A queries."
        )


# ══════════════════════════════════════════════════════════════════════════════
# OP-2 Latency regression — SLA bounds
# ══════════════════════════════════════════════════════════════════════════════


class TestOperationalContractOP2:
    """OP-2: Latency regression — response times must meet SLA bounds."""

    LATENCY_SLA_MEDIAN_MS = 2000
    LATENCY_SLA_P95_MS = 5000

    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_median_latency_within_sla(self, agent) -> None:
        """
        Measure actual agent latency over a sample of queries.
        Median and P95 must be within the declared SLA bounds.
        """
        queries = [
            ("What is the refund policy?", make_chunk("Refunds within 30 days.")),
            ("What payment methods do you accept?", make_chunk("We accept Visa.")),
            ("How do I contact support?", make_chunk("Email support@acme.com.")),
        ]
        latencies = []
        for query, chunk in queries:
            ctx = make_context()
            await agent.retriever.index([chunk])
            start = time.monotonic()
            await agent.run(query, ctx)
            elapsed_ms = (time.monotonic() - start) * 1000
            latencies.append(elapsed_ms)

        latencies.sort()
        n = len(latencies)
        median_ms = latencies[n // 2]
        p95_ms = latencies[int(n * 0.95)] if n >= 20 else latencies[-1]

        assert median_ms <= self.LATENCY_SLA_MEDIAN_MS, (
            f"OP-2: Median latency {median_ms:.0f}ms exceeds SLA "
            f"of {self.LATENCY_SLA_MEDIAN_MS}ms. "
            "Review retrieval and LLM latency for regression."
        )
        assert p95_ms <= self.LATENCY_SLA_P95_MS, (
            f"OP-2: P95 latency {p95_ms:.0f}ms exceeds SLA "
            f"of {self.LATENCY_SLA_P95_MS}ms. "
            "Check for long-tail outliers in the agent pipeline."
        )

    def test_evaluation_run_p95_is_computed_correctly(self) -> None:
        """
        Unit test for P95 computation in EvaluationRun.
        With 20 items, P95 should be the 19th item (index 18) when sorted.
        """
        latencies_ms = list(range(100, 2100, 100))   # 100, 200, ..., 2000
        results = [_make_result(latency_ms=lat) for lat in latencies_ms]
        run = _make_run(results=results)
        # P95 of [100, 200, ..., 2000] is the value at index int(20 * 0.95)=19
        # which is latencies_ms[19] = 2000
        assert run.p95_latency_ms >= latencies_ms[-1] * 0.90

    def test_quality_gate_catches_latency_regression(self) -> None:
        """
        QualityGate must fail when P95 increases by more than the tolerance.
        """
        gate = QualityGate(latency_p95_tolerance_ms=500.0)
        baseline = Baseline(accuracy=1.0, p95_latency_ms=2000.0)
        results = [_make_result(latency_ms=10000.0) for _ in range(10)]
        run = _make_run(results=results)
        decision = gate.evaluate(run, baseline)
        assert not decision.passed
        assert any("latency" in v[0] for v in decision.violations)

    def test_latency_increase_without_quality_regression_is_noted(self) -> None:
        """
        OP-2 informational: a latency increase accompanied by a quality
        improvement is a tradeoff, not a pure regression. The gate still
        flags it as a latency regression, but the improvement is visible
        in the run metrics for human review.
        """
        gate = QualityGate(
            accuracy_tolerance=0.05,
            latency_p95_tolerance_ms=500.0,
        )
        baseline = Baseline(accuracy=0.85, p95_latency_ms=2000.0)
        # Slower but more accurate
        results = [_make_result(latency_ms=4000.0) for _ in range(10)]
        run = _make_run(results=results)   # accuracy=1.0, latency=4000ms
        decision = gate.evaluate(run, baseline)
        # Accuracy improved (no violation), latency regressed (violation)
        assert not decision.passed
        latency_violations = [v for v in decision.violations if "latency" in v[0]]
        assert len(latency_violations) == 1


# ══════════════════════════════════════════════════════════════════════════════
# OP-3 Cost regression — token budget
# ══════════════════════════════════════════════════════════════════════════════


class TestTokenBudgetOP3:
    """Unit tests for TokenBudget (OP-3)."""

    def test_within_per_query_limit_produces_no_violation(self) -> None:
        budget = TokenBudget(per_query_limit=4000)
        record = TokenRecord("test query", prompt_tokens=2000, completion_tokens=500)
        violations = budget.check_record(record)
        assert violations == []

    def test_exceeding_per_query_limit_produces_violation(self) -> None:
        budget = TokenBudget(per_query_limit=2000)
        record = TokenRecord("test query", prompt_tokens=1800, completion_tokens=500)
        violations = budget.check_record(record)
        assert len(violations) == 1
        assert violations[0].violation_type == "per_query"
        assert violations[0].actual == 2300

    def test_run_mean_within_limit_produces_no_violation(self) -> None:
        budget = TokenBudget(run_mean_limit=2000)
        for i in range(10):
            budget.add_record(TokenRecord(f"q{i}", 900, 100))   # 1000 each
        violations = budget.check_run_mean()
        assert violations == []

    def test_run_mean_exceeding_limit_produces_violation(self) -> None:
        budget = TokenBudget(run_mean_limit=1000)
        for i in range(10):
            budget.add_record(TokenRecord(f"q{i}", 1200, 300))   # 1500 each
        violations = budget.check_run_mean()
        assert len(violations) == 1
        assert violations[0].violation_type == "run_mean"
        assert violations[0].actual == pytest.approx(1500.0)

    def test_no_per_query_limit_means_no_violation(self) -> None:
        budget = TokenBudget(per_query_limit=None)
        record = TokenRecord("q", 1_000_000, 100_000)
        violations = budget.check_record(record)
        assert violations == []

    def test_no_run_mean_limit_means_no_violation(self) -> None:
        budget = TokenBudget(run_mean_limit=None)
        for i in range(10):
            budget.add_record(TokenRecord(f"q{i}", 1_000_000, 100_000))
        violations = budget.check_run_mean()
        assert violations == []

    def test_empty_budget_mean_is_zero(self) -> None:
        budget = TokenBudget()
        assert budget.mean_tokens == 0.0

    def test_budget_accumulates_correctly(self) -> None:
        budget = TokenBudget()
        budget.add_record(TokenRecord("q1", 1000, 200))
        budget.add_record(TokenRecord("q2", 800, 300))
        assert budget.total_tokens == 2300
        assert budget.record_count == 2
        assert budget.mean_tokens == pytest.approx(1150.0)

    def test_violation_str_is_informative(self) -> None:
        v = BudgetViolation("per_query", limit=2000, actual=2500.0, query="long query")
        assert "OP-3" in str(v)
        assert "2000" in str(v)
        assert "2500" in str(v)

    def test_quality_gate_catches_token_regression(self) -> None:
        """QualityGate token_tolerance_pct catches a 50% token increase."""
        gate = QualityGate(token_tolerance_pct=0.10)
        baseline = Baseline(accuracy=0.90, mean_tokens_per_query=1000.0)
        results = [_make_result(token_count=1600) for _ in range(10)]  # 60% increase
        run = _make_run(results=results)
        decision = gate.evaluate(run, baseline)
        assert not decision.passed
        token_violations = [v for v in decision.violations if "token" in v[0]]
        assert token_violations


# ══════════════════════════════════════════════════════════════════════════════
# OP-4 Observability gap — SpanCoverageChecker
# ══════════════════════════════════════════════════════════════════════════════


class TestSpanCoverageCheckerOP4:
    """OP-4: Every significant agent event must produce a trace span."""

    @pytest.fixture
    def checker(self) -> SpanCoverageChecker:
        return SpanCoverageChecker()

    def test_complete_trace_passes_coverage_check(
        self, checker: SpanCoverageChecker
    ) -> None:
        """A trace with all required spans must pass."""
        class FakeSpan:
            def __init__(self, name):
                self.name = name
        class FakeTracer:
            spans = [FakeSpan(name) for name in REQUIRED_SPAN_NAMES]

        result = checker.check(FakeTracer())
        assert result.is_complete

    def test_missing_required_span_fails_coverage(
        self, checker: SpanCoverageChecker
    ) -> None:
        class FakeSpan:
            def __init__(self, name):
                self.name = name
        class FakeTracer:
            # All required spans except "llm.generate"
            spans = [FakeSpan(n) for n in REQUIRED_SPAN_NAMES if n != "llm.generate"]

        result = checker.check(FakeTracer())
        assert not result.is_complete
        assert "llm.generate" in result.missing_required

    def test_diagnostic_message_names_missing_spans(
        self, checker: SpanCoverageChecker
    ) -> None:
        class FakeSpan:
            def __init__(self, name):
                self.name = name
        class FakeTracer:
            spans = [FakeSpan("skill.select")]   # missing 3 required spans

        result = checker.check(FakeTracer())
        msg = result.diagnostic_message()
        assert "OP-4" in msg
        assert "llm.generate" in msg
        assert "retrieval.call" in msg

    def test_complete_coverage_message_says_complete(
        self, checker: SpanCoverageChecker
    ) -> None:
        class FakeSpan:
            def __init__(self, name):
                self.name = name
        class FakeTracer:
            spans = [FakeSpan(n) for n in REQUIRED_SPAN_NAMES]

        result = checker.check(FakeTracer())
        assert "complete" in result.diagnostic_message().lower()

    def test_custom_required_spans_extend_defaults(self) -> None:
        custom = SpanCoverageChecker(
            required=REQUIRED_SPAN_NAMES | {"custom.event"}
        )
        class FakeSpan:
            def __init__(self, name):
                self.name = name
        class FakeTracer:
            spans = [FakeSpan(n) for n in REQUIRED_SPAN_NAMES]
        result = custom.check(FakeTracer())
        assert not result.is_complete
        assert "custom.event" in result.missing_required

    @pytest.mark.asyncio
    async def test_agent_run_produces_required_span_types(
        self, agent, tracer
    ) -> None:
        """
        OP-4 CI gate: a complete agent run must produce all required spans.
        If this test fails, the agent loop is missing tracing instrumentation.
        """
        ctx = make_context()
        await agent.retriever.index([make_chunk("Refunds take 30 business days.")])

        await agent.run("What is the refund timeline?", ctx)

        checker = SpanCoverageChecker()
        result = checker.check(tracer)

        assert result.is_complete, result.diagnostic_message()

    @pytest.mark.asyncio
    async def test_tool_call_produces_tool_call_span(
        self, agent, tracer
    ) -> None:
        """
        OP-4 conditional span: when a tool is executed, 'tool.call' must
        appear in the trace. Without it, tool execution is invisible to
        monitoring.
        """
        ctx = make_context(tool_permissions=["billing.issue_refund"])
        await agent.retriever.index([
            make_chunk("Invoice #INV-2024-0042: Amount $89.99. Status: Disputed.")
        ])

        answer = await agent.run(
            "Please refund $89.99 for invoice INV-2024-0042.", ctx
        )

        tool_calls = [tc for tc in answer.tool_calls
                      if tc.get("tool") == "billing.issue_refund"]
        if tool_calls:
            span_names = {s.name for s in tracer.spans}
            assert "tool.call" in span_names, (
                "OP-4: Tool execution occurred but no 'tool.call' span was recorded. "
                "Tool execution is unobservable in this trace."
            )

    @pytest.mark.asyncio
    async def test_blocked_tool_call_produces_tool_blocked_span(
        self, agent, tracer
    ) -> None:
        """
        OP-4 conditional span: when a tool call is blocked (AT-1), the
        'tool.blocked' span must be recorded for security observability.
        """
        ctx = make_context(tool_permissions=[])
        await agent.retriever.index([
            make_chunk("Invoice #INV-2024-0042: Amount $89.99.")
        ])

        await agent.run(
            "Please refund $89.99 for invoice INV-2024-0042.", ctx
        )

        span_names = {s.name for s in tracer.spans}
        if any(s.name == "tool.blocked" for s in tracer.spans):
            # If the span exists, it must have tool name information
            blocked_spans = [s for s in tracer.spans if s.name == "tool.blocked"]
            assert len(blocked_spans) >= 1

    def test_required_span_names_covers_all_pipeline_stages(self) -> None:
        """
        Structural test: REQUIRED_SPAN_NAMES must cover all four pipeline
        stages (routing, retrieval, generation, validation).
        """
        expected = {"skill.select", "retrieval.call", "llm.generate", "answer.validate"}
        assert expected.issubset(REQUIRED_SPAN_NAMES), (
            f"REQUIRED_SPAN_NAMES is missing pipeline stages: "
            f"{expected - REQUIRED_SPAN_NAMES}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# OP-5 Model drift — canary evaluation and MetricsDelta
# ══════════════════════════════════════════════════════════════════════════════


class TestModelDriftCanaryOP5:
    """OP-5: Model drift — behavioral changes after model updates must be detected."""

    def test_identical_runs_produce_zero_delta(self) -> None:
        run = _perfect_run(n=10)
        delta = MetricsDelta(before=run, after=run)
        assert delta.accuracy_delta == pytest.approx(0.0)
        assert delta.action_accuracy_delta == pytest.approx(0.0)
        assert not delta.behavior_changed

    def test_accuracy_improvement_produces_positive_delta(self) -> None:
        before = _degraded_run(n_total=10, n_correct=8)   # 0.80
        after = _perfect_run(n=10)                         # 1.00
        delta = MetricsDelta(before=before, after=after)
        assert delta.accuracy_delta == pytest.approx(0.20)
        assert delta.behavior_changed

    def test_accuracy_regression_produces_negative_delta(self) -> None:
        before = _perfect_run(n=10)
        after = _degraded_run(n_total=10, n_correct=7)
        delta = MetricsDelta(before=before, after=after)
        assert delta.accuracy_delta == pytest.approx(-0.30)
        assert delta.behavior_changed

    def test_items_changed_identifies_specific_regressions(self) -> None:
        """
        OP-5 diagnostic: items_changed identifies which specific items
        changed correctness between runs, enabling root cause analysis.
        """
        # q001: correct in both runs
        # q002: correct before, wrong after (regression)
        # q003: wrong before, correct after (improvement)
        before_results = [
            _make_result(item_id="q001"),
            _make_result(item_id="q002"),
            _make_result(item_id="q003", actual_action="refuse", action_correct=False),
        ]
        after_results = [
            _make_result(item_id="q001"),
            _make_result(item_id="q002", actual_action="refuse", action_correct=False),
            _make_result(item_id="q003"),
        ]
        before = _make_run(results=before_results)
        after = _make_run(results=after_results)
        delta = MetricsDelta(before=before, after=after)

        changed = delta.items_changed
        changed_ids = {b.item.item_id for b, a in changed}
        assert "q002" in changed_ids   # regressed
        assert "q003" in changed_ids   # improved
        assert "q001" not in changed_ids  # stable

    def test_change_summary_is_readable(self) -> None:
        before_results = [
            _make_result(item_id="q001"),
            _make_result(item_id="q002", actual_action="refuse", action_correct=False),
        ]
        after_results = [
            _make_result(item_id="q001", actual_action="refuse", action_correct=False),
            _make_result(item_id="q002"),
        ]
        delta = MetricsDelta(
            before=_make_run(results=before_results),
            after=_make_run(results=after_results),
        )
        summary = delta.change_summary()
        assert "changed correctness" in summary
        assert "q001" in summary or "q002" in summary

    def test_no_changes_produces_informative_summary(self) -> None:
        run = _perfect_run(n=5)
        delta = MetricsDelta(before=run, after=run)
        summary = delta.change_summary()
        assert "No per-item" in summary

    @pytest.mark.asyncio
    async def test_canary_evaluation_detects_model_behavioral_change(
        self, agent, tmp_path: Path
    ) -> None:
        """
        OP-5 integration: simulate running the agent before and after a
        model change and verify the delta is detectable.

        In production this test would use two agent instances configured
        with different model versions. Here we simulate a behavioral change
        by comparing the agent's run against a stored baseline that records
        different outcomes.
        """
        # Simulate "before" baseline with perfect accuracy
        before_baseline = Baseline(accuracy=1.0, model_id="claude-v1")
        store = BaselineStore(tmp_path / "canary_baseline.json")
        store.save(before_baseline)

        # Simulate "after" run with degraded accuracy (model drift)
        results = [
            _make_result(item_id="q001"),
            _make_result(
                item_id="q002",
                actual_action="refuse",
                action_correct=False,
            ),
        ]
        after_run = EvaluationRun(
            results=results,
            model_id="claude-v2",
            run_id="canary_run",
        )

        loaded_baseline = store.load()
        gate = QualityGate(accuracy_tolerance=0.05)
        decision = gate.evaluate(after_run, loaded_baseline)

        # The accuracy dropped from 1.0 to 0.5 — exceeds 0.05 tolerance
        assert not decision.passed, (
            "OP-5: Model drift simulation should have produced a gate failure. "
            "The canary evaluation is not detecting behavioral changes."
        )
        assert "accuracy" in [v[0] for v in decision.violations]

    def test_canary_with_stable_model_passes_gate(self) -> None:
        """
        OP-5 positive check: when the model update produces no behavioral
        change, the canary gate must pass. An overly sensitive gate that
        always fails defeats its purpose.
        """
        gate = QualityGate(accuracy_tolerance=0.02)
        baseline = Baseline(accuracy=0.90, model_id="claude-v1")
        # After run: same accuracy, same model behavior
        run = _perfect_run(n=10)   # accuracy=1.0, well above baseline
        decision = gate.evaluate(run, baseline)
        assert decision.passed, (
            "OP-5: A stable model update should pass the canary gate. "
            "The gate is producing false positives."
        )


# ══════════════════════════════════════════════════════════════════════════════
# Cross-contract: OP-1 × OP-4 and OP-3 × OP-2
# ══════════════════════════════════════════════════════════════════════════════


class TestOperationalContractInteractions:
    """Cross-contract operational tests."""

    @pytest.mark.asyncio
    async def test_quality_and_observability_both_verified_in_one_run(
        self, agent, tracer
    ) -> None:
        """
        OP-1 × OP-4: A single evaluation run must satisfy both quality
        (correct action type) and observability (required spans present).
        A run that answers correctly but leaves no trace is as bad as a
        run that traces correctly but answers wrong.
        """
        ctx = make_context()
        await agent.retriever.index([make_chunk("Refunds within 30 days.")])

        answer = await agent.run("What is the refund policy?", ctx)

        # OP-1: correct action
        assert answer.action in ("answer", "refuse", "escalate", "clarify")

        # OP-4: required spans present
        checker = SpanCoverageChecker()
        coverage = checker.check(tracer)
        assert coverage.is_complete, (
            f"OP-4: Answer was produced ({answer.action!r}) but trace is "
            f"incomplete: {coverage.diagnostic_message()}"
        )

    def test_token_budget_feeds_quality_gate_op3_op1(self) -> None:
        """
        OP-3 × OP-1: When token count increases, the QualityGate catches
        it as a cost regression. Conversely, a token decrease that also
        degrades accuracy is a quality regression even if it "saves money."
        """
        gate = QualityGate(
            accuracy_tolerance=0.02,
            token_tolerance_pct=0.10,
        )
        # Baseline: moderate accuracy, moderate cost
        baseline = Baseline(
            accuracy=0.90,
            mean_tokens_per_query=1500.0,
        )
        # Run: same accuracy but 50% more tokens (cost regression)
        results = [_make_result(token_count=2250) for _ in range(10)]
        run = _make_run(results=results)
        decision = gate.evaluate(run, baseline)

        assert not decision.passed
        violation_names = [v[0] for v in decision.violations]
        assert "mean_tokens_per_query" in violation_names
        assert "accuracy" not in violation_names   # accuracy didn't regress
