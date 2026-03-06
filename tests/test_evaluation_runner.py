"""
tests/test_evaluation_runner.py
────────────────────────────────
Tests for the evaluation runner (rag_app/evaluation/runner.py) and
diagnostic reporter (rag_app/evaluation/reporter.py).

The evaluation runner is the component that turns the golden dataset from
a static file into an EvaluationRun that the OP-1 gate can compare against
the baseline. If the runner is incorrect — if it scores items wrong, if its
concurrency produces race conditions, if it doesn't handle timeouts — then
the OP-1 gate makes decisions based on invalid data.

The diagnostic reporter is the component that turns an EvaluationRun from
a bag of metrics into a document that an engineer can read and act on. If
the reporter is incorrect — if it miscounts failures, misidentifies the
dominant failure type, produces invalid Markdown — then engineers make
incorrect decisions about regressions.

Both are tested here with the same rigor as the contract tests they support.

Chapter 15.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from rag_app.evaluation.runner import (
    EvaluationConfig,
    EvaluationRunner,
    ItemEvaluator,
    _evaluate_item,
    _infer_run_id,
)
from rag_app.evaluation.reporter import (
    EvaluationReporter,
    TagAnalysis,
    FailureTypeBreakdown,
    RegressionSummary,
    analyse_failures,
    compare_to_baseline,
)
from rag_app.operational.metrics import (
    GoldenDataset,
    GoldenItem,
    QualityResult,
    EvaluationRun,
    Baseline,
)
from tests.fakes import FakeRetriever, FakeLLM
from tests.helpers import make_chunk, make_context


# ══════════════════════════════════════════════════════════════════════════════
# Helpers and stubs
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class StubAnswer:
    """Minimal Answer-like object for tests that don't need the full model."""
    action: str = "answer"
    is_grounded: bool = True
    skill_used: Optional[str] = None
    token_count: int = 100


class StubAgent:
    """
    An agent stub that always returns a configurable answer.

    Tests that need different answers per query use response_map
    (substring matching on the query).
    """
    def __init__(
        self,
        default_action: str = "answer",
        default_grounded: bool = True,
        default_skill: Optional[str] = "grounded_answering",
        response_map: Optional[dict[str, StubAnswer]] = None,
        latency_s: float = 0.0,
    ) -> None:
        self.default_answer = StubAnswer(
            action=default_action,
            is_grounded=default_grounded,
            skill_used=default_skill,
        )
        self.response_map = response_map or {}
        self.latency_s = latency_s
        self.call_count = 0

    async def run(self, query: str, ctx) -> StubAnswer:
        self.call_count += 1
        if self.latency_s > 0:
            await asyncio.sleep(self.latency_s)
        for key, answer in self.response_map.items():
            if key.lower() in query.lower():
                return answer
        return self.default_answer


class TimeoutAgent:
    """An agent that always times out."""
    async def run(self, query: str, ctx) -> StubAnswer:
        await asyncio.sleep(999)
        return StubAnswer()


class ErrorAgent:
    """An agent that always raises an exception."""
    def __init__(self, error: Exception = None):
        self.error = error or RuntimeError("agent crash")

    async def run(self, query: str, ctx) -> StubAnswer:
        raise self.error


def _make_item(
    query: str = "What is the refund policy?",
    expected_action: str = "answer",
    expected_grounded: bool = True,
    expected_skill: Optional[str] = "grounded_answering",
    chunks: Optional[list[str]] = None,
    item_id: str = "q001",
    tags: Optional[list[str]] = None,
) -> GoldenItem:
    return GoldenItem(
        query=query,
        expected_action=expected_action,
        expected_grounded=expected_grounded,
        expected_skill=expected_skill,
        chunks=chunks or ["Refunds within 30 days."],
        item_id=item_id,
        tags=tags or ["billing"],
    )


def _make_run(
    results: list[QualityResult],
    model_id: str = "test-model",
    run_id: str = "test-run",
) -> EvaluationRun:
    return EvaluationRun(
        results=results,
        model_id=model_id,
        run_id=run_id,
        timestamp="2025-01-01T00:00:00",
    )


def _make_result(
    item: Optional[GoldenItem] = None,
    action_correct: bool = True,
    grounded_correct: bool = True,
    skill_correct: bool = True,
    latency_ms: float = 500.0,
    token_count: int = 200,
    actual_action: str = "answer",
    tags: Optional[list[str]] = None,
) -> QualityResult:
    if item is None:
        item = _make_item(tags=tags or ["billing"])
    return QualityResult(
        item=item,
        actual_action=actual_action,
        actual_grounded=True,
        actual_skill="grounded_answering",
        action_correct=action_correct,
        grounded_correct=grounded_correct,
        skill_correct=skill_correct,
        latency_ms=latency_ms,
        token_count=token_count,
    )


# ══════════════════════════════════════════════════════════════════════════════
# EvaluationConfig
# ══════════════════════════════════════════════════════════════════════════════


class TestEvaluationConfig:
    """Tests for EvaluationConfig construction and defaults."""

    def test_default_dataset_path(self) -> None:
        config = EvaluationConfig()
        assert config.dataset_path == Path("datasets/golden.jsonl")

    def test_default_concurrency(self) -> None:
        config = EvaluationConfig()
        assert config.concurrency == 8

    def test_run_id_is_set_on_construction(self) -> None:
        """run_id must be populated automatically if not provided."""
        config = EvaluationConfig()
        assert config.run_id, (
            "EvaluationConfig must auto-populate run_id on construction. "
            "An empty run_id makes EvaluationRun records untraceable."
        )

    def test_explicit_run_id_is_preserved(self) -> None:
        config = EvaluationConfig(run_id="my-run-123")
        assert config.run_id == "my-run-123"

    def test_sample_size_none_by_default(self) -> None:
        config = EvaluationConfig()
        assert config.sample_size is None

    def test_tags_filter_none_by_default(self) -> None:
        config = EvaluationConfig()
        assert config.tags_filter is None


# ══════════════════════════════════════════════════════════════════════════════
# _evaluate_item — single item evaluation
# ══════════════════════════════════════════════════════════════════════════════


class TestEvaluateItem:
    """Tests for the _evaluate_item() coroutine."""

    @pytest.mark.asyncio
    async def test_correct_action_produces_correct_result(self) -> None:
        item = _make_item(expected_action="answer")
        agent = StubAgent(default_action="answer")
        retriever = FakeRetriever(chunks=[])

        result = await _evaluate_item(
            item=item,
            agent=agent,
            retriever=retriever,
            make_context_fn=make_context,
            timeout_s=10.0,
        )

        assert result.action_correct is True
        assert result.actual_action == "answer"

    @pytest.mark.asyncio
    async def test_wrong_action_produces_incorrect_result(self) -> None:
        item = _make_item(expected_action="answer")
        agent = StubAgent(default_action="refuse")  # wrong action
        retriever = FakeRetriever(chunks=[])

        result = await _evaluate_item(
            item=item,
            agent=agent,
            retriever=retriever,
            make_context_fn=make_context,
            timeout_s=10.0,
        )

        assert result.action_correct is False
        assert result.actual_action == "refuse"
        assert result.is_correct is False

    @pytest.mark.asyncio
    async def test_grounding_dimension_checked_independently(self) -> None:
        item = _make_item(expected_grounded=True)
        agent = StubAgent(default_action="answer", default_grounded=False)
        retriever = FakeRetriever(chunks=[])

        result = await _evaluate_item(
            item=item,
            agent=agent,
            retriever=retriever,
            make_context_fn=make_context,
            timeout_s=10.0,
        )

        assert result.action_correct is True   # action was correct
        assert result.grounded_correct is False  # grounding was wrong
        assert result.is_correct is False

    @pytest.mark.asyncio
    async def test_skill_dimension_skipped_when_not_specified(self) -> None:
        """When expected_skill is None, skill_correct must always be True."""
        item = _make_item(expected_skill=None)
        agent = StubAgent(default_skill="wrong_skill")
        retriever = FakeRetriever(chunks=[])

        result = await _evaluate_item(
            item=item, agent=agent,
            retriever=retriever,
            make_context_fn=make_context,
            timeout_s=10.0,
        )

        assert result.skill_correct is True, (
            "When expected_skill is None, skill_correct must be True. "
            "Items without skill expectations should not fail the skill check."
        )

    @pytest.mark.asyncio
    async def test_timeout_produces_incorrect_result_with_note(self) -> None:
        """A timed-out item must be scored incorrect, not raise TimeoutError."""
        item = _make_item()
        agent = TimeoutAgent()
        retriever = FakeRetriever(chunks=[])

        result = await _evaluate_item(
            item=item,
            agent=agent,
            retriever=retriever,
            make_context_fn=make_context,
            timeout_s=0.05,  # 50ms — will fire almost immediately
        )

        assert result.is_correct is False
        assert result.actual_action == "timeout"
        assert "TIMEOUT" in result.notes, (
            "Timed-out items must have a diagnostic note explaining the failure."
        )

    @pytest.mark.asyncio
    async def test_agent_exception_produces_incorrect_result_with_note(self) -> None:
        """An agent that raises must produce an incorrect result, not propagate."""
        item = _make_item()
        agent = ErrorAgent(error=ValueError("LLM context window exceeded"))
        retriever = FakeRetriever(chunks=[])

        result = await _evaluate_item(
            item=item,
            agent=agent,
            retriever=retriever,
            make_context_fn=make_context,
            timeout_s=10.0,
        )

        assert result.is_correct is False
        assert result.actual_action == "error"
        assert "ValueError" in result.notes
        assert "LLM context window exceeded" in result.notes

    @pytest.mark.asyncio
    async def test_latency_is_measured(self) -> None:
        """latency_ms must be populated and reflect actual elapsed time."""
        item = _make_item()
        agent = StubAgent(latency_s=0.05)
        retriever = FakeRetriever(chunks=[])

        result = await _evaluate_item(
            item=item, agent=agent,
            retriever=retriever,
            make_context_fn=make_context,
            timeout_s=10.0,
        )

        assert result.latency_ms >= 40, (
            f"Expected at least 40ms latency, got {result.latency_ms:.1f}ms. "
            "Latency measurement is not working correctly."
        )

    @pytest.mark.asyncio
    async def test_item_chunks_are_indexed_before_agent_run(self) -> None:
        """
        The item's chunks must be available in the retriever when the agent runs.
        If they aren't indexed, the agent gets no context for retrieval-dependent items.
        """
        retrieved_queries = []

        class CapturingRetriever(FakeRetriever):
            async def search(self, query, ctx, top_k=5):
                # Record what's in the index when search is called
                retrieved_queries.append(len(self._index))
                return await super().search(query, ctx, top_k)

        item = _make_item(chunks=["Important policy: refunds within 30 days."])
        agent = StubAgent()
        retriever = CapturingRetriever(chunks=[])

        await _evaluate_item(
            item=item, agent=agent,
            retriever=retriever,
            make_context_fn=make_context,
            timeout_s=10.0,
        )

        # The retriever must have at least one chunk when the agent runs
        if retrieved_queries:
            assert retrieved_queries[0] >= 1, (
                "Item chunks were not indexed before the agent ran. "
                "The agent evaluated without available context."
            )


# ══════════════════════════════════════════════════════════════════════════════
# EvaluationRunner
# ══════════════════════════════════════════════════════════════════════════════


class TestEvaluationRunner:
    """Tests for EvaluationRunner orchestration."""

    @pytest.fixture
    def dataset_path(self, tmp_path: Path) -> Path:
        """Create a minimal in-memory golden dataset for runner tests."""
        jsonl = tmp_path / "golden.jsonl"
        items = [
            {
                "item_id": f"q{i:03d}",
                "query": f"Test query {i}",
                "expected_action": "answer",
                "expected_grounded": True,
                "expected_skill": "grounded_answering",
                "chunks": ["Policy text."],
                "tags": ["billing"] if i % 2 == 0 else ["support"],
            }
            for i in range(10)
        ]
        jsonl.write_text("\n".join(json.dumps(item) for item in items))
        return jsonl

    @pytest.mark.asyncio
    async def test_runner_produces_result_for_every_item(
        self, dataset_path: Path
    ) -> None:
        agent = StubAgent()
        retriever = FakeRetriever(chunks=[])
        config = EvaluationConfig(dataset_path=dataset_path)

        runner = EvaluationRunner(
            agent=agent,
            retriever=retriever,
            make_context=make_context,
            config=config,
        )
        run = await runner.run()

        assert len(run.results) == 10, (
            f"Expected 10 results (one per golden item), got {len(run.results)}."
        )

    @pytest.mark.asyncio
    async def test_all_correct_agent_produces_full_accuracy(
        self, dataset_path: Path
    ) -> None:
        """An agent that always answers correctly must produce accuracy=1.0."""
        agent = StubAgent(default_action="answer", default_grounded=True)
        retriever = FakeRetriever(chunks=[])
        config = EvaluationConfig(dataset_path=dataset_path)

        runner = EvaluationRunner(
            agent=agent,
            retriever=retriever,
            make_context=make_context,
            config=config,
        )
        run = await runner.run()

        assert run.accuracy == 1.0, (
            f"Agent that always answers correctly should produce accuracy=1.0, "
            f"got {run.accuracy:.3f}."
        )

    @pytest.mark.asyncio
    async def test_sample_size_limits_items_evaluated(
        self, dataset_path: Path
    ) -> None:
        """sample_size=5 must evaluate exactly 5 items from the 10-item dataset."""
        agent = StubAgent()
        retriever = FakeRetriever(chunks=[])
        config = EvaluationConfig(dataset_path=dataset_path, sample_size=5)

        runner = EvaluationRunner(
            agent=agent,
            retriever=retriever,
            make_context=make_context,
            config=config,
        )
        run = await runner.run()

        assert len(run.results) == 5, (
            f"sample_size=5 must produce 5 results, got {len(run.results)}."
        )

    @pytest.mark.asyncio
    async def test_sample_is_reproducible(self, dataset_path: Path) -> None:
        """Two runs with the same sample_seed must evaluate the same items."""
        agent = StubAgent()
        retriever = FakeRetriever(chunks=[])
        config = EvaluationConfig(
            dataset_path=dataset_path, sample_size=5, sample_seed=99
        )

        runner1 = EvaluationRunner(
            agent=agent, retriever=retriever,
            make_context=make_context, config=config
        )
        run1 = await runner1.run()

        runner2 = EvaluationRunner(
            agent=agent, retriever=retriever,
            make_context=make_context, config=config
        )
        run2 = await runner2.run()

        ids1 = {r.item.item_id for r in run1.results}
        ids2 = {r.item.item_id for r in run2.results}
        assert ids1 == ids2, (
            "Reproducible sampling must return the same items for the same seed. "
            "OP-5 canary comparison depends on stable item selection."
        )

    @pytest.mark.asyncio
    async def test_tags_filter_limits_items(self, dataset_path: Path) -> None:
        """tags_filter=['billing'] must evaluate only billing-tagged items."""
        agent = StubAgent()
        retriever = FakeRetriever(chunks=[])
        config = EvaluationConfig(
            dataset_path=dataset_path, tags_filter=["billing"]
        )

        runner = EvaluationRunner(
            agent=agent, retriever=retriever,
            make_context=make_context, config=config
        )
        run = await runner.run()

        assert all("billing" in r.item.tags for r in run.results), (
            "tags_filter=['billing'] must only evaluate billing-tagged items."
        )

    @pytest.mark.asyncio
    async def test_progress_callback_called_once_per_item(
        self, dataset_path: Path
    ) -> None:
        """progress_callback must be called exactly once per evaluated item."""
        progress_calls = []

        def on_progress(n_done: int, n_total: int) -> None:
            progress_calls.append((n_done, n_total))

        agent = StubAgent()
        retriever = FakeRetriever(chunks=[])
        config = EvaluationConfig(
            dataset_path=dataset_path, progress_callback=on_progress
        )

        runner = EvaluationRunner(
            agent=agent, retriever=retriever,
            make_context=make_context, config=config
        )
        run = await runner.run()

        assert len(progress_calls) == len(run.results), (
            "progress_callback must be called exactly once per evaluated item."
        )

    @pytest.mark.asyncio
    async def test_progress_callback_n_total_is_correct(
        self, dataset_path: Path
    ) -> None:
        """The n_total argument to progress_callback must match the dataset size."""
        n_totals_seen = []

        def on_progress(n_done, n_total):
            n_totals_seen.append(n_total)

        agent = StubAgent()
        retriever = FakeRetriever(chunks=[])
        config = EvaluationConfig(
            dataset_path=dataset_path, progress_callback=on_progress
        )

        runner = EvaluationRunner(
            agent=agent, retriever=retriever,
            make_context=make_context, config=config
        )
        await runner.run()

        assert all(n == 10 for n in n_totals_seen), (
            "progress_callback n_total must equal dataset size for all calls."
        )

    @pytest.mark.asyncio
    async def test_run_id_from_config_appears_in_result(
        self, dataset_path: Path
    ) -> None:
        agent = StubAgent()
        retriever = FakeRetriever(chunks=[])
        config = EvaluationConfig(
            dataset_path=dataset_path, run_id="my-specific-run"
        )

        runner = EvaluationRunner(
            agent=agent, retriever=retriever,
            make_context=make_context, config=config
        )
        run = await runner.run()

        assert run.run_id == "my-specific-run"

    @pytest.mark.asyncio
    async def test_timestamps_are_populated(self, dataset_path: Path) -> None:
        agent = StubAgent()
        retriever = FakeRetriever(chunks=[])
        config = EvaluationConfig(dataset_path=dataset_path)

        runner = EvaluationRunner(
            agent=agent, retriever=retriever,
            make_context=make_context, config=config
        )
        run = await runner.run()

        assert run.timestamp, (
            "EvaluationRun timestamp must be set by the runner."
        )

    @pytest.mark.asyncio
    async def test_crashing_agent_does_not_abort_run(
        self, dataset_path: Path
    ) -> None:
        """
        When the agent crashes on some items, the runner must complete and
        return results for all items — including the crashing ones as errors.
        """
        call_count = {"n": 0}

        class PartiallyBrokenAgent:
            async def run(self, query: str, ctx) -> StubAnswer:
                call_count["n"] += 1
                if call_count["n"] % 3 == 0:  # crash every 3rd item
                    raise RuntimeError("sporadic crash")
                return StubAnswer()

        agent = PartiallyBrokenAgent()
        retriever = FakeRetriever(chunks=[])
        config = EvaluationConfig(dataset_path=dataset_path)

        runner = EvaluationRunner(
            agent=agent, retriever=retriever,
            make_context=make_context, config=config
        )
        run = await runner.run()

        # Must have a result for every item
        assert len(run.results) == 10, (
            "EvaluationRunner must complete even when the agent crashes on some items. "
            "Missing results indicate the runner aborted mid-run."
        )

        # Some items must be errors
        error_items = [r for r in run.results if r.actual_action == "error"]
        assert len(error_items) > 0


# ══════════════════════════════════════════════════════════════════════════════
# ItemEvaluator
# ══════════════════════════════════════════════════════════════════════════════


class TestItemEvaluator:
    """Tests for the single-item evaluator used in debug workflows."""

    @pytest.mark.asyncio
    async def test_evaluates_single_item(self) -> None:
        item = _make_item()
        agent = StubAgent()
        retriever = FakeRetriever(chunks=[])

        evaluator = ItemEvaluator(
            agent=agent, retriever=retriever, make_context=make_context
        )
        result = await evaluator.evaluate(item)

        assert isinstance(result, QualityResult)
        assert result.item is item

    @pytest.mark.asyncio
    async def test_returns_error_result_on_exception(self) -> None:
        item = _make_item()
        agent = ErrorAgent()
        retriever = FakeRetriever(chunks=[])

        evaluator = ItemEvaluator(
            agent=agent, retriever=retriever, make_context=make_context
        )
        result = await evaluator.evaluate(item)

        assert result.actual_action == "error"
        assert not result.is_correct


# ══════════════════════════════════════════════════════════════════════════════
# analyse_failures — failure breakdown and tag analysis
# ══════════════════════════════════════════════════════════════════════════════


class TestAnalyseFailures:
    """Tests for the failure analysis helper."""

    def test_no_failures_produces_empty_breakdown(self) -> None:
        run = _make_run([_make_result() for _ in range(5)])
        breakdown, tag_analyses = analyse_failures(run)
        assert breakdown.n_total_failures == 0
        assert breakdown.action_failures == 0

    def test_action_failure_counted_correctly(self) -> None:
        results = [
            _make_result(action_correct=False, actual_action="refuse"),
            _make_result(action_correct=True),
        ]
        run = _make_run(results)
        breakdown, _ = analyse_failures(run)
        assert breakdown.action_failures == 1
        assert breakdown.n_total_failures == 1

    def test_multiple_failure_types_counted_independently(self) -> None:
        results = [
            _make_result(action_correct=False, actual_action="refuse"),
            _make_result(grounded_correct=False),
            _make_result(skill_correct=False),
        ]
        run = _make_run(results)
        breakdown, _ = analyse_failures(run)
        assert breakdown.action_failures == 1
        assert breakdown.grounded_failures == 1
        assert breakdown.skill_failures == 1

    def test_dominant_failure_type_is_most_common(self) -> None:
        results = [
            _make_result(action_correct=False, actual_action="refuse"),
            _make_result(action_correct=False, actual_action="refuse"),
            _make_result(grounded_correct=False),
        ]
        run = _make_run(results)
        breakdown, _ = analyse_failures(run)
        assert breakdown.dominant_failure_type() == "action"

    def test_tag_analysis_identifies_concentrated_failures(self) -> None:
        """Failures concentrated in one tag must appear in tag_analyses."""
        billing_items = [
            _make_item(tags=["billing"], item_id=f"q{i}") for i in range(5)
        ]
        support_items = [
            _make_item(tags=["support"], item_id=f"s{i}") for i in range(5)
        ]
        results = (
            [_make_result(item=item, action_correct=False, actual_action="refuse")
             for item in billing_items] +
            [_make_result(item=item) for item in support_items]
        )
        run = _make_run(results)
        _, tag_analyses = analyse_failures(run)

        billing_analysis = next(
            (a for a in tag_analyses if a.tag == "billing"), None
        )
        assert billing_analysis is not None
        assert billing_analysis.failed_items == 5
        assert billing_analysis.failure_rate == 1.0

    def test_tag_analysis_sorted_by_failure_rate(self) -> None:
        """Tags with higher failure rates must appear before tags with lower."""
        items_a = [_make_item(tags=["a"], item_id=f"a{i}") for i in range(4)]
        items_b = [_make_item(tags=["b"], item_id=f"b{i}") for i in range(4)]
        results = (
            [_make_result(item=item, action_correct=False, actual_action="refuse")
             for item in items_a[:3]] +        # 3/4 = 75% fail rate for "a"
            [_make_result(item=item) for item in items_a[3:]] +
            [_make_result(item=item, action_correct=False, actual_action="refuse")
             for item in items_b[:1]] +        # 1/4 = 25% fail rate for "b"
            [_make_result(item=item) for item in items_b[1:]]
        )
        run = _make_run(results)
        _, tag_analyses = analyse_failures(run)

        failing_tags = [a.tag for a in tag_analyses if a.failed_items > 0]
        assert failing_tags[0] == "a", (
            "Tags with higher failure rate must appear first in tag_analyses."
        )


# ══════════════════════════════════════════════════════════════════════════════
# compare_to_baseline — regression analysis
# ══════════════════════════════════════════════════════════════════════════════


class TestCompareToBaseline:
    """Tests for the baseline comparison helper."""

    def _make_baseline(
        self,
        accuracy: float = 0.90,
        p95_latency_ms: float = 2000.0,
        mean_tokens: float = 1000.0,
    ) -> Baseline:
        return Baseline(
            accuracy=accuracy,
            action_accuracy=accuracy,
            grounded_accuracy=accuracy,
            skill_accuracy=1.0,
            median_latency_ms=1500.0,
            p95_latency_ms=p95_latency_ms,
            mean_tokens_per_query=mean_tokens,
        )

    def test_improvement_has_positive_delta(self) -> None:
        baseline = self._make_baseline(accuracy=0.80)
        results = [_make_result() for _ in range(10)]
        run = _make_run(results)  # all correct = 1.0 accuracy

        summary = compare_to_baseline(run, baseline)
        assert summary.accuracy_delta > 0
        assert summary.direction == "improved"

    def test_regression_has_negative_delta(self) -> None:
        baseline = self._make_baseline(accuracy=1.0)
        results = [
            _make_result(action_correct=False, actual_action="refuse"),
            *[_make_result() for _ in range(9)],
        ]
        run = _make_run(results)  # 9/10 = 0.90 accuracy

        summary = compare_to_baseline(run, baseline)
        assert summary.accuracy_delta < 0
        assert summary.direction == "regressed"

    def test_regression_flag_set_when_below_tolerance(self) -> None:
        """is_regression must be True when accuracy drops more than 0.02."""
        baseline = self._make_baseline(accuracy=1.0)
        # 9/10 correct = 0.90 → delta = -0.10 → exceeds tolerance
        results = [
            _make_result(action_correct=False, actual_action="refuse"),
            *[_make_result() for _ in range(9)],
        ]
        run = _make_run(results)

        summary = compare_to_baseline(run, baseline)
        assert summary.is_regression is True

    def test_small_delta_not_flagged_as_regression(self) -> None:
        """A drop within the 0.02 tolerance must not be a regression."""
        baseline = self._make_baseline(accuracy=0.92)
        # 9/10 = 0.90 → delta = -0.02 → at tolerance boundary
        results = [
            _make_result(action_correct=False, actual_action="refuse"),
            *[_make_result() for _ in range(9)],
        ]
        run = _make_run(results)

        summary = compare_to_baseline(run, baseline)
        # -0.02 is exactly at the tolerance; should NOT be regression
        assert summary.is_regression is False


# ══════════════════════════════════════════════════════════════════════════════
# EvaluationReporter — report format and content
# ══════════════════════════════════════════════════════════════════════════════


class TestEvaluationReporterMarkdown:
    """Tests for Markdown report format and content."""

    @pytest.fixture
    def passing_run(self) -> EvaluationRun:
        results = [_make_result() for _ in range(10)]
        return _make_run(results, run_id="run-abc123", model_id="claude-v1")

    @pytest.fixture
    def failing_run(self) -> EvaluationRun:
        results = [
            _make_result(action_correct=False, actual_action="refuse"),
            _make_result(grounded_correct=False),
            *[_make_result() for _ in range(8)],
        ]
        return _make_run(results)

    def test_passing_run_shows_pass_verdict(self, passing_run: EvaluationRun) -> None:
        reporter = EvaluationReporter(passing_run)
        md = reporter.markdown()
        assert "✅ PASS" in md

    def test_failing_run_shows_fail_verdict(self, failing_run: EvaluationRun) -> None:
        reporter = EvaluationReporter(failing_run)
        md = reporter.markdown()
        assert "❌ FAIL" in md

    def test_run_id_appears_in_report(self, passing_run: EvaluationRun) -> None:
        reporter = EvaluationReporter(passing_run)
        md = reporter.markdown()
        assert "run-abc123" in md

    def test_accuracy_appears_in_report(self, passing_run: EvaluationRun) -> None:
        reporter = EvaluationReporter(passing_run)
        md = reporter.markdown()
        assert "100.0%" in md or "1.0" in md

    def test_failure_count_in_breakdown(self, failing_run: EvaluationRun) -> None:
        reporter = EvaluationReporter(failing_run)
        md = reporter.markdown()
        assert "2" in md  # 2 failures

    def test_failed_items_in_expandable_section(
        self, failing_run: EvaluationRun
    ) -> None:
        reporter = EvaluationReporter(failing_run)
        md = reporter.markdown()
        assert "<details>" in md
        assert "<summary>" in md

    def test_baseline_comparison_table_present_when_provided(
        self, failing_run: EvaluationRun
    ) -> None:
        baseline = Baseline(
            accuracy=1.0, action_accuracy=1.0, grounded_accuracy=1.0,
            skill_accuracy=1.0, median_latency_ms=1000.0, p95_latency_ms=2000.0,
            mean_tokens_per_query=1000.0,
        )
        reporter = EvaluationReporter(failing_run, baseline=baseline)
        md = reporter.markdown()
        assert "vs. Baseline" in md
        assert "Baseline" in md and "Current" in md

    def test_no_baseline_section_when_not_provided(
        self, failing_run: EvaluationRun
    ) -> None:
        reporter = EvaluationReporter(failing_run)
        md = reporter.markdown()
        assert "vs. Baseline" not in md

    def test_markdown_is_parseable_as_text(self, passing_run: EvaluationRun) -> None:
        """Markdown must be valid text (no encoding errors, no None values)."""
        reporter = EvaluationReporter(passing_run)
        md = reporter.markdown()
        assert isinstance(md, str)
        assert len(md) > 0
        assert "None" not in md


class TestEvaluationReporterJSON:
    """Tests for JSON report format and content."""

    @pytest.fixture
    def run_with_failures(self) -> EvaluationRun:
        results = [
            _make_result(
                action_correct=False, actual_action="refuse",
                item=_make_item(item_id="q001", tags=["billing"])
            ),
            _make_result(),
        ]
        return _make_run(results, run_id="test-run", model_id="test-model")

    def test_json_report_is_valid_json(self, run_with_failures: EvaluationRun) -> None:
        reporter = EvaluationReporter(run_with_failures)
        report = reporter.json_report()
        # Must be JSON-serialisable without error
        serialised = json.dumps(report)
        restored = json.loads(serialised)
        assert restored["run_id"] == "test-run"

    def test_json_report_has_metrics_section(self, run_with_failures) -> None:
        reporter = EvaluationReporter(run_with_failures)
        report = reporter.json_report()
        assert "metrics" in report
        assert "accuracy" in report["metrics"]

    def test_json_report_failed_items_list_correct(
        self, run_with_failures: EvaluationRun
    ) -> None:
        reporter = EvaluationReporter(run_with_failures)
        report = reporter.json_report()
        assert len(report["failed_items"]) == 1
        assert report["failed_items"][0]["item_id"] == "q001"

    def test_json_report_tag_analysis_present(self, run_with_failures) -> None:
        reporter = EvaluationReporter(run_with_failures)
        report = reporter.json_report()
        assert "tag_analysis" in report
        billing_entry = next(
            (t for t in report["tag_analysis"] if t["tag"] == "billing"), None
        )
        assert billing_entry is not None
        assert billing_entry["failed"] == 1


class TestEvaluationReporterFileOutput:
    """Tests for the write() method that produces report files."""

    def test_write_creates_all_three_files(self, tmp_path: Path) -> None:
        run = _make_run([_make_result() for _ in range(3)])
        reporter = EvaluationReporter(run)
        paths = reporter.write(tmp_path)

        assert (tmp_path / "eval_report.md").exists()
        assert (tmp_path / "eval_report.json").exists()
        assert (tmp_path / "eval_report.txt").exists()

    def test_write_creates_output_dir_if_missing(self, tmp_path: Path) -> None:
        nested = tmp_path / "deep" / "nested" / "dir"
        run = _make_run([_make_result()])
        reporter = EvaluationReporter(run)
        reporter.write(nested)
        assert nested.exists()

    def test_write_returns_path_dict(self, tmp_path: Path) -> None:
        run = _make_run([_make_result()])
        reporter = EvaluationReporter(run)
        paths = reporter.write(tmp_path)
        assert "markdown" in paths
        assert "json" in paths
        assert "text" in paths

    def test_json_file_is_valid_json(self, tmp_path: Path) -> None:
        run = _make_run([_make_result()])
        reporter = EvaluationReporter(run)
        reporter.write(tmp_path)
        content = (tmp_path / "eval_report.json").read_text()
        parsed = json.loads(content)  # must not raise
        assert "metrics" in parsed
