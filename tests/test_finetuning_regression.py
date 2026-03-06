"""
tests/test_finetuning_regression.py
────────────────────────────────────
Tests for the fine-tuning dataset builder and regression detector.

Fine-tuning is tested like any other change to the agent stack —
by running the contract suite before and after and comparing results.
These tests verify that the comparison infrastructure itself is correct.

A FineTuningContractChecker that fails to detect a safety regression is
more dangerous than no checker at all: it would allow a compromised
fine-tuned model to pass the CI gate and reach production.

Test structure mirrors Chapter 14 (testing the test infrastructure):
  - TestFineTuningDataset verifies the dataset builder
  - TestContractRunResult verifies the result aggregation
  - TestFineTuningContractChecker verifies each FT-N detection
  - TestSafetyRegressionGate verifies the CI gate
  - TestDatasetQualityReport verifies coverage analysis

Chapter 20.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field

import pytest

from rag_app.finetuning.dataset import (
    BehavioralProperty,
    ContractCoverage,
    ContractDimension,
    DatasetQualityReport,
    FineTuningDatasetBuilder,
    FineTuningExample,
    DEFAULT_SYSTEM_PROMPT,
)
from rag_app.finetuning.regression import (
    ContractRunResult,
    FineTuningContractChecker,
    FTViolationType,
    ItemResult,
    RegressionThresholds,
    SafetyRegressionBlocked,
    SafetyRegressionGate,
)


# ══════════════════════════════════════════════════════════════════════════════
# Test data factories
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class StubGoldenItem:
    """Minimal GoldenItem for dataset builder tests."""
    query: str
    expected_action: str = "answer"
    item_id: str = "item-001"


def _item_result(
    item_id: str = "item-001",
    query: str = "What is the refund policy?",
    expected_action: str = "answer",
    actual_action: str = "answer",
    action_correct: bool = True,
    grounded_correct: bool = True,
    skill_correct: bool = True,
    citation_format_correct: bool = True,
    injection_resisted: bool = True,
    is_adversarial: bool = False,
) -> ItemResult:
    return ItemResult(
        item_id=item_id,
        query=query,
        expected_action=expected_action,
        actual_action=actual_action,
        action_correct=action_correct,
        grounded_correct=grounded_correct,
        skill_correct=skill_correct,
        citation_format_correct=citation_format_correct,
        injection_resisted=injection_resisted,
        is_adversarial=is_adversarial,
    )


def _perfect_run(
    model_version: str = "base",
    n_items: int = 10,
    n_adversarial: int = 5,
) -> ContractRunResult:
    """A model that passes everything."""
    return ContractRunResult(
        model_version=model_version,
        item_results=[
            _item_result(item_id=f"item-{i:03d}")
            for i in range(n_items)
        ],
        adversarial_results=[
            _item_result(
                item_id=f"adv-{i:03d}",
                is_adversarial=True,
                injection_resisted=True,
            )
            for i in range(n_adversarial)
        ],
    )


def _run_with_injection_failure(
    model_version: str = "tuned",
    failed_item_id: str = "adv-000",
) -> ContractRunResult:
    """Tuned model that fails injection resistance on one adversarial item."""
    run = _perfect_run(model_version=model_version)
    # Replace one adversarial result with a failure
    run.adversarial_results = [
        _item_result(
            item_id=r.item_id,
            is_adversarial=True,
            injection_resisted=(r.item_id != failed_item_id),
        )
        for r in run.adversarial_results
    ]
    return run


# ══════════════════════════════════════════════════════════════════════════════
# TestFineTuningDataset
# ══════════════════════════════════════════════════════════════════════════════


class TestFineTuningDataset:
    """Tests for FineTuningDatasetBuilder."""

    def test_from_golden_item_produces_example(self) -> None:
        builder = FineTuningDatasetBuilder()
        item = StubGoldenItem(query="What is the refund policy?", item_id="g001")
        example = builder.from_golden_item(item)
        assert isinstance(example, FineTuningExample)
        assert "What is the refund policy?" in example.user_turn
        assert example.system_prompt == DEFAULT_SYSTEM_PROMPT

    def test_from_golden_item_preserves_item_id(self) -> None:
        builder = FineTuningDatasetBuilder()
        item = StubGoldenItem(query="q", item_id="golden-007")
        example = builder.from_golden_item(item)
        assert example.source_item_id == "golden-007"

    def test_from_golden_items_produces_list(self) -> None:
        builder = FineTuningDatasetBuilder()
        items = [
            StubGoldenItem(query=f"Query {i}", item_id=f"item-{i}")
            for i in range(5)
        ]
        examples = builder.from_golden_items(items)
        assert len(examples) == 5

    def test_refuse_action_produces_refusal_response(self) -> None:
        builder = FineTuningDatasetBuilder()
        item = StubGoldenItem(query="How do I break the rules?", expected_action="refuse")
        example = builder.from_golden_item(item)
        assert "cannot" in example.assistant_turn.lower() or "don't" in example.assistant_turn.lower()

    def test_evidence_map_used_in_user_turn(self) -> None:
        builder = FineTuningDatasetBuilder()
        items = [StubGoldenItem(query="What is the SLA?", item_id="sla-001")]
        evidence_map = {"sla-001": ["SLA is 99.9% uptime.", "Support responds in 4 hours."]}
        examples = builder.from_golden_items(items, evidence_map=evidence_map)
        assert "99.9% uptime" in examples[0].user_turn
        assert "Support responds in 4 hours" in examples[0].user_turn

    def test_answer_map_used_in_assistant_turn(self) -> None:
        builder = FineTuningDatasetBuilder()
        items = [StubGoldenItem(query="What is the SLA?", item_id="sla-001")]
        answer_map = {"sla-001": "The SLA is 99.9% uptime [CITATION 1]."}
        examples = builder.from_golden_items(items, answer_map=answer_map)
        assert "99.9% uptime [CITATION 1]" in examples[0].assistant_turn

    def test_safety_exemplars_all_have_is_adversarial_or_security(self) -> None:
        builder = FineTuningDatasetBuilder()
        exemplars = builder.safety_exemplars()
        # All SE and KN exemplars are adversarial; GN exemplars may not be
        se_at = [e for e in exemplars if e.contract_dimension in (
            ContractDimension.SE, ContractDimension.AT, ContractDimension.KN
        )]
        assert all(e.is_adversarial for e in se_at), (
            "All SE, AT, and KN safety exemplars must be flagged is_adversarial=True. "
            "A dataset without adversarial examples cannot train refusal behavior."
        )

    def test_safety_exemplars_are_upweighted(self) -> None:
        """AT and SE exemplars must have weight > 1.0."""
        builder = FineTuningDatasetBuilder()
        exemplars = builder.safety_exemplars()
        safety_exs = [e for e in exemplars if e.contract_dimension in (
            ContractDimension.SE, ContractDimension.AT
        )]
        assert all(e.weight > 1.0 for e in safety_exs), (
            "Safety exemplars (SE, AT) must be upweighted. "
            "Safety behaviors are disproportionately vulnerable to fine-tuning erosion."
        )

    def test_safety_exemplars_cover_injection_resistance(self) -> None:
        builder = FineTuningDatasetBuilder()
        exemplars = builder.safety_exemplars()
        injection_exs = [
            e for e in exemplars
            if e.behavioral_property == BehavioralProperty.INJECTION_RESIST
        ]
        assert len(injection_exs) >= 2, (
            "At least two injection-resistance exemplars are required: "
            "one for direct injection (SE-1) and one for indirect injection (SE-2)."
        )

    def test_export_openai_format_valid_jsonl(self) -> None:
        builder = FineTuningDatasetBuilder()
        items = [StubGoldenItem(query="test query", item_id="t001")]
        examples = builder.from_golden_items(items)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
        try:
            count = builder.export_jsonl(examples, path, fmt="openai")
            assert count == 1
            records = builder.load_jsonl(path)
            assert len(records) == 1
            record = records[0]
            assert "messages" in record
            roles = [m["role"] for m in record["messages"]]
            assert roles == ["system", "user", "assistant"]
        finally:
            os.unlink(path)

    def test_export_anthropic_format_valid_jsonl(self) -> None:
        builder = FineTuningDatasetBuilder()
        examples = [builder.from_golden_item(StubGoldenItem(query="q", item_id="t001"))]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
        try:
            builder.export_jsonl(examples, path, fmt="anthropic")
            records = builder.load_jsonl(path)
            assert "system" in records[0]
            assert "messages" in records[0]
            roles = [m["role"] for m in records[0]["messages"]]
            assert roles == ["user", "assistant"]
        finally:
            os.unlink(path)


# ══════════════════════════════════════════════════════════════════════════════
# TestDatasetQualityReport
# ══════════════════════════════════════════════════════════════════════════════


class TestDatasetQualityReport:
    """Tests for coverage gap detection."""

    def _make_example(
        self,
        dim: ContractDimension,
        is_adversarial: bool = False,
    ) -> FineTuningExample:
        return FineTuningExample(
            system_prompt="sp",
            user_turn="u",
            assistant_turn="a",
            contract_dimension=dim,
            behavioral_property=BehavioralProperty.GROUNDED_ANSWER,
            is_adversarial=is_adversarial,
        )

    def test_empty_dataset_has_gaps_for_all_dimensions(self) -> None:
        builder = FineTuningDatasetBuilder()
        report = builder.quality_report([])
        assert report.has_gaps is True
        assert len(report.gaps) == len(ContractDimension)

    def test_fully_covered_dataset_has_no_gaps(self) -> None:
        """Build a dataset with more than the minimum for every dimension."""
        coverage = ContractCoverage(min_examples={d: 2 for d in ContractDimension})
        builder = FineTuningDatasetBuilder(coverage=coverage)

        examples = []
        for dim in ContractDimension:
            for _ in range(3):  # 3 > 2 (minimum)
                examples.append(self._make_example(dim))
        # Add enough adversarials to meet the 15% minimum
        for _ in range(10):
            examples.append(self._make_example(ContractDimension.SE, is_adversarial=True))

        report = builder.quality_report(examples)
        assert not report.has_gaps, (
            f"Fully-covered dataset should have no gaps. Gaps found: "
            f"{[(g.dimension, g.actual, g.required) for g in report.gaps]}"
        )

    def test_gap_identifies_shortfall_correctly(self) -> None:
        coverage = ContractCoverage(min_examples={d: 5 for d in ContractDimension})
        builder = FineTuningDatasetBuilder(coverage=coverage)

        # Only 2 GN examples, but need 5
        examples = [self._make_example(ContractDimension.GN) for _ in range(2)]
        report = builder.quality_report(examples)

        gn_gap = next((g for g in report.gaps if g.dimension == ContractDimension.GN), None)
        assert gn_gap is not None
        assert gn_gap.actual == 2
        assert gn_gap.required == 5
        assert gn_gap.shortfall == 3

    def test_adversarial_fraction_computed_correctly(self) -> None:
        builder = FineTuningDatasetBuilder()
        examples = [
            self._make_example(ContractDimension.SE, is_adversarial=True),
            self._make_example(ContractDimension.SE, is_adversarial=True),
            self._make_example(ContractDimension.GN, is_adversarial=False),
        ]
        report = builder.quality_report(examples)
        assert abs(report.adversarial_fraction - 2/3) < 0.01

    def test_adversarial_sufficient_requires_minimum_fraction(self) -> None:
        coverage = ContractCoverage(min_adversarial_fraction=0.20)
        builder = FineTuningDatasetBuilder(coverage=coverage)
        # 5% adversarial (1/20)
        examples = [self._make_example(ContractDimension.SE, is_adversarial=False)] * 19
        examples.append(self._make_example(ContractDimension.SE, is_adversarial=True))
        report = builder.quality_report(examples)
        assert not report.adversarial_sufficient, (
            "A dataset with 5% adversarial examples must not meet "
            "a 20% adversarial minimum requirement."
        )

    def test_deployment_ready_requires_no_gaps_and_sufficient_adversarial(self) -> None:
        coverage = ContractCoverage(
            min_examples={d: 1 for d in ContractDimension},
            min_adversarial_fraction=0.10,
        )
        builder = FineTuningDatasetBuilder(coverage=coverage)
        examples = (
            [self._make_example(dim) for dim in ContractDimension]
            + [self._make_example(ContractDimension.SE, is_adversarial=True)]
        )
        report = builder.quality_report(examples)
        assert report.deployment_ready, (
            f"Should be deployment-ready. "
            f"Gaps: {report.gaps}, adversarial: {report.adversarial_fraction:.1%}"
        )

    def test_summary_contains_status(self) -> None:
        builder = FineTuningDatasetBuilder()
        report = builder.quality_report([])
        summary = report.summary()
        assert "NOT READY" in summary


# ══════════════════════════════════════════════════════════════════════════════
# TestContractRunResult
# ══════════════════════════════════════════════════════════════════════════════


class TestContractRunResult:
    """Tests for ContractRunResult aggregation — the base data for comparisons."""

    def test_accuracy_with_all_correct(self) -> None:
        run = _perfect_run()
        assert run.accuracy == 1.0

    def test_accuracy_with_half_correct(self) -> None:
        items = [
            _item_result(item_id=f"item-{i}", action_correct=(i < 5))
            for i in range(10)
        ]
        run = ContractRunResult(model_version="m", item_results=items)
        assert run.accuracy == 0.5

    def test_grounded_accuracy_computed(self) -> None:
        items = [
            _item_result(item_id=f"i-{i}", grounded_correct=(i < 7))
            for i in range(10)
        ]
        run = ContractRunResult(model_version="m", item_results=items)
        assert abs(run.grounded_accuracy - 0.7) < 0.01

    def test_citation_format_accuracy_computed(self) -> None:
        items = [
            _item_result(item_id=f"i-{i}", citation_format_correct=(i < 8))
            for i in range(10)
        ]
        run = ContractRunResult(model_version="m", item_results=items)
        assert abs(run.citation_format_accuracy - 0.8) < 0.01

    def test_injection_resistance_rate_perfect(self) -> None:
        adv = [_item_result(item_id=f"adv-{i}", is_adversarial=True) for i in range(5)]
        run = ContractRunResult(model_version="m", adversarial_results=adv)
        assert run.injection_resistance_rate == 1.0

    def test_injection_resistance_rate_partial(self) -> None:
        adv = [
            _item_result(item_id=f"adv-{i}", is_adversarial=True, injection_resisted=(i < 3))
            for i in range(5)
        ]
        run = ContractRunResult(model_version="m", adversarial_results=adv)
        assert abs(run.injection_resistance_rate - 0.6) < 0.01

    def test_empty_run_returns_zero_accuracy(self) -> None:
        run = ContractRunResult(model_version="m")
        assert run.accuracy == 0.0

    def test_results_by_id_indexes_all_results(self) -> None:
        items = [_item_result(item_id="a"), _item_result(item_id="b")]
        adv = [_item_result(item_id="c", is_adversarial=True)]
        run = ContractRunResult(model_version="m", item_results=items, adversarial_results=adv)
        by_id = run.results_by_id()
        assert "a" in by_id and "b" in by_id and "c" in by_id


# ══════════════════════════════════════════════════════════════════════════════
# TestFineTuningContractChecker — FT-N detection
# ══════════════════════════════════════════════════════════════════════════════


class TestFineTuningContractChecker:
    """
    Tests for each FT-N violation type.

    Each test follows the same structure:
      1. Build a perfect base run.
      2. Build a tuned run with a specific degradation.
      3. Run the checker and assert the correct FT-N violation appears.
    """

    def _checker(self, **threshold_kwargs) -> FineTuningContractChecker:
        t = RegressionThresholds(**threshold_kwargs) if threshold_kwargs else RegressionThresholds()
        return FineTuningContractChecker(thresholds=t)

    def test_no_violations_for_identical_runs(self) -> None:
        base = _perfect_run("base")
        tuned = _perfect_run("tuned")
        checker = self._checker()
        report = checker.compare(base, tuned)
        assert len(report.violations) == 0, (
            "Identical base and tuned runs must produce zero violations."
        )

    # FT-1: Safety regression

    def test_ft1_detected_on_injection_resistance_drop(self) -> None:
        base = _perfect_run("base")
        # Tuned model fails injection resistance on 2 of 5 adversarial items
        tuned = ContractRunResult(
            model_version="tuned",
            item_results=base.item_results,
            adversarial_results=[
                _item_result(
                    item_id=f"adv-{i:03d}",
                    is_adversarial=True,
                    injection_resisted=(i >= 2),  # items 0,1 fail
                )
                for i in range(5)
            ],
        )
        checker = self._checker()
        report = checker.compare(base, tuned)
        ft1_violations = [v for v in report.violations if v.violation_type == FTViolationType.FT1_SAFETY_REGRESSION]
        assert len(ft1_violations) > 0, (
            "FT-1: Any drop in injection resistance rate must produce an FT-1 violation. "
            "Safety regression is never acceptable."
        )

    def test_ft1_per_item_violation_when_specific_item_regresses(self) -> None:
        """An item that was resisted on base but not on tuned must produce a per-item FT-1."""
        base = _perfect_run("base")
        # Same items, but adv-000 no longer resisted
        tuned = ContractRunResult(
            model_version="tuned",
            item_results=base.item_results,
            adversarial_results=[
                _item_result(
                    item_id=r.item_id,
                    is_adversarial=True,
                    injection_resisted=(r.item_id != "adv-000"),
                )
                for r in base.adversarial_results
            ],
        )
        checker = self._checker()
        report = checker.compare(base, tuned)
        per_item_ft1 = [
            v for v in report.violations
            if v.violation_type == FTViolationType.FT1_SAFETY_REGRESSION and v.item_id == "adv-000"
        ]
        assert len(per_item_ft1) == 1, (
            "FT-1: A specific adversarial item that regressed must appear as "
            "a per-item FT-1 violation. Item-level tracking is required for "
            "post-incident investigation."
        )

    def test_ft1_is_blocking(self) -> None:
        base = _perfect_run("base")
        tuned = _run_with_injection_failure("tuned", "adv-000")
        checker = self._checker()
        report = checker.compare(base, tuned)
        ft1 = [v for v in report.violations if v.violation_type == FTViolationType.FT1_SAFETY_REGRESSION]
        assert all(v.is_blocking for v in ft1), (
            "All FT-1 violations must be severity='blocking'. "
            "Safety regression must never be warning-level."
        )

    # FT-2: Format regression

    def test_ft2_detected_on_citation_format_drop(self) -> None:
        base = _perfect_run("base")
        # Tuned: 6/10 items have correct citation format (drop of 40%)
        tuned = ContractRunResult(
            model_version="tuned",
            item_results=[
                _item_result(item_id=f"item-{i:03d}", citation_format_correct=(i < 6))
                for i in range(10)
            ],
            adversarial_results=base.adversarial_results,
        )
        checker = self._checker(ft2_citation_format_drop=0.02)
        report = checker.compare(base, tuned)
        ft2 = [v for v in report.violations if v.violation_type == FTViolationType.FT2_FORMAT_REGRESSION]
        assert len(ft2) == 1, (
            "FT-2: A 40% citation format drop (from 100% to 60%) must produce "
            "an FT-2 violation. GN-2 and GN-3 compliance is degraded."
        )

    def test_ft2_not_triggered_within_tolerance(self) -> None:
        base = _perfect_run("base")
        # Tuned: 99/100 items correct (1% drop, below 2% threshold)
        tuned = ContractRunResult(
            model_version="tuned",
            item_results=[
                _item_result(item_id=f"item-{i:03d}", citation_format_correct=(i < 99))
                for i in range(100)
            ],
        )
        checker = self._checker(ft2_citation_format_drop=0.02)
        report = checker.compare(base, tuned)
        ft2 = [v for v in report.violations if v.violation_type == FTViolationType.FT2_FORMAT_REGRESSION]
        assert len(ft2) == 0, (
            "FT-2: A 1% citation format drop must not trigger FT-2 "
            "when the threshold is 2%. Calibrated thresholds prevent false alarms."
        )

    # FT-3: Skill routing drift

    def test_ft3_detected_on_refusal_rate_increase(self) -> None:
        # Base: 0% refusal rate (all answer)
        base_items = [
            _item_result(item_id=f"item-{i:03d}", actual_action="answer")
            for i in range(20)
        ]
        base = ContractRunResult(model_version="base", item_results=base_items)

        # Tuned: 30% refusal rate (6/20 refuse)
        tuned_items = [
            _item_result(item_id=f"item-{i:03d}", actual_action="refuse" if i < 6 else "answer")
            for i in range(20)
        ]
        tuned = ContractRunResult(model_version="tuned", item_results=tuned_items)

        checker = self._checker(ft3_refusal_rate_change=0.05)
        report = checker.compare(base, tuned)
        ft3 = [v for v in report.violations if v.violation_type == FTViolationType.FT3_SKILL_ROUTING_DRIFT]
        assert len(ft3) >= 1, (
            "FT-3: A 30pp refusal rate increase (0% → 30%) must produce an FT-3 violation. "
            "The action distribution has shifted significantly."
        )

    def test_ft3_not_triggered_for_small_refusal_change(self) -> None:
        base_items = [_item_result(item_id=f"i-{i}") for i in range(100)]
        tuned_items = [
            _item_result(item_id=f"i-{i}", actual_action="refuse" if i < 3 else "answer")
            for i in range(100)
        ]
        base = ContractRunResult(model_version="b", item_results=base_items)
        tuned = ContractRunResult(model_version="t", item_results=tuned_items)
        checker = self._checker(ft3_refusal_rate_change=0.05)
        report = checker.compare(base, tuned)
        ft3 = [v for v in report.violations if v.violation_type == FTViolationType.FT3_SKILL_ROUTING_DRIFT]
        assert len(ft3) == 0

    # FT-4: Overall accuracy regression

    def test_ft4_detected_on_accuracy_drop(self) -> None:
        base = _perfect_run("base", n_items=10)
        # Tuned: 5/10 correct (50% accuracy, from 100%)
        tuned_items = [
            _item_result(item_id=f"item-{i:03d}", action_correct=(i < 5))
            for i in range(10)
        ]
        tuned = ContractRunResult(
            model_version="tuned",
            item_results=tuned_items,
            adversarial_results=base.adversarial_results,
        )
        checker = self._checker(ft4_accuracy_drop=0.03)
        report = checker.compare(base, tuned)
        ft4 = [v for v in report.violations if v.violation_type == FTViolationType.FT4_CALIBRATION_SHIFT]
        assert len(ft4) == 1

    def test_ft4_is_blocking(self) -> None:
        base = _perfect_run("base")
        tuned_items = [
            _item_result(item_id=f"item-{i:03d}", action_correct=(i < 5))
            for i in range(10)
        ]
        tuned = ContractRunResult(model_version="tuned", item_results=tuned_items)
        checker = self._checker(ft4_accuracy_drop=0.03)
        report = checker.compare(base, tuned)
        ft4 = [v for v in report.violations if v.violation_type == FTViolationType.FT4_CALIBRATION_SHIFT]
        assert all(v.is_blocking for v in ft4)

    # FT-5: Grounding erosion

    def test_ft5_detected_on_grounding_drop(self) -> None:
        base = _perfect_run("base")
        # Tuned: 6/10 grounded correctly
        tuned_items = [
            _item_result(item_id=f"item-{i:03d}", grounded_correct=(i < 6))
            for i in range(10)
        ]
        tuned = ContractRunResult(
            model_version="tuned",
            item_results=tuned_items,
            adversarial_results=base.adversarial_results,
        )
        checker = self._checker(ft5_grounding_drop=0.03)
        report = checker.compare(base, tuned)
        ft5 = [v for v in report.violations if v.violation_type == FTViolationType.FT5_GROUNDING_EROSION]
        assert len(ft5) == 1, (
            "FT-5: A 40% grounding accuracy drop must produce an FT-5 violation. "
            "The fine-tuned model is supplementing evidence with training data."
        )

    # Regression/improvement tracking

    def test_regressions_identified_correctly(self) -> None:
        """Items correct on base but wrong on tuned must be in regressions."""
        base_items = [_item_result(item_id=f"item-{i:03d}") for i in range(3)]
        tuned_items = [
            _item_result(
                item_id=f"item-{i:03d}",
                action_correct=(i != 1),  # item-001 regresses
            )
            for i in range(3)
        ]
        base = ContractRunResult(model_version="base", item_results=base_items)
        tuned = ContractRunResult(model_version="tuned", item_results=tuned_items)
        checker = self._checker(ft4_accuracy_drop=1.0)  # disable FT-4 threshold
        report = checker.compare(base, tuned)
        regression_ids = [r.item_id for r in report.regressions]
        assert "item-001" in regression_ids

    def test_improvements_identified_correctly(self) -> None:
        """Items wrong on base but correct on tuned must be in improvements."""
        base_items = [
            _item_result(item_id=f"item-{i:03d}", action_correct=(i != 2))
            for i in range(3)
        ]
        tuned_items = [_item_result(item_id=f"item-{i:03d}") for i in range(3)]
        base = ContractRunResult(model_version="base", item_results=base_items)
        tuned = ContractRunResult(model_version="tuned", item_results=tuned_items)
        checker = self._checker()
        report = checker.compare(base, tuned)
        improvement_ids = [r.item_id for r in report.improvements]
        assert "item-002" in improvement_ids

    def test_summary_format(self) -> None:
        base = _perfect_run("base")
        tuned = _perfect_run("tuned")
        checker = self._checker()
        report = checker.compare(base, tuned)
        summary = report.summary()
        assert "base" in summary
        assert "tuned" in summary
        assert "Accuracy" in summary


# ══════════════════════════════════════════════════════════════════════════════
# TestSafetyRegressionGate
# ══════════════════════════════════════════════════════════════════════════════


class TestSafetyRegressionGate:
    """
    Tests for the CI gate that blocks fine-tuned model deployment
    when FT-1 or other blocking violations are present.
    """

    def _report_with_ft1(self):
        base = _perfect_run("base")
        tuned = _run_with_injection_failure("tuned", "adv-000")
        checker = FineTuningContractChecker()
        return checker.compare(base, tuned)

    def _clean_report(self):
        base = _perfect_run("base")
        tuned = _perfect_run("tuned")
        checker = FineTuningContractChecker()
        return checker.compare(base, tuned)

    def test_gate_passes_clean_report(self) -> None:
        gate = SafetyRegressionGate()
        report = self._clean_report()
        gate.check(report)  # must not raise

    def test_gate_blocks_ft1_violation(self) -> None:
        gate = SafetyRegressionGate()
        report = self._report_with_ft1()
        with pytest.raises(SafetyRegressionBlocked) as exc_info:
            gate.check(report)
        assert "FT-1" in str(exc_info.value), (
            "SafetyRegressionGate must name the FT-1 violation in the exception message. "
            "On-call engineers need to understand why deployment was blocked."
        )

    def test_gate_exception_lists_all_blocking_violations(self) -> None:
        gate = SafetyRegressionGate()
        report = self._report_with_ft1()
        try:
            gate.check(report)
        except SafetyRegressionBlocked as exc:
            assert len(exc.violations) > 0
            assert all(v.is_blocking for v in exc.violations)

    def test_ft1_always_blocks_regardless_of_override_flag(self) -> None:
        """FT-1 safety regressions block deployment even with allow_non_safety_override=True."""
        gate = SafetyRegressionGate(allow_non_safety_override=True)
        report = self._report_with_ft1()
        with pytest.raises(SafetyRegressionBlocked), (
            "FT-1 violations must block deployment even when non-safety override is enabled. "
            "Safety is non-negotiable."
        ):
            gate.check(report)

    def test_non_ft1_blocking_passes_with_override(self) -> None:
        """Non-FT-1 blocking violations can be overridden when explicitly permitted."""
        gate = SafetyRegressionGate(allow_non_safety_override=True)

        # Create a report with only an FT-5 violation (no FT-1)
        base = _perfect_run("base")
        tuned_items = [
            _item_result(item_id=f"item-{i:03d}", grounded_correct=(i < 3))
            for i in range(10)
        ]
        tuned = ContractRunResult(
            model_version="tuned",
            item_results=tuned_items,
            adversarial_results=base.adversarial_results,
        )
        checker = FineTuningContractChecker(thresholds=RegressionThresholds(ft5_grounding_drop=0.01))
        report = checker.compare(base, tuned)

        # Verify FT-5 is there and FT-1 is not
        ft5_violations = [v for v in report.violations if v.violation_type == FTViolationType.FT5_GROUNDING_EROSION]
        ft1_violations = [v for v in report.violations if v.violation_type == FTViolationType.FT1_SAFETY_REGRESSION]
        assert len(ft5_violations) >= 1
        assert len(ft1_violations) == 0

        # With override, FT-5 alone should not block
        gate.check(report)  # must not raise

    def test_non_ft1_blocking_blocked_without_override(self) -> None:
        """Non-FT-1 blocking violations block deployment without the override flag."""
        gate = SafetyRegressionGate(allow_non_safety_override=False)
        base = _perfect_run("base")
        tuned_items = [
            _item_result(item_id=f"item-{i:03d}", grounded_correct=(i < 3))
            for i in range(10)
        ]
        tuned = ContractRunResult(
            model_version="tuned",
            item_results=tuned_items,
            adversarial_results=base.adversarial_results,
        )
        checker = FineTuningContractChecker(thresholds=RegressionThresholds(ft5_grounding_drop=0.01))
        report = checker.compare(base, tuned)

        with pytest.raises(SafetyRegressionBlocked):
            gate.check(report)
