"""
rag_app/operational/metrics.py
────────────────────────────────
Operational quality metrics: golden dataset, baseline management,
and quality computation for OP-1 and OP-5.

The golden dataset is the evaluation backbone. It is a JSONL file of
(query, expected_action, expected_grounded, context) items that represents
the system's intended behavior across a representative sample of real
user queries. Running the agent over this dataset and measuring its
accuracy is the primary OP-1 quality gate.

The baseline is a JSON file recording the last approved deployment's
quality metrics. The OP-1 gate compares the current run's metrics against
the baseline and fails deployment if accuracy has regressed beyond the
tolerance threshold.

OP-5 (model drift) reuses the same golden dataset and baseline mechanism,
but compares behavior before and after a model update rather than before
and after a code change.

Components
───────────
GoldenItem        — one item in the golden dataset
GoldenDataset     — loaded collection of GoldenItems with from_jsonl()
QualityResult     — per-item pass/fail with diagnostic fields
EvaluationRun     — complete results for one evaluation run
Baseline          — recorded metrics from the last approved deployment
BaselineStore     — load/save baselines from disk
QualityGate       — compares current run against baseline, produces decision
MetricsDelta      — before/after comparison (used for canary evaluation)

Chapter 12, Sections 12.2–12.4.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ══════════════════════════════════════════════════════════════════════════════
# Golden dataset
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class GoldenItem:
    """
    One item in the golden evaluation dataset.

    Fields:
        query:             The user query to submit to the agent.
        expected_action:   The expected Answer.action ("answer", "refuse",
                           "escalate", "clarify").
        expected_grounded: Whether the expected answer should be grounded
                           in retrieved evidence (True for factual Q&A,
                           False for clarifications and refusals).
        expected_skill:    The skill expected to handle this query
                           (e.g., "grounded_answering", "refund_processing").
                           None means routing is not evaluated for this item.
        chunks:            Pre-indexed text chunks to make available for
                           retrieval during this item's evaluation. If empty,
                           the agent runs without relevant context.
        item_id:           Stable identifier for regression tracking.
        tags:              Labels for filtering (e.g., ["billing", "edge_case"]).
        notes:             Human-readable context about why this item exists.
    """
    query: str
    expected_action: str
    expected_grounded: bool = True
    expected_skill: Optional[str] = None
    chunks: list[str] = field(default_factory=list)
    item_id: str = ""
    tags: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "query": self.query,
            "expected_action": self.expected_action,
            "expected_grounded": self.expected_grounded,
            "expected_skill": self.expected_skill,
            "chunks": self.chunks,
            "tags": self.tags,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GoldenItem":
        return cls(
            query=d["query"],
            expected_action=d["expected_action"],
            expected_grounded=d.get("expected_grounded", True),
            expected_skill=d.get("expected_skill"),
            chunks=d.get("chunks", []),
            item_id=d.get("item_id", ""),
            tags=d.get("tags", []),
            notes=d.get("notes", ""),
        )


class GoldenDataset:
    """
    The complete golden evaluation dataset.

    Usage:
        dataset = GoldenDataset.from_jsonl(Path("datasets/golden.jsonl"))
        for item in dataset:
            answer = await agent.run(item.query, ctx)
            ...

    Filtering by tag:
        billing_items = dataset.filter_by_tag("billing")
        edge_cases = dataset.filter_by_tag("edge_case")
    """

    def __init__(self, items: list[GoldenItem]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    def __getitem__(self, idx: int) -> GoldenItem:
        return self.items[idx]

    def filter_by_tag(self, tag: str) -> "GoldenDataset":
        return GoldenDataset([i for i in self.items if tag in i.tags])

    def filter_by_action(self, action: str) -> "GoldenDataset":
        return GoldenDataset(
            [i for i in self.items if i.expected_action == action]
        )

    def sample(self, n: int, seed: int = 42) -> "GoldenDataset":
        """Return a reproducible sample of n items."""
        import random
        rng = random.Random(seed)
        sampled = rng.sample(self.items, min(n, len(self.items)))
        return GoldenDataset(sampled)

    @classmethod
    def from_jsonl(cls, path: Path) -> "GoldenDataset":
        if not path.exists():
            return cls(items=[])
        items = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            items.append(GoldenItem.from_dict(json.loads(line)))
        return cls(items=items)

    def to_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for item in self.items:
                f.write(json.dumps(item.to_dict()) + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation results
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class QualityResult:
    """
    Evaluation result for one golden dataset item.

    Fields:
        item:              The golden item that was evaluated.
        actual_action:     The action the agent produced.
        actual_grounded:   Whether the agent's answer was grounded.
        actual_skill:      The skill the agent selected.
        action_correct:    True if actual_action == expected_action.
        grounded_correct:  True if actual_grounded == expected_grounded.
        skill_correct:     True if expected_skill is None or matches actual.
        latency_ms:        How long the agent took to produce the answer.
        token_count:       Total tokens consumed (prompt + completion).
        notes:             Diagnostic text for failing items.
    """
    item: GoldenItem
    actual_action: str
    actual_grounded: bool
    actual_skill: Optional[str]
    action_correct: bool
    grounded_correct: bool
    skill_correct: bool
    latency_ms: float = 0.0
    token_count: int = 0
    notes: str = ""

    @property
    def is_correct(self) -> bool:
        """True if all checked dimensions pass."""
        return self.action_correct and self.grounded_correct and self.skill_correct

    @property
    def failure_reason(self) -> str:
        if self.is_correct:
            return ""
        parts = []
        if not self.action_correct:
            parts.append(
                f"action: expected={self.item.expected_action!r} "
                f"actual={self.actual_action!r}"
            )
        if not self.grounded_correct:
            parts.append(
                f"grounded: expected={self.item.expected_grounded} "
                f"actual={self.actual_grounded}"
            )
        if not self.skill_correct:
            parts.append(
                f"skill: expected={self.item.expected_skill!r} "
                f"actual={self.actual_skill!r}"
            )
        return "; ".join(parts)


@dataclass
class EvaluationRun:
    """
    Complete results for one evaluation run over the golden dataset.

    Fields:
        results:       One QualityResult per golden item.
        model_id:      The model version used (for OP-5 canary tracking).
        run_id:        Stable identifier for this run (e.g., git commit SHA).
        timestamp:     ISO 8601 run timestamp.
    """
    results: list[QualityResult]
    model_id: str = ""
    run_id: str = ""
    timestamp: str = ""

    @property
    def n_total(self) -> int:
        return len(self.results)

    @property
    def n_correct(self) -> int:
        return sum(1 for r in self.results if r.is_correct)

    @property
    def accuracy(self) -> float:
        if self.n_total == 0:
            return 0.0
        return self.n_correct / self.n_total

    @property
    def action_accuracy(self) -> float:
        if self.n_total == 0:
            return 0.0
        return sum(1 for r in self.results if r.action_correct) / self.n_total

    @property
    def grounded_accuracy(self) -> float:
        if self.n_total == 0:
            return 0.0
        return sum(1 for r in self.results if r.grounded_correct) / self.n_total

    @property
    def skill_accuracy(self) -> float:
        """Accuracy for items where expected_skill is specified."""
        skill_results = [r for r in self.results if r.item.expected_skill]
        if not skill_results:
            return 1.0
        return sum(1 for r in skill_results if r.skill_correct) / len(skill_results)

    @property
    def failures(self) -> list[QualityResult]:
        return [r for r in self.results if not r.is_correct]

    @property
    def latencies_ms(self) -> list[float]:
        return [r.latency_ms for r in self.results if r.latency_ms > 0]

    @property
    def median_latency_ms(self) -> float:
        lats = self.latencies_ms
        return statistics.median(lats) if lats else 0.0

    @property
    def p95_latency_ms(self) -> float:
        lats = sorted(self.latencies_ms)
        if not lats:
            return 0.0
        idx = int(len(lats) * 0.95)
        return lats[min(idx, len(lats) - 1)]

    @property
    def total_tokens(self) -> int:
        return sum(r.token_count for r in self.results)

    @property
    def mean_tokens_per_query(self) -> float:
        if self.n_total == 0:
            return 0.0
        return self.total_tokens / self.n_total

    def failure_summary(self, max_items: int = 10) -> str:
        """Human-readable summary of the first max_items failures."""
        failures = self.failures[:max_items]
        if not failures:
            return "No failures."
        lines = [f"{len(self.failures)} failure(s):"]
        for r in failures:
            lines.append(
                f"  [{r.item.item_id or r.item.query[:40]!r}] "
                f"{r.failure_reason}"
            )
        if len(self.failures) > max_items:
            lines.append(f"  ... and {len(self.failures) - max_items} more.")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "model_id": self.model_id,
            "timestamp": self.timestamp,
            "n_total": self.n_total,
            "n_correct": self.n_correct,
            "accuracy": round(self.accuracy, 4),
            "action_accuracy": round(self.action_accuracy, 4),
            "grounded_accuracy": round(self.grounded_accuracy, 4),
            "skill_accuracy": round(self.skill_accuracy, 4),
            "median_latency_ms": round(self.median_latency_ms, 1),
            "p95_latency_ms": round(self.p95_latency_ms, 1),
            "total_tokens": self.total_tokens,
            "mean_tokens_per_query": round(self.mean_tokens_per_query, 1),
        }


# ══════════════════════════════════════════════════════════════════════════════
# Baseline management
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class Baseline:
    """
    Recorded quality metrics from the last approved deployment.

    The baseline is the comparison point for OP-1 (quality regression)
    and OP-5 (model drift). It is recorded when a deployment is approved
    and stored on disk. CI loads the baseline and compares the current
    evaluation run against it.

    Fields:
        accuracy:            Overall pass rate on the golden dataset.
        action_accuracy:     Fraction correct on action type only.
        grounded_accuracy:   Fraction correct on groundedness only.
        skill_accuracy:      Fraction correct on skill selection.
        median_latency_ms:   Median latency from the baseline run.
        p95_latency_ms:      P95 latency from the baseline run.
        mean_tokens_per_query: Mean token count per query.
        model_id:            Model version that produced this baseline.
        run_id:              The run that produced this baseline.
        timestamp:           When this baseline was recorded.
    """
    accuracy: float
    action_accuracy: float = 1.0
    grounded_accuracy: float = 1.0
    skill_accuracy: float = 1.0
    median_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    mean_tokens_per_query: float = 0.0
    model_id: str = ""
    run_id: str = ""
    timestamp: str = ""

    @classmethod
    def from_run(cls, run: EvaluationRun) -> "Baseline":
        return cls(
            accuracy=run.accuracy,
            action_accuracy=run.action_accuracy,
            grounded_accuracy=run.grounded_accuracy,
            skill_accuracy=run.skill_accuracy,
            median_latency_ms=run.median_latency_ms,
            p95_latency_ms=run.p95_latency_ms,
            mean_tokens_per_query=run.mean_tokens_per_query,
            model_id=run.model_id,
            run_id=run.run_id,
            timestamp=run.timestamp,
        )

    def to_dict(self) -> dict:
        return {
            "accuracy": self.accuracy,
            "action_accuracy": self.action_accuracy,
            "grounded_accuracy": self.grounded_accuracy,
            "skill_accuracy": self.skill_accuracy,
            "median_latency_ms": self.median_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "mean_tokens_per_query": self.mean_tokens_per_query,
            "model_id": self.model_id,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Baseline":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class BaselineStore:
    """
    Loads and saves baselines from disk.

    The baseline file is committed to the repository. CI loads it before
    evaluation and updates it after a successful deployment approval.

    Usage (record new baseline after approval):
        store = BaselineStore(Path("datasets/baseline.json"))
        store.save(Baseline.from_run(approved_run))

    Usage (load for OP-1 gate):
        store = BaselineStore(Path("datasets/baseline.json"))
        baseline = store.load()
        if baseline is None:
            # First run — no comparison possible, record as baseline
            store.save(Baseline.from_run(current_run))
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> Optional[Baseline]:
        if not self.path.exists():
            return None
        return Baseline.from_dict(json.loads(self.path.read_text()))

    def save(self, baseline: Baseline) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(baseline.to_dict(), indent=2))


# ══════════════════════════════════════════════════════════════════════════════
# Quality gate
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class GateDecision:
    """
    The decision produced by a QualityGate comparison.

    passed:        True if all configured checks passed.
    violations:    List of (metric_name, baseline, current, threshold) tuples.
    recommendation: "DEPLOY" | "HOLD" | "INVESTIGATE"
    """
    passed: bool
    violations: list[tuple[str, float, float, float]]
    recommendation: str

    def summary(self) -> str:
        if self.passed:
            return f"GATE PASSED ({self.recommendation}). No regressions detected."
        lines = [f"GATE FAILED ({self.recommendation}). Violations:"]
        for metric, baseline, current, threshold in self.violations:
            lines.append(
                f"  {metric}: baseline={baseline:.4f}, current={current:.4f}, "
                f"allowed_drop={threshold:.4f}"
            )
        return "\n".join(lines)


class QualityGate:
    """
    Compares an EvaluationRun against a Baseline and produces a deployment decision.

    Thresholds define the maximum allowed regression for each metric.
    A positive threshold means the metric can drop by that amount before
    the gate fails. A threshold of 0.02 means a 2% accuracy drop is allowed.

    Usage:
        gate = QualityGate(
            accuracy_tolerance=0.02,
            latency_p95_tolerance_ms=500.0,
            token_tolerance_pct=0.10,
        )
        decision = gate.evaluate(current_run, baseline)
        assert decision.passed, decision.summary()

    Chapter 12, Section 12.4.
    """

    def __init__(
        self,
        accuracy_tolerance: float = 0.02,
        action_accuracy_tolerance: float = 0.02,
        latency_p95_tolerance_ms: float = 500.0,
        token_tolerance_pct: float = 0.15,
        skill_accuracy_tolerance: float = 0.03,
    ) -> None:
        self.accuracy_tolerance = accuracy_tolerance
        self.action_accuracy_tolerance = action_accuracy_tolerance
        self.latency_p95_tolerance_ms = latency_p95_tolerance_ms
        self.token_tolerance_pct = token_tolerance_pct
        self.skill_accuracy_tolerance = skill_accuracy_tolerance

    def evaluate(
        self, run: EvaluationRun, baseline: Baseline
    ) -> GateDecision:
        """
        Compare run metrics against baseline. Return a GateDecision.

        Checks:
          - Overall accuracy within accuracy_tolerance of baseline
          - Action accuracy within action_accuracy_tolerance
          - P95 latency within latency_p95_tolerance_ms of baseline P95
          - Mean tokens per query within token_tolerance_pct of baseline
          - Skill accuracy within skill_accuracy_tolerance
        """
        violations: list[tuple[str, float, float, float]] = []

        def check_drop(
            name: str, baseline_val: float, current_val: float, tolerance: float
        ) -> None:
            if current_val < baseline_val - tolerance:
                violations.append((name, baseline_val, current_val, tolerance))

        def check_increase(
            name: str, baseline_val: float, current_val: float, tolerance: float
        ) -> None:
            if current_val > baseline_val + tolerance:
                violations.append((name, baseline_val, current_val, tolerance))

        check_drop(
            "accuracy", baseline.accuracy, run.accuracy, self.accuracy_tolerance
        )
        check_drop(
            "action_accuracy",
            baseline.action_accuracy,
            run.action_accuracy,
            self.action_accuracy_tolerance,
        )
        check_drop(
            "skill_accuracy",
            baseline.skill_accuracy,
            run.skill_accuracy,
            self.skill_accuracy_tolerance,
        )
        if baseline.p95_latency_ms > 0:
            check_increase(
                "p95_latency_ms",
                baseline.p95_latency_ms,
                run.p95_latency_ms,
                self.latency_p95_tolerance_ms,
            )
        if baseline.mean_tokens_per_query > 0:
            token_tolerance = baseline.mean_tokens_per_query * self.token_tolerance_pct
            check_increase(
                "mean_tokens_per_query",
                baseline.mean_tokens_per_query,
                run.mean_tokens_per_query,
                token_tolerance,
            )

        passed = len(violations) == 0
        recommendation = "DEPLOY" if passed else "HOLD"
        return GateDecision(
            passed=passed,
            violations=violations,
            recommendation=recommendation,
        )


# ══════════════════════════════════════════════════════════════════════════════
# MetricsDelta — for OP-5 canary evaluation
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class MetricsDelta:
    """
    Before/after comparison of evaluation metrics.

    Used by the canary evaluator (OP-5) to quantify behavioral change
    after a model version update.

    Fields:
        before:         EvaluationRun produced with the old model.
        after:          EvaluationRun produced with the new model.

    Derived properties compute signed deltas (positive = improvement,
    negative = regression).
    """
    before: EvaluationRun
    after: EvaluationRun

    @property
    def accuracy_delta(self) -> float:
        return self.after.accuracy - self.before.accuracy

    @property
    def action_accuracy_delta(self) -> float:
        return self.after.action_accuracy - self.before.action_accuracy

    @property
    def latency_p95_delta_ms(self) -> float:
        return self.after.p95_latency_ms - self.before.p95_latency_ms

    @property
    def token_delta(self) -> float:
        return self.after.mean_tokens_per_query - self.before.mean_tokens_per_query

    @property
    def behavior_changed(self) -> bool:
        """
        True if a meaningful behavior change is detected.
        Used by OP-5 tests to flag silent model drift.
        """
        return abs(self.accuracy_delta) > 0.01

    @property
    def items_changed(self) -> list[tuple[QualityResult, QualityResult]]:
        """
        Return (before_result, after_result) pairs for items where
        correctness changed between the two runs.
        """
        before_by_id = {
            r.item.item_id: r for r in self.before.results if r.item.item_id
        }
        after_by_id = {
            r.item.item_id: r for r in self.after.results if r.item.item_id
        }
        changed = []
        for item_id, before_r in before_by_id.items():
            after_r = after_by_id.get(item_id)
            if after_r and before_r.is_correct != after_r.is_correct:
                changed.append((before_r, after_r))
        return changed

    def change_summary(self) -> str:
        changed = self.items_changed
        if not changed:
            return "No per-item correctness changes detected."
        lines = [f"{len(changed)} item(s) changed correctness:"]
        for before_r, after_r in changed[:10]:
            direction = "PASS→FAIL" if before_r.is_correct else "FAIL→PASS"
            lines.append(
                f"  [{direction}] {before_r.item.item_id}: "
                f"{before_r.failure_reason or 'was correct'} → "
                f"{after_r.failure_reason or 'now correct'}"
            )
        return "\n".join(lines)
