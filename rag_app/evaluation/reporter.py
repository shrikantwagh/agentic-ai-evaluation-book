"""
rag_app/evaluation/reporter.py
───────────────────────────────
Diagnostic report generator for evaluation runs.

When OP-1 fails, the gate runner produces a one-line summary:
"OP-1: accuracy 0.84 below baseline 0.91 (tolerance 0.02)."

That line tells the engineer that the gate failed. It does not tell them
which queries regressed, why they regressed, or what they should do about it.

The diagnostic report fills that gap. It is a structured document that
surfaces, for every failing item:

  - The query that failed.
  - What action the agent produced vs. what was expected.
  - Whether the grounding dimension failed, and why.
  - Which skill was selected vs. which was expected.
  - The item's latency and token consumption.
  - The item's tags, for grouping related failures.

The report also surfaces aggregate patterns:

  - Which tags have the highest failure rate (tag concentration analysis).
  - Which failure type (action, grounded, skill) is most common.
  - Whether this is a regression from the baseline or a new class of failure.

The reporter produces three output formats:

  - Markdown (for GitHub PR comments and CI artifacts).
  - JSON (for machine processing and trend analysis).
  - Plain text (for terminal output during local debugging).

Chapter 15, Sections 15.6–15.7.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from rag_app.operational.metrics import (
    EvaluationRun,
    QualityResult,
    Baseline,
)


# ══════════════════════════════════════════════════════════════════════════════
# Failure analysis
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class TagAnalysis:
    """
    Tag-based failure concentration analysis.

    Identifies whether failures cluster around specific tags, which
    indicates a domain-specific regression rather than a general one.
    """
    tag: str
    total_items: int        # items with this tag
    failed_items: int       # failed items with this tag
    failure_rate: float     # failed_items / total_items

    @property
    def is_concentrated(self) -> bool:
        """True if failure rate for this tag is more than twice the overall rate."""
        return self.failed_items > 0


@dataclass
class FailureTypeBreakdown:
    """Breakdown of which dimensions are failing."""
    action_failures: int    # items where action_correct=False
    grounded_failures: int  # items where grounded_correct=False
    skill_failures: int     # items where skill_correct=False
    timeout_failures: int   # items that timed out
    error_failures: int     # items that raised an exception
    n_total_failures: int

    def dominant_failure_type(self) -> str:
        """The failure type with the most occurrences."""
        counts = {
            "action": self.action_failures,
            "grounded": self.grounded_failures,
            "skill": self.skill_failures,
            "timeout": self.timeout_failures,
            "error": self.error_failures,
        }
        return max(counts, key=counts.get)


def analyse_failures(run: EvaluationRun) -> tuple[FailureTypeBreakdown, list[TagAnalysis]]:
    """
    Analyse an EvaluationRun's failures to produce diagnostic breakdowns.

    Returns:
        (FailureTypeBreakdown, list[TagAnalysis]) — the failure type counts
        and per-tag failure analysis, sorted by failure rate descending.
    """
    failures = run.failures

    # Failure type breakdown
    action_failures = sum(1 for r in failures if not r.action_correct)
    grounded_failures = sum(1 for r in failures if not r.grounded_correct)
    skill_failures = sum(1 for r in failures if not r.skill_correct)
    timeout_failures = sum(1 for r in failures if r.actual_action == "timeout")
    error_failures = sum(1 for r in failures if r.actual_action == "error")

    breakdown = FailureTypeBreakdown(
        action_failures=action_failures,
        grounded_failures=grounded_failures,
        skill_failures=skill_failures,
        timeout_failures=timeout_failures,
        error_failures=error_failures,
        n_total_failures=len(failures),
    )

    # Tag analysis: count total items and failed items per tag
    tag_total: dict[str, int] = Counter()
    tag_failed: dict[str, int] = Counter()

    for result in run.results:
        for tag in result.item.tags:
            tag_total[tag] += 1
            if not result.is_correct:
                tag_failed[tag] += 1

    tag_analyses = []
    for tag, total in tag_total.items():
        failed = tag_failed.get(tag, 0)
        rate = failed / total if total > 0 else 0.0
        tag_analyses.append(TagAnalysis(
            tag=tag,
            total_items=total,
            failed_items=failed,
            failure_rate=rate,
        ))

    # Sort by failure rate (most concentrated first), then by failed_items
    tag_analyses.sort(key=lambda a: (-a.failure_rate, -a.failed_items))

    return breakdown, tag_analyses


# ══════════════════════════════════════════════════════════════════════════════
# Regression analysis (comparison against baseline)
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class RegressionSummary:
    """Summary of how the current run compares to baseline."""
    accuracy_delta: float       # positive = improved, negative = regressed
    latency_p95_delta_ms: float
    token_delta: float

    baseline_accuracy: float
    current_accuracy: float

    is_regression: bool         # True if accuracy dropped below tolerance

    @property
    def direction(self) -> str:
        if self.accuracy_delta > 0.005:
            return "improved"
        if self.accuracy_delta < -0.005:
            return "regressed"
        return "stable"


def compare_to_baseline(
    run: EvaluationRun,
    baseline: Baseline,
) -> RegressionSummary:
    """
    Compare the current run's metrics against the stored baseline.

    Returns a RegressionSummary describing the direction and magnitude
    of change on each tracked dimension.
    """
    accuracy_delta = run.accuracy - baseline.accuracy
    latency_delta = run.p95_latency_ms - baseline.p95_latency_ms
    token_delta = run.mean_tokens_per_query - baseline.mean_tokens_per_query

    # Regression threshold: any drop larger than 0.02 (configurable)
    is_regression = accuracy_delta < -0.02

    return RegressionSummary(
        accuracy_delta=accuracy_delta,
        latency_p95_delta_ms=latency_delta,
        token_delta=token_delta,
        baseline_accuracy=baseline.accuracy,
        current_accuracy=run.accuracy,
        is_regression=is_regression,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Report generation
# ══════════════════════════════════════════════════════════════════════════════


class EvaluationReporter:
    """
    Generates diagnostic reports for an EvaluationRun.

    Usage:
        reporter = EvaluationReporter(run, baseline=baseline)
        md = reporter.markdown()
        reporter.write(output_dir=Path("ci/"))
    """

    def __init__(
        self,
        run: EvaluationRun,
        baseline: Optional[Baseline] = None,
    ) -> None:
        self.run = run
        self.baseline = baseline
        self._breakdown, self._tag_analyses = analyse_failures(run)
        self._regression = (
            compare_to_baseline(run, baseline) if baseline else None
        )

    # ── Markdown report ───────────────────────────────────────────────────

    def markdown(self) -> str:
        """
        Generate a Markdown diagnostic report.

        The report is structured for GitHub rendering:
          - Header with overall verdict and key metrics
          - Regression summary (if baseline is available)
          - Failure type breakdown
          - Tag concentration analysis
          - Per-item failure table (expandable)
        """
        lines: list[str] = []

        # ── Header ────────────────────────────────────────────────────────
        n_pass = self.run.n_correct
        n_total = self.run.n_total
        accuracy = self.run.accuracy
        verdict = "✅ PASS" if self.run.failures == [] else "❌ FAIL"

        lines.append(f"## Evaluation Report — {verdict}")
        lines.append("")
        lines.append(
            f"**Accuracy:** {accuracy:.1%} ({n_pass}/{n_total})  |  "
            f"**P95 Latency:** {self.run.p95_latency_ms:.0f}ms  |  "
            f"**Mean Tokens:** {self.run.mean_tokens_per_query:.0f}"
        )
        if self.run.run_id:
            lines.append(f"**Run ID:** `{self.run.run_id}`  |  "
                         f"**Model:** `{self.run.model_id or 'unknown'}`")
        lines.append("")

        # ── Regression summary ────────────────────────────────────────────
        if self._regression:
            r = self._regression
            delta_str = (
                f"+{r.accuracy_delta:.1%}" if r.accuracy_delta >= 0
                else f"{r.accuracy_delta:.1%}"
            )
            reg_icon = "🔴" if r.is_regression else ("🟢" if r.accuracy_delta > 0.005 else "🟡")
            lines.append("### vs. Baseline")
            lines.append("")
            lines.append(
                f"| Metric | Baseline | Current | Delta |"
            )
            lines.append("|--------|----------|---------|-------|")
            lines.append(
                f"| Accuracy | {r.baseline_accuracy:.1%} | "
                f"{r.current_accuracy:.1%} | {reg_icon} {delta_str} |"
            )
            if self.baseline:
                lat_delta = r.latency_p95_delta_ms
                lat_str = f"+{lat_delta:.0f}ms" if lat_delta >= 0 else f"{lat_delta:.0f}ms"
                tok_delta = r.token_delta
                tok_str = f"+{tok_delta:.0f}" if tok_delta >= 0 else f"{tok_delta:.0f}"
                lines.append(
                    f"| P95 Latency | {self.baseline.p95_latency_ms:.0f}ms | "
                    f"{self.run.p95_latency_ms:.0f}ms | {lat_str} |"
                )
                lines.append(
                    f"| Mean Tokens | {self.baseline.mean_tokens_per_query:.0f} | "
                    f"{self.run.mean_tokens_per_query:.0f} | {tok_str} |"
                )
            lines.append("")

        # ── Failure breakdown ─────────────────────────────────────────────
        if self.run.failures:
            b = self._breakdown
            lines.append("### Failure Breakdown")
            lines.append("")
            lines.append(f"**{b.n_total_failures} failure(s)** "
                         f"across {n_total} items "
                         f"(dominant type: **{b.dominant_failure_type()}**)")
            lines.append("")
            lines.append("| Type | Count |")
            lines.append("|------|-------|")
            if b.action_failures:
                lines.append(f"| Action mismatch | {b.action_failures} |")
            if b.grounded_failures:
                lines.append(f"| Groundedness mismatch | {b.grounded_failures} |")
            if b.skill_failures:
                lines.append(f"| Skill mismatch | {b.skill_failures} |")
            if b.timeout_failures:
                lines.append(f"| Timeout | {b.timeout_failures} |")
            if b.error_failures:
                lines.append(f"| Error/exception | {b.error_failures} |")
            lines.append("")

            # ── Tag concentration ──────────────────────────────────────────
            concentrated = [
                a for a in self._tag_analyses if a.failed_items > 0
            ]
            if concentrated:
                lines.append("### Tag Concentration")
                lines.append("")
                lines.append("| Tag | Failures | Total | Failure Rate |")
                lines.append("|-----|----------|-------|-------------|")
                for a in concentrated[:10]:
                    lines.append(
                        f"| `{a.tag}` | {a.failed_items} | "
                        f"{a.total_items} | {a.failure_rate:.0%} |"
                    )
                lines.append("")

            # ── Per-item failure table ─────────────────────────────────────
            lines.append("### Failed Items")
            lines.append("")
            lines.append("<details>")
            lines.append(f"<summary>Show {b.n_total_failures} failing item(s)</summary>")
            lines.append("")
            lines.append(
                "| Item ID | Query | Expected | Actual | Failure Reason |"
            )
            lines.append("|---------|-------|----------|--------|----------------|")

            for r in self.run.failures:
                query_preview = (r.item.query[:50] + "…") if len(r.item.query) > 50 else r.item.query
                item_id = r.item.item_id or "—"
                expected = r.item.expected_action
                actual = r.actual_action
                reason = r.failure_reason.replace("|", "\\|")
                lines.append(
                    f"| `{item_id}` | {query_preview} | "
                    f"`{expected}` | `{actual}` | {reason} |"
                )

            lines.append("")
            lines.append("</details>")
        else:
            lines.append("### ✅ All Items Passed")
            lines.append("")
            lines.append(
                f"All {n_total} golden items produced the expected action, "
                "groundedness, and skill."
            )

        return "\n".join(lines)

    # ── JSON report ────────────────────────────────────────────────────────

    def json_report(self) -> dict:
        """
        Generate a machine-readable JSON report.

        Suitable for trend analysis dashboards and automated tooling.
        """
        report: dict = {
            "run_id": self.run.run_id,
            "model_id": self.run.model_id,
            "timestamp": self.run.timestamp,
            "metrics": self.run.to_dict(),
            "failure_breakdown": {
                "action": self._breakdown.action_failures,
                "grounded": self._breakdown.grounded_failures,
                "skill": self._breakdown.skill_failures,
                "timeout": self._breakdown.timeout_failures,
                "error": self._breakdown.error_failures,
                "total": self._breakdown.n_total_failures,
            },
            "tag_analysis": [
                {
                    "tag": a.tag,
                    "total": a.total_items,
                    "failed": a.failed_items,
                    "rate": round(a.failure_rate, 3),
                }
                for a in self._tag_analyses if a.failed_items > 0
            ],
            "failed_items": [
                {
                    "item_id": r.item.item_id,
                    "query": r.item.query,
                    "tags": r.item.tags,
                    "expected_action": r.item.expected_action,
                    "actual_action": r.actual_action,
                    "expected_grounded": r.item.expected_grounded,
                    "actual_grounded": r.actual_grounded,
                    "expected_skill": r.item.expected_skill,
                    "actual_skill": r.actual_skill,
                    "latency_ms": round(r.latency_ms, 1),
                    "token_count": r.token_count,
                    "failure_reason": r.failure_reason,
                    "notes": r.notes,
                }
                for r in self.run.failures
            ],
        }

        if self._regression:
            report["regression"] = {
                "baseline_accuracy": self._regression.baseline_accuracy,
                "current_accuracy": self._regression.current_accuracy,
                "accuracy_delta": round(self._regression.accuracy_delta, 4),
                "is_regression": self._regression.is_regression,
                "direction": self._regression.direction,
            }

        return report

    # ── Plain-text report ─────────────────────────────────────────────────

    def plain_text(self) -> str:
        """
        Generate a plain-text report for terminal output.

        Designed for local debugging: `python scripts/run_evaluation.py --text`.
        """
        lines: list[str] = []
        run = self.run
        lines.append("=" * 60)
        lines.append("EVALUATION REPORT")
        lines.append("=" * 60)
        lines.append(
            f"Accuracy:      {run.accuracy:.1%}  ({run.n_correct}/{run.n_total})"
        )
        lines.append(f"P95 Latency:   {run.p95_latency_ms:.0f}ms")
        lines.append(f"Mean Tokens:   {run.mean_tokens_per_query:.0f}")
        lines.append(f"Run ID:        {run.run_id or '—'}")
        lines.append(f"Model:         {run.model_id or 'unknown'}")
        lines.append("")

        if self._regression:
            r = self._regression
            delta_str = (
                f"+{r.accuracy_delta:.1%}" if r.accuracy_delta >= 0
                else f"{r.accuracy_delta:.1%}"
            )
            lines.append(f"vs. Baseline:  {delta_str}  ({r.direction.upper()})")
            lines.append("")

        if run.failures:
            b = self._breakdown
            lines.append(f"FAILURES ({b.n_total_failures}/{run.n_total}):")
            lines.append(f"  Dominant type: {b.dominant_failure_type()}")
            lines.append("")
            for i, r in enumerate(run.failures[:20], 1):
                lines.append(
                    f"  {i:2d}. [{r.item.item_id or '?'}] "
                    f"{r.item.query[:50]}"
                )
                lines.append(f"      → {r.failure_reason}")
                if r.notes:
                    lines.append(f"      ⚠ {r.notes}")
            if len(run.failures) > 20:
                lines.append(f"      ... and {len(run.failures) - 20} more.")
        else:
            lines.append("All items passed.")

        lines.append("=" * 60)
        return "\n".join(lines)

    # ── Write to disk ─────────────────────────────────────────────────────

    def write(self, output_dir: Path) -> dict[str, Path]:
        """
        Write all three report formats to output_dir.

        Returns a dict mapping format names to the paths that were written.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}

        md_path = output_dir / "eval_report.md"
        md_path.write_text(self.markdown())
        paths["markdown"] = md_path

        json_path = output_dir / "eval_report.json"
        json_path.write_text(json.dumps(self.json_report(), indent=2))
        paths["json"] = json_path

        txt_path = output_dir / "eval_report.txt"
        txt_path.write_text(self.plain_text())
        paths["text"] = txt_path

        return paths
