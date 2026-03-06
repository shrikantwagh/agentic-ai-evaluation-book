"""
tests/test_observability.py
────────────────────────────
Tests for the production observability module.

The observability stack has the same failure modes as the test infrastructure
from Chapter 14: if the metric extraction is wrong, every drift detection
that depends on it produces false results. If the DriftDetector's threshold
logic is inverted, it either fires constantly (false alarms) or never fires
(silent failures).

These tests verify correctness of:
  - SpanMetrics extraction from span lists
  - MetricWindow aggregation (percentiles, distributions)
  - AlertRule threshold logic (warn/critical boundaries, relative vs absolute)
  - DriftDetector comparison (all rules evaluated, sorting, min_n enforcement)
  - SpanAggregator lifecycle (baseline/current split, freeze semantics)
  - OTelSpanExporter conversion (OTEL dict format, resource attributes)

Chapter 17.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

import pytest

from rag_app.observability.metrics import (
    AlertRule,
    AlertSeverity,
    DriftAlert,
    DriftDetector,
    MetricWindow,
    SpanAggregator,
    SpanMetrics,
    WindowStats,
    _percentile,
    default_alert_rules,
    extract_span_metrics,
)
from rag_app.observability.otel import (
    JsonlSpanExporter,
    OTelSpanExporter,
    span_to_otel_dict,
)


# ══════════════════════════════════════════════════════════════════════════════
# Minimal Span stub (mirrors InMemoryTracer's Span without importing it)
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class StubSpan:
    """
    Minimal span for observability tests. Mirrors the fields that
    extract_span_metrics() accesses from real Span objects.
    """
    name: str
    span_id: str = "span-001"
    start_time_ms: float = 0.0
    end_time_ms: float = 100.0
    status: str = "ok"
    attributes: dict = None

    def __post_init__(self):
        if self.attributes is None:
            self.attributes = {}

    @property
    def duration_ms(self) -> float:
        return self.end_time_ms - self.start_time_ms


def _make_run_spans(
    total_ms: float = 500.0,
    llm_ms: float = 300.0,
    retrieval_ms: float = 100.0,
    token_count: int = 1000,
    result_count: int = 5,
    skill: str = "grounded_answering",
    action: str = "answer",
    tool_calls: int = 0,
    tool_blocks: int = 0,
    error: bool = False,
) -> list[StubSpan]:
    """Build a representative set of spans for one agent run."""
    spans = [
        StubSpan(
            name="agent.run",
            end_time_ms=total_ms,
            status="error" if error else "ok",
        ),
        StubSpan(
            name="skill.select",
            attributes={"skill": skill},
        ),
        StubSpan(
            name="retrieval.call",
            end_time_ms=retrieval_ms,
            attributes={"result_count": result_count},
        ),
        StubSpan(
            name="llm.generate",
            end_time_ms=llm_ms,
            attributes={"token_count": token_count},
        ),
        StubSpan(
            name="answer.validate",
            attributes={"action": action},
        ),
    ]
    for _ in range(tool_calls):
        spans.append(StubSpan(name="tool.call"))
    for _ in range(tool_blocks):
        spans.append(StubSpan(name="tool.blocked"))
    return spans


# ══════════════════════════════════════════════════════════════════════════════
# _percentile
# ══════════════════════════════════════════════════════════════════════════════


class TestPercentile:
    """Tests for the percentile helper used in MetricWindow.stats()."""

    def test_p50_of_uniform_data(self) -> None:
        data = [100.0, 200.0, 300.0, 400.0, 500.0]
        assert _percentile(data, 50) == 300.0

    def test_p95_of_ten_items(self) -> None:
        data = [float(i) for i in range(1, 11)]
        # p95: idx = int(10 * 0.95) = 9, data[9] = 10
        assert _percentile(data, 95) == 10.0

    def test_empty_data_returns_zero(self) -> None:
        assert _percentile([], 50) == 0.0

    def test_single_item_returns_it(self) -> None:
        assert _percentile([42.0], 50) == 42.0
        assert _percentile([42.0], 95) == 42.0


# ══════════════════════════════════════════════════════════════════════════════
# extract_span_metrics
# ══════════════════════════════════════════════════════════════════════════════


class TestExtractSpanMetrics:
    """Tests for SpanMetrics extraction from span lists."""

    def test_extracts_total_latency_from_agent_run(self) -> None:
        spans = _make_run_spans(total_ms=750.0)
        m = extract_span_metrics(spans)
        assert m.total_latency_ms == 750.0

    def test_extracts_llm_latency(self) -> None:
        spans = _make_run_spans(llm_ms=350.0)
        m = extract_span_metrics(spans)
        assert m.llm_latency_ms == 350.0

    def test_extracts_retrieval_latency(self) -> None:
        spans = _make_run_spans(retrieval_ms=120.0)
        m = extract_span_metrics(spans)
        assert m.retrieval_latency_ms == 120.0

    def test_extracts_token_count(self) -> None:
        spans = _make_run_spans(token_count=1500)
        m = extract_span_metrics(spans)
        assert m.token_count == 1500

    def test_extracts_retrieved_chunks(self) -> None:
        spans = _make_run_spans(result_count=7)
        m = extract_span_metrics(spans)
        assert m.retrieved_chunks == 7

    def test_extracts_skill_selected(self) -> None:
        spans = _make_run_spans(skill="refund_processing")
        m = extract_span_metrics(spans)
        assert m.skill_selected == "refund_processing"

    def test_extracts_action(self) -> None:
        spans = _make_run_spans(action="refuse")
        m = extract_span_metrics(spans)
        assert m.action == "refuse"

    def test_counts_tool_calls(self) -> None:
        spans = _make_run_spans(tool_calls=2)
        m = extract_span_metrics(spans)
        assert m.tool_calls == 2

    def test_counts_tool_blocks(self) -> None:
        spans = _make_run_spans(tool_blocks=1)
        m = extract_span_metrics(spans)
        assert m.tool_blocks == 1

    def test_error_detected_from_error_status(self) -> None:
        spans = _make_run_spans(error=True)
        m = extract_span_metrics(spans)
        assert m.error is True

    def test_no_error_for_ok_spans(self) -> None:
        spans = _make_run_spans(error=False)
        m = extract_span_metrics(spans)
        assert m.error is False

    def test_span_names_recorded(self) -> None:
        spans = _make_run_spans()
        m = extract_span_metrics(spans)
        assert "agent.run" in m.span_names
        assert "llm.generate" in m.span_names
        assert "retrieval.call" in m.span_names

    def test_empty_spans_produces_defaults(self) -> None:
        """Empty span list must produce zero-valued SpanMetrics, not raise."""
        m = extract_span_metrics([])
        assert m.total_latency_ms == 0.0
        assert m.token_count == 0
        assert m.error is False

    def test_missing_attributes_produce_defaults(self) -> None:
        """A span with no attributes must not raise — uses attribute defaults."""
        span = StubSpan(name="llm.generate", attributes={})
        m = extract_span_metrics([span])
        assert m.token_count == 0
        assert m.llm_latency_ms == 100.0  # duration_ms = end_time - start_time


# ══════════════════════════════════════════════════════════════════════════════
# MetricWindow
# ══════════════════════════════════════════════════════════════════════════════


class TestMetricWindow:
    """Tests for rolling MetricWindow aggregation."""

    def test_empty_window_returns_n_zero(self) -> None:
        window = MetricWindow()
        stats = window.stats()
        assert stats.n == 0

    def test_n_reflects_number_of_entries(self) -> None:
        window = MetricWindow()
        for _ in range(5):
            window.add(SpanMetrics(total_latency_ms=500.0))
        assert window.stats().n == 5

    def test_p95_latency_computed_correctly(self) -> None:
        window = MetricWindow()
        # 10 entries: 9 fast, 1 slow — p95 should be the slow one
        for _ in range(9):
            window.add(SpanMetrics(total_latency_ms=500.0))
        window.add(SpanMetrics(total_latency_ms=5000.0))
        stats = window.stats()
        assert stats.p95_latency_ms == 5000.0

    def test_mean_tokens_computed(self) -> None:
        window = MetricWindow()
        window.add(SpanMetrics(token_count=1000))
        window.add(SpanMetrics(token_count=2000))
        stats = window.stats()
        assert stats.mean_tokens == 1500.0

    def test_error_rate_computed(self) -> None:
        window = MetricWindow()
        window.add(SpanMetrics(error=True))
        window.add(SpanMetrics(error=True))
        window.add(SpanMetrics(error=False))
        stats = window.stats()
        assert abs(stats.error_rate - 2/3) < 0.001

    def test_action_distribution_normalized(self) -> None:
        window = MetricWindow()
        for _ in range(8):
            window.add(SpanMetrics(action="answer"))
        for _ in range(2):
            window.add(SpanMetrics(action="refuse"))
        stats = window.stats()
        assert abs(stats.action_distribution.get("answer", 0) - 0.8) < 0.01
        assert abs(stats.action_distribution.get("refuse", 0) - 0.2) < 0.01

    def test_refusal_rate_matches_action_distribution(self) -> None:
        window = MetricWindow()
        for _ in range(3):
            window.add(SpanMetrics(action="refuse"))
        for _ in range(7):
            window.add(SpanMetrics(action="answer"))
        stats = window.stats()
        assert abs(stats.refusal_rate - 0.3) < 0.01

    def test_max_size_enforced(self) -> None:
        """Window with max_size=5 must drop oldest entries when full."""
        window = MetricWindow(max_size=5)
        for i in range(10):
            window.add(SpanMetrics(token_count=i * 100))
        assert len(window) == 5
        # Most recent entries should be the last 5 (tokens 500–900)
        stats = window.stats()
        assert stats.mean_tokens == 700.0  # mean of 500,600,700,800,900

    def test_len_is_number_of_entries(self) -> None:
        window = MetricWindow()
        assert len(window) == 0
        window.add(SpanMetrics())
        assert len(window) == 1


# ══════════════════════════════════════════════════════════════════════════════
# AlertRule
# ══════════════════════════════════════════════════════════════════════════════


class TestAlertRule:
    """Tests for AlertRule threshold logic."""

    def _make_rule(
        self,
        direction: str = "increase",
        relative: bool = True,
        warn: float = 0.10,
        critical: float = 0.30,
        min_n: int = 1,
    ) -> AlertRule:
        return AlertRule(
            metric="p95_latency_ms",
            warn_threshold=warn,
            critical_threshold=critical,
            direction=direction,
            relative=relative,
            contract="OP-2",
            min_n=min_n,
        )

    def test_within_bounds_returns_none(self) -> None:
        rule = self._make_rule(warn=0.10, critical=0.30)
        alert = rule.check(baseline_value=1000.0, current_value=1050.0, n=100)
        # 5% increase, threshold is 10% — within bounds
        assert alert is None

    def test_warn_threshold_triggers_warn_alert(self) -> None:
        rule = self._make_rule(warn=0.10, critical=0.30)
        alert = rule.check(baseline_value=1000.0, current_value=1200.0, n=100)
        # 20% increase, warn=10% → WARN
        assert alert is not None
        assert alert.severity == AlertSeverity.WARN

    def test_critical_threshold_triggers_critical_alert(self) -> None:
        rule = self._make_rule(warn=0.10, critical=0.30)
        alert = rule.check(baseline_value=1000.0, current_value=1400.0, n=100)
        # 40% increase, critical=30% → CRITICAL
        assert alert is not None
        assert alert.severity == AlertSeverity.CRITICAL

    def test_decrease_direction_fires_on_drop(self) -> None:
        rule = self._make_rule(direction="decrease", warn=0.10, critical=0.30)
        alert = rule.check(baseline_value=0.90, current_value=0.70, n=100)
        # 22% drop, warn=10% → WARN
        assert alert is not None
        assert alert.severity == AlertSeverity.WARN

    def test_decrease_direction_not_triggered_by_increase(self) -> None:
        rule = self._make_rule(direction="decrease", warn=0.10)
        alert = rule.check(baseline_value=1000.0, current_value=1200.0, n=100)
        # Increase, but rule fires on decrease — no alert
        assert alert is None

    def test_absolute_threshold(self) -> None:
        rule = self._make_rule(relative=False, warn=50.0, critical=200.0)
        alert = rule.check(baseline_value=1000.0, current_value=1060.0, n=100)
        # Increase of 60, warn=50 (absolute) → WARN
        assert alert is not None
        assert alert.severity == AlertSeverity.WARN

    def test_min_n_not_met_returns_none(self) -> None:
        """Rule must not fire when there are fewer samples than min_n."""
        rule = self._make_rule(min_n=50)
        alert = rule.check(baseline_value=1000.0, current_value=2000.0, n=10)
        # 100% increase but only 10 samples — not enough to fire
        assert alert is None, (
            "AlertRule must not fire when n < min_n. "
            "Small samples produce statistically unreliable estimates."
        )

    def test_alert_contains_delta_and_values(self) -> None:
        rule = self._make_rule(warn=0.10)
        alert = rule.check(baseline_value=1000.0, current_value=1200.0, n=100)
        assert alert.baseline_value == 1000.0
        assert alert.current_value == 1200.0
        assert alert.delta == 200.0

    def test_alert_message_contains_contract_code(self) -> None:
        rule = AlertRule(
            metric="p95_latency_ms",
            warn_threshold=0.10,
            critical_threshold=0.30,
            contract="OP-2",
            min_n=1,
        )
        alert = rule.check(baseline_value=1000.0, current_value=1200.0, n=100)
        assert "OP-2" in alert.message

    def test_alert_message_contains_metric_name(self) -> None:
        rule = self._make_rule(warn=0.10)
        alert = rule.check(baseline_value=1000.0, current_value=1200.0, n=100)
        assert "p95_latency_ms" in alert.message


# ══════════════════════════════════════════════════════════════════════════════
# DriftDetector
# ══════════════════════════════════════════════════════════════════════════════


class TestDriftDetector:
    """Tests for DriftDetector multi-rule evaluation."""

    def _make_stats(
        self,
        n: int = 100,
        p95: float = 1000.0,
        p50: float = 500.0,
        mean_tokens: float = 1000.0,
        refusal_rate: float = 0.05,
        escalation_rate: float = 0.02,
        error_rate: float = 0.00,
    ) -> WindowStats:
        return WindowStats(
            n=n,
            p95_latency_ms=p95,
            p50_latency_ms=p50,
            mean_tokens=mean_tokens,
            refusal_rate=refusal_rate,
            escalation_rate=escalation_rate,
            error_rate=error_rate,
        )

    def test_no_alerts_when_all_within_bounds(self) -> None:
        detector = DriftDetector(rules=default_alert_rules())
        baseline = self._make_stats(p95=1000.0, mean_tokens=1000.0)
        current = self._make_stats(p95=1050.0, mean_tokens=1050.0)  # +5%
        alerts = detector.check(baseline, current)
        assert len(alerts) == 0

    def test_latency_increase_fires_op2_alert(self) -> None:
        detector = DriftDetector(rules=[
            AlertRule("p95_latency_ms", warn_threshold=0.15, critical_threshold=0.50,
                      direction="increase", relative=True, contract="OP-2", min_n=1),
        ])
        baseline = self._make_stats(p95=1000.0)
        current = self._make_stats(p95=1300.0)  # +30% — exceeds warn (15%)
        alerts = detector.check(baseline, current)
        assert len(alerts) == 1
        assert alerts[0].contract == "OP-2"

    def test_token_increase_fires_op3_alert(self) -> None:
        detector = DriftDetector(rules=[
            AlertRule("mean_tokens", warn_threshold=0.20, critical_threshold=0.50,
                      direction="increase", relative=True, contract="OP-3", min_n=1),
        ])
        baseline = self._make_stats(mean_tokens=1000.0)
        current = self._make_stats(mean_tokens=1300.0)  # +30%
        alerts = detector.check(baseline, current)
        assert len(alerts) == 1
        assert alerts[0].contract == "OP-3"

    def test_refusal_rate_increase_fires_op5_alert(self) -> None:
        detector = DriftDetector(rules=[
            AlertRule("refusal_rate", warn_threshold=0.05, critical_threshold=0.15,
                      direction="increase", relative=False, contract="OP-5", min_n=1),
        ])
        baseline = self._make_stats(refusal_rate=0.05)
        current = self._make_stats(refusal_rate=0.15)  # +10pp — exceeds warn (5pp)
        alerts = detector.check(baseline, current)
        assert len(alerts) == 1
        assert alerts[0].contract == "OP-5"

    def test_multiple_rules_can_all_fire(self) -> None:
        rules = [
            AlertRule("p95_latency_ms", 0.10, 0.30, min_n=1),
            AlertRule("mean_tokens", 0.10, 0.30, min_n=1),
        ]
        detector = DriftDetector(rules=rules)
        baseline = self._make_stats(p95=1000.0, mean_tokens=1000.0)
        current = self._make_stats(p95=1500.0, mean_tokens=1500.0)  # +50%
        alerts = detector.check(baseline, current)
        assert len(alerts) == 2

    def test_alerts_sorted_critical_first(self) -> None:
        """Critical alerts must appear before warn alerts in the output."""
        rules = [
            AlertRule("p95_latency_ms", 0.10, 0.30, min_n=1),
            AlertRule("mean_tokens", 0.10, 0.30, min_n=1),
        ]
        detector = DriftDetector(rules=rules)
        # p95: +40% (exceeds critical=30%), tokens: +20% (exceeds warn=10%)
        baseline = self._make_stats(p95=1000.0, mean_tokens=1000.0)
        current = self._make_stats(p95=1400.0, mean_tokens=1200.0)
        alerts = detector.check(baseline, current)
        assert len(alerts) == 2
        assert alerts[0].severity == AlertSeverity.CRITICAL, (
            "Critical alerts must appear first. "
            "On-call engineers scan the first alert — it must be the most urgent one."
        )
        assert alerts[1].severity == AlertSeverity.WARN

    def test_unknown_metric_is_skipped(self) -> None:
        """A rule referencing a non-existent metric must not raise."""
        rules = [
            AlertRule("nonexistent_metric", 0.10, 0.30, min_n=1),
        ]
        detector = DriftDetector(rules=rules)
        baseline = self._make_stats()
        current = self._make_stats()
        alerts = detector.check(baseline, current)
        assert len(alerts) == 0


# ══════════════════════════════════════════════════════════════════════════════
# SpanAggregator
# ══════════════════════════════════════════════════════════════════════════════


class TestSpanAggregator:
    """Tests for the SpanAggregator lifecycle."""

    def _ingest(self, aggregator: SpanAggregator, **kwargs) -> None:
        """Convenience: ingest one run's spans into the aggregator."""
        aggregator.ingest(_make_run_spans(**kwargs))

    def test_before_freeze_spans_go_to_baseline(self) -> None:
        agg = SpanAggregator()
        for _ in range(5):
            self._ingest(agg)
        assert agg.baseline_size == 5
        assert agg.current_size == 0

    def test_after_freeze_spans_go_to_current(self) -> None:
        agg = SpanAggregator()
        self._ingest(agg)  # baseline
        agg.freeze_baseline()
        for _ in range(3):
            self._ingest(agg)  # current
        assert agg.baseline_size == 1
        assert agg.current_size == 3

    def test_drift_alerts_empty_before_freeze(self) -> None:
        """drift_alerts() must return empty list before baseline is frozen."""
        agg = SpanAggregator()
        for _ in range(50):
            self._ingest(agg, total_ms=1000.0)
        alerts = agg.drift_alerts()
        assert alerts == [], (
            "drift_alerts() must return empty list before baseline is frozen. "
            "Without a frozen baseline, there is nothing to compare against."
        )

    def test_no_alerts_when_current_matches_baseline(self) -> None:
        rules = [
            AlertRule("p95_latency_ms", 0.15, 0.50,
                      direction="increase", relative=True, contract="OP-2", min_n=1),
        ]
        agg = SpanAggregator(rules=rules)
        for _ in range(50):
            self._ingest(agg, total_ms=1000.0)
        agg.freeze_baseline()
        for _ in range(50):
            self._ingest(agg, total_ms=1000.0)  # same latency
        alerts = agg.drift_alerts()
        assert len(alerts) == 0

    def test_alerts_fire_when_current_drifts_from_baseline(self) -> None:
        rules = [
            AlertRule("p95_latency_ms", 0.10, 0.30,
                      direction="increase", relative=True, contract="OP-2", min_n=1),
        ]
        agg = SpanAggregator(rules=rules)
        for _ in range(50):
            self._ingest(agg, total_ms=1000.0)
        agg.freeze_baseline()
        for _ in range(50):
            self._ingest(agg, total_ms=2000.0)  # 100% increase
        alerts = agg.drift_alerts()
        assert len(alerts) > 0
        assert any(a.contract == "OP-2" for a in alerts)

    def test_freeze_is_idempotent(self) -> None:
        """Calling freeze_baseline() twice must not raise."""
        agg = SpanAggregator()
        self._ingest(agg)
        agg.freeze_baseline()
        agg.freeze_baseline()  # should not raise
        assert agg.baseline_frozen is True

    def test_baseline_frozen_property(self) -> None:
        agg = SpanAggregator()
        assert agg.baseline_frozen is False
        agg.freeze_baseline()
        assert agg.baseline_frozen is True


# ══════════════════════════════════════════════════════════════════════════════
# OTelSpanExporter
# ══════════════════════════════════════════════════════════════════════════════


class TestOTelSpanExporter:
    """Tests for the OTEL span conversion and export."""

    def test_span_to_otel_dict_has_required_fields(self) -> None:
        span = StubSpan(
            name="llm.generate",
            span_id="abc-123",
            start_time_ms=1000.0,
            end_time_ms=1500.0,
            status="ok",
            attributes={"token_count": 250},
        )
        d = span_to_otel_dict(span)
        assert d["name"] == "llm.generate"
        assert d["spanId"] == "abc-123"
        assert d["durationMs"] == 500.0
        assert d["status"] == "ok"
        assert d["attributes"]["token_count"] == 250

    def test_otel_dict_start_and_end_times_are_iso(self) -> None:
        span = StubSpan(name="test", start_time_ms=1000.0, end_time_ms=2000.0)
        d = span_to_otel_dict(span)
        # Both must be ISO 8601 strings ending in Z
        assert d["startTime"].endswith("Z")
        assert d["endTime"].endswith("Z")

    def test_exporter_calls_sink_once_per_span(self) -> None:
        calls = []
        exporter = OTelSpanExporter(sink=calls.append)
        spans = [StubSpan(name=f"span-{i}") for i in range(3)]
        exporter.export(spans)
        assert len(calls) == 3

    def test_resource_attributes_added_to_every_span(self) -> None:
        calls = []
        exporter = OTelSpanExporter(
            sink=calls.append,
            resource_attributes={"service.name": "rag-agent", "env": "prod"},
        )
        exporter.export([StubSpan(name="test")])
        assert calls[0]["resource"]["service.name"] == "rag-agent"
        assert calls[0]["resource"]["env"] == "prod"

    def test_jsonl_exporter_writes_valid_json_lines(self) -> None:
        import io
        output = io.StringIO()
        exporter = JsonlSpanExporter(output=output)
        exporter.export([
            StubSpan(name="skill.select"),
            StubSpan(name="llm.generate", attributes={"token_count": 100}),
        ])
        lines = output.getvalue().strip().split("\n")
        assert len(lines) == 2
        for line in lines:
            data = json.loads(line)  # must not raise
            assert "name" in data

    def test_jsonl_exporter_each_line_is_complete_span(self) -> None:
        import io
        output = io.StringIO()
        exporter = JsonlSpanExporter(output=output)
        exporter.export([StubSpan(name="llm.generate", attributes={"token_count": 777})])
        data = json.loads(output.getvalue().strip())
        assert data["name"] == "llm.generate"
        assert data["attributes"]["token_count"] == 777


# ══════════════════════════════════════════════════════════════════════════════
# Integration: SpanAggregator with real-shaped spans
# ══════════════════════════════════════════════════════════════════════════════


class TestSpanAggregatorIntegration:
    """
    End-to-end tests verifying the full pipeline:
    raw spans → extract_span_metrics → MetricWindow → DriftDetector → DriftAlert.
    """

    def test_refusal_rate_drift_detected_end_to_end(self) -> None:
        """
        Simulates a model update that increases refusal rate.
        Before: 5% refusals. After: 25% refusals.
        The OP-5 alert must fire.
        """
        rules = [
            AlertRule("refusal_rate", warn_threshold=0.05, critical_threshold=0.15,
                      direction="increase", relative=False, contract="OP-5", min_n=1),
        ]
        agg = SpanAggregator(rules=rules)

        # Baseline traffic: 5% refusals
        for i in range(100):
            action = "refuse" if i < 5 else "answer"
            agg.ingest(_make_run_spans(action=action))

        agg.freeze_baseline()

        # Post-update traffic: 25% refusals
        for i in range(100):
            action = "refuse" if i < 25 else "answer"
            agg.ingest(_make_run_spans(action=action))

        alerts = agg.drift_alerts()
        op5_alerts = [a for a in alerts if a.contract == "OP-5"]
        assert len(op5_alerts) > 0, (
            "OP-5 alert must fire when refusal rate increases from 5% to 25%. "
            "This is the model drift detection scenario."
        )

    def test_latency_spike_detected_end_to_end(self) -> None:
        """
        Simulates a model update that degrades P95 latency.
        Before: 1000ms P95. After: 2000ms P95.
        The OP-2 alert must fire.
        """
        rules = [
            AlertRule("p95_latency_ms", warn_threshold=0.15, critical_threshold=0.50,
                      direction="increase", relative=True, contract="OP-2", min_n=1),
        ]
        agg = SpanAggregator(rules=rules)

        for _ in range(100):
            agg.ingest(_make_run_spans(total_ms=1000.0))

        agg.freeze_baseline()

        for _ in range(100):
            agg.ingest(_make_run_spans(total_ms=2000.0))

        alerts = agg.drift_alerts()
        op2_alerts = [a for a in alerts if a.contract == "OP-2"]
        assert len(op2_alerts) > 0
        assert op2_alerts[0].severity == AlertSeverity.CRITICAL

    def test_stable_system_produces_no_alerts(self) -> None:
        """A system with unchanged metrics must produce no drift alerts."""
        agg = SpanAggregator(rules=default_alert_rules())

        for _ in range(100):
            agg.ingest(_make_run_spans(total_ms=1000.0, token_count=1000, action="answer"))

        agg.freeze_baseline()

        for _ in range(100):
            agg.ingest(_make_run_spans(total_ms=1000.0, token_count=1000, action="answer"))

        alerts = agg.drift_alerts()
        assert len(alerts) == 0, (
            f"Stable system produced unexpected alerts: {[a.message for a in alerts]}"
        )
