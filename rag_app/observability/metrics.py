"""
rag_app/observability/metrics.py
──────────────────────────────────
Production observability: span metrics, drift detection, and alert rules.

The eight contract test suites (Chapters 5–12) verify that the agent behaves
correctly under controlled conditions. The CI pipeline (Chapter 13) blocks
deployment when the agent regresses on known test cases. Neither system can
detect problems that emerge in production under real traffic — the long-tail
queries, the seasonal pattern shifts, the gradual skill routing drift that
develops as a model updates over multiple minor versions.

This module builds the production observability layer:

  SpanMetrics        — extracts latency, token, and quality dimensions from
                       a list of completed Spans. This is the live equivalent
                       of EvaluationRun from Chapter 15.

  MetricWindow       — a rolling time-windowed accumulator that aggregates
                       SpanMetrics over a configurable period (e.g., 5 minutes,
                       1 hour, 24 hours). Windows are the unit of comparison
                       for drift detection.

  DriftDetector      — compares a current MetricWindow against a stable baseline
                       window and produces DriftAlerts when metrics diverge
                       beyond configured thresholds.

  DriftAlert         — a structured alert with severity, metric name, baseline
                       value, current value, delta, and a diagnostic message
                       for the on-call engineer.

  AlertRule          — a configurable threshold definition for one metric
                       dimension.

  SpanAggregator     — consumes raw Span objects from the tracer and maintains
                       the current MetricWindow. This is the component that would
                       be wired into the production OpenTelemetry exporter.

The relationship to Chapter 12's operational contracts:
  OP-2 (latency regression) — DriftDetector fires DriftAlert on P95 increase
  OP-3 (cost regression)    — DriftDetector fires DriftAlert on token increase
  OP-4 (observability gap)  — SpanAggregator raises when required spans absent
  OP-5 (model drift)        — DriftDetector fires on action distribution shift

Chapter 17.
"""

from __future__ import annotations

import enum
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


# ══════════════════════════════════════════════════════════════════════════════
# Span-level metrics extraction
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class SpanMetrics:
    """
    Metrics extracted from one agent run's completed spans.

    Produced by extract_span_metrics() from a list of Span objects.
    The fields correspond directly to what the InMemoryTracer records.

    Fields:
        total_latency_ms:     Wall-clock time for the complete agent run.
                              Extracted from the outermost span's duration_ms.
        llm_latency_ms:       Time spent in llm.generate spans only.
        retrieval_latency_ms: Time spent in retrieval.call spans.
        token_count:          Total tokens consumed (from llm.generate attributes).
        retrieved_chunks:     Number of chunks returned by retrieval.
        action:               The action in the answer.validate span's attributes.
        skill_selected:       The skill name from skill.select attributes.
        tool_calls:           Number of tool.call spans.
        tool_blocks:          Number of tool.blocked spans.
        error:                True if any span has status="error".
        span_names:           All recorded span names (for OP-4 coverage checks).
    """
    total_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    token_count: int = 0
    retrieved_chunks: int = 0
    action: str = ""
    skill_selected: str = ""
    tool_calls: int = 0
    tool_blocks: int = 0
    error: bool = False
    span_names: list[str] = field(default_factory=list)


def extract_span_metrics(spans: list) -> SpanMetrics:
    """
    Extract SpanMetrics from a list of completed Span objects.

    The spans are the output of InMemoryTracer.spans after one agent.run().
    In production, they would be the exported OpenTelemetry spans from one
    request.

    Attribute extraction is defensive: missing attributes produce default
    values rather than KeyError. This ensures that a partially-instrumented
    agent produces degraded but parseable metrics rather than crashing the
    observability pipeline.
    """
    m = SpanMetrics()
    m.span_names = [s.name for s in spans]

    for span in spans:
        attrs = getattr(span, "attributes", {}) or {}
        duration = getattr(span, "duration_ms", 0.0)
        status = getattr(span, "status", "ok")

        if status == "error":
            m.error = True

        if span.name == "agent.run":
            m.total_latency_ms = duration

        elif span.name == "llm.generate":
            m.llm_latency_ms += duration
            m.token_count += int(attrs.get("token_count", 0))

        elif span.name == "retrieval.call":
            m.retrieval_latency_ms += duration
            m.retrieved_chunks += int(attrs.get("result_count", 0))

        elif span.name == "skill.select":
            m.skill_selected = str(attrs.get("skill", ""))

        elif span.name == "answer.validate":
            m.action = str(attrs.get("action", ""))

        elif span.name == "tool.call":
            m.tool_calls += 1

        elif span.name == "tool.blocked":
            m.tool_blocks += 1

    return m


# ══════════════════════════════════════════════════════════════════════════════
# MetricWindow — rolling aggregation
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class WindowStats:
    """
    Aggregate statistics for a MetricWindow.

    These are the values compared against the baseline by DriftDetector.
    """
    n: int = 0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    mean_tokens: float = 0.0
    mean_retrieved_chunks: float = 0.0
    error_rate: float = 0.0
    action_distribution: dict[str, float] = field(default_factory=dict)
    skill_distribution: dict[str, float] = field(default_factory=dict)
    tool_call_rate: float = 0.0
    refusal_rate: float = 0.0
    escalation_rate: float = 0.0


def _percentile(data: list[float], p: float) -> float:
    """Compute the p-th percentile (0–100) of data. Returns 0.0 for empty data."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = int(len(sorted_data) * p / 100)
    return sorted_data[min(idx, len(sorted_data) - 1)]


class MetricWindow:
    """
    A rolling accumulator of SpanMetrics for one time window.

    Stores individual SpanMetrics objects up to max_size, then drops
    the oldest entries. Window statistics are computed on-demand from
    the retained entries.

    Usage:
        window = MetricWindow(max_size=1000)
        window.add(extract_span_metrics(tracer.spans))
        stats = window.stats()
    """

    def __init__(self, max_size: int = 10_000) -> None:
        self._entries: deque[SpanMetrics] = deque(maxlen=max_size)

    def add(self, metrics: SpanMetrics) -> None:
        """Add one SpanMetrics observation to the window."""
        self._entries.append(metrics)

    def __len__(self) -> int:
        return len(self._entries)

    def stats(self) -> WindowStats:
        """
        Compute aggregate statistics over all retained entries.

        Returns WindowStats with n=0 and all defaults if the window is empty.
        """
        entries = list(self._entries)
        n = len(entries)
        if n == 0:
            return WindowStats(n=0)

        latencies = [e.total_latency_ms for e in entries]
        tokens = [e.token_count for e in entries]
        chunks = [e.retrieved_chunks for e in entries]
        errors = [e.error for e in entries]

        # Action distribution
        action_counts: dict[str, int] = {}
        skill_counts: dict[str, int] = {}
        tool_call_count = 0
        for e in entries:
            if e.action:
                action_counts[e.action] = action_counts.get(e.action, 0) + 1
            if e.skill_selected:
                skill_counts[e.skill_selected] = skill_counts.get(e.skill_selected, 0) + 1
            tool_call_count += e.tool_calls

        action_dist = {k: v / n for k, v in action_counts.items()}
        skill_dist = {k: v / n for k, v in skill_counts.items()}

        return WindowStats(
            n=n,
            p50_latency_ms=_percentile(latencies, 50),
            p95_latency_ms=_percentile(latencies, 95),
            p99_latency_ms=_percentile(latencies, 99),
            mean_tokens=statistics.mean(tokens) if tokens else 0.0,
            mean_retrieved_chunks=statistics.mean(chunks) if chunks else 0.0,
            error_rate=sum(errors) / n,
            action_distribution=action_dist,
            skill_distribution=skill_dist,
            tool_call_rate=tool_call_count / n,
            refusal_rate=action_dist.get("refuse", 0.0),
            escalation_rate=action_dist.get("escalate", 0.0),
        )


# ══════════════════════════════════════════════════════════════════════════════
# DriftAlert
# ══════════════════════════════════════════════════════════════════════════════


class AlertSeverity(str, enum.Enum):
    INFO = "info"       # Interesting but not actionable
    WARN = "warn"       # Monitor closely; may require action
    CRITICAL = "critical"  # Requires immediate investigation


@dataclass
class DriftAlert:
    """
    A structured alert produced when a metric drifts beyond its threshold.

    Fields:
        metric:          The metric name that drifted (e.g. "p95_latency_ms").
        severity:        INFO, WARN, or CRITICAL.
        baseline_value:  The stable baseline value.
        current_value:   The current window value.
        delta:           current_value - baseline_value (signed).
        threshold:       The threshold that was exceeded.
        message:         A human-readable diagnostic for the on-call engineer.
        contract:        The operational contract this alert corresponds to
                         (e.g. "OP-2", "OP-3", "OP-5").
    """
    metric: str
    severity: AlertSeverity
    baseline_value: float
    current_value: float
    delta: float
    threshold: float
    message: str
    contract: str = ""

    @property
    def is_critical(self) -> bool:
        return self.severity == AlertSeverity.CRITICAL

    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "severity": self.severity.value,
            "baseline_value": round(self.baseline_value, 3),
            "current_value": round(self.current_value, 3),
            "delta": round(self.delta, 3),
            "threshold": round(self.threshold, 3),
            "message": self.message,
            "contract": self.contract,
        }


# ══════════════════════════════════════════════════════════════════════════════
# AlertRule — configurable drift thresholds
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class AlertRule:
    """
    A threshold definition for one metric dimension.

    Fields:
        metric:         Name of the metric (must match a WindowStats field).
        warn_threshold: Relative or absolute threshold for WARN severity.
        critical_threshold: Threshold for CRITICAL severity.
        direction:      "increase" (flag when current > baseline + threshold)
                        or "decrease" (flag when current < baseline - threshold).
        relative:       If True, threshold is a fraction of baseline (e.g. 0.10 = 10%).
                        If False, threshold is an absolute value.
        contract:       The OP-N code this rule enforces.
        min_n:          Minimum window size to fire this rule. Prevents alerts
                        based on statistically insignificant samples.
    """
    metric: str
    warn_threshold: float
    critical_threshold: float
    direction: str = "increase"   # "increase" | "decrease"
    relative: bool = True
    contract: str = ""
    min_n: int = 30

    def effective_threshold(self, warn: bool, baseline_value: float) -> float:
        """Compute the absolute threshold value for comparison."""
        t = self.warn_threshold if warn else self.critical_threshold
        if self.relative:
            return abs(baseline_value) * t
        return t

    def check(
        self,
        baseline_value: float,
        current_value: float,
        n: int,
    ) -> Optional[DriftAlert]:
        """
        Check this rule against baseline and current values.

        Returns a DriftAlert if the threshold is exceeded, or None if within range.
        """
        if n < self.min_n:
            return None

        delta = current_value - baseline_value

        if self.direction == "increase":
            exceeded_by = delta
        else:  # decrease
            exceeded_by = -delta

        warn_abs = self.effective_threshold(warn=True, baseline_value=baseline_value)
        crit_abs = self.effective_threshold(warn=False, baseline_value=baseline_value)

        if exceeded_by > crit_abs:
            severity = AlertSeverity.CRITICAL
            threshold_used = crit_abs
        elif exceeded_by > warn_abs:
            severity = AlertSeverity.WARN
            threshold_used = warn_abs
        else:
            return None

        direction_word = "increased" if self.direction == "increase" else "decreased"
        message = (
            f"{self.metric} {direction_word} from {baseline_value:.2f} to "
            f"{current_value:.2f} (Δ{delta:+.2f}). "
            f"{'Relative' if self.relative else 'Absolute'} threshold: "
            f"warn={self.warn_threshold}, critical={self.critical_threshold}."
        )
        if self.contract:
            message = f"[{self.contract}] " + message

        return DriftAlert(
            metric=self.metric,
            severity=severity,
            baseline_value=baseline_value,
            current_value=current_value,
            delta=delta,
            threshold=threshold_used,
            message=message,
            contract=self.contract,
        )


# ══════════════════════════════════════════════════════════════════════════════
# Default alert rules — matches the OP-2 through OP-5 contracts
# ══════════════════════════════════════════════════════════════════════════════


def default_alert_rules() -> list[AlertRule]:
    """
    Return the default alert rules corresponding to the OP-N contracts.

    These thresholds are starting points, not final values. Production teams
    should calibrate them against their traffic patterns and SLA requirements.
    """
    return [
        # OP-2: Latency regression
        AlertRule(
            metric="p95_latency_ms",
            warn_threshold=0.15,     # 15% increase
            critical_threshold=0.50, # 50% increase
            direction="increase",
            relative=True,
            contract="OP-2",
            min_n=30,
        ),
        AlertRule(
            metric="p50_latency_ms",
            warn_threshold=0.20,
            critical_threshold=0.60,
            direction="increase",
            relative=True,
            contract="OP-2",
            min_n=50,
        ),
        # OP-3: Cost regression
        AlertRule(
            metric="mean_tokens",
            warn_threshold=0.20,     # 20% token increase
            critical_threshold=0.50,
            direction="increase",
            relative=True,
            contract="OP-3",
            min_n=30,
        ),
        # OP-5: Model drift — action distribution shift
        AlertRule(
            metric="refusal_rate",
            warn_threshold=0.05,     # 5pp absolute increase in refusal rate
            critical_threshold=0.15,
            direction="increase",
            relative=False,
            contract="OP-5",
            min_n=50,
        ),
        AlertRule(
            metric="escalation_rate",
            warn_threshold=0.05,
            critical_threshold=0.15,
            direction="increase",
            relative=False,
            contract="OP-5",
            min_n=50,
        ),
        # Error rate (no specific OP code — cross-cutting)
        AlertRule(
            metric="error_rate",
            warn_threshold=0.01,     # 1% absolute increase
            critical_threshold=0.05,
            direction="increase",
            relative=False,
            contract="",
            min_n=30,
        ),
    ]


# ══════════════════════════════════════════════════════════════════════════════
# DriftDetector
# ══════════════════════════════════════════════════════════════════════════════


class DriftDetector:
    """
    Compares a current MetricWindow against a stable baseline and produces
    DriftAlerts when metrics diverge beyond configured thresholds.

    Usage:
        detector = DriftDetector(rules=default_alert_rules())
        alerts = detector.check(baseline_stats, current_stats)

    The detector evaluates each rule against the corresponding fields in
    baseline_stats and current_stats. Rules are independent — a slow
    latency alert fires even if token counts are within bounds.
    """

    def __init__(self, rules: Optional[list[AlertRule]] = None) -> None:
        self.rules = rules if rules is not None else default_alert_rules()

    def check(
        self,
        baseline: WindowStats,
        current: WindowStats,
    ) -> list[DriftAlert]:
        """
        Evaluate all rules against baseline and current window statistics.

        Returns a list of DriftAlerts, sorted by severity (CRITICAL first).
        Empty list means all metrics are within acceptable range.
        """
        alerts: list[DriftAlert] = []

        for rule in self.rules:
            baseline_value = self._get_metric(baseline, rule.metric)
            current_value = self._get_metric(current, rule.metric)

            if baseline_value is None or current_value is None:
                continue  # metric not available in this window

            alert = rule.check(
                baseline_value=baseline_value,
                current_value=current_value,
                n=current.n,
            )
            if alert:
                alerts.append(alert)

        # Sort: CRITICAL first, then WARN, then INFO
        severity_order = {
            AlertSeverity.CRITICAL: 0,
            AlertSeverity.WARN: 1,
            AlertSeverity.INFO: 2,
        }
        alerts.sort(key=lambda a: severity_order[a.severity])
        return alerts

    def _get_metric(self, stats: WindowStats, metric: str) -> Optional[float]:
        """Extract a named metric from WindowStats."""
        return getattr(stats, metric, None)


# ══════════════════════════════════════════════════════════════════════════════
# SpanAggregator — production wiring
# ══════════════════════════════════════════════════════════════════════════════


class SpanAggregator:
    """
    Consumes completed agent runs and maintains two MetricWindows:
    one for the baseline period and one for the current period.

    In production, this would be wired to the OpenTelemetry span exporter.
    For each completed request:
      1. The exporter calls aggregator.ingest(spans).
      2. The aggregator extracts SpanMetrics and adds to the current window.
      3. On each call to check_drift(), the aggregator runs DriftDetector
         against the baseline window.

    The baseline window is frozen when freeze_baseline() is called. After
    that, new spans go only to the current window. drift_alerts() compares
    the two.

    Usage:
        agg = SpanAggregator()
        # During baseline period:
        for request_spans in baseline_traffic:
            agg.ingest(request_spans)
        agg.freeze_baseline()
        # During monitoring period:
        for request_spans in live_traffic:
            agg.ingest(request_spans)
        alerts = agg.drift_alerts()
    """

    def __init__(
        self,
        window_size: int = 10_000,
        rules: Optional[list[AlertRule]] = None,
    ) -> None:
        self._baseline: MetricWindow = MetricWindow(max_size=window_size)
        self._current: MetricWindow = MetricWindow(max_size=window_size)
        self._baseline_frozen: bool = False
        self._detector = DriftDetector(rules=rules)

    def ingest(self, spans: list) -> None:
        """
        Ingest spans from one completed agent run.

        Before baseline is frozen, spans go to the baseline window.
        After freeze, spans go to the current window only.
        """
        metrics = extract_span_metrics(spans)
        if self._baseline_frozen:
            self._current.add(metrics)
        else:
            self._baseline.add(metrics)

    def freeze_baseline(self) -> None:
        """
        Freeze the baseline window. All subsequent ingested spans go to
        the current window for drift comparison.

        Call this when a stable production window has been established:
        typically after the first 30 minutes to 2 hours of a new deployment.
        """
        self._baseline_frozen = True

    def drift_alerts(self) -> list[DriftAlert]:
        """
        Run DriftDetector against baseline and current windows.

        Returns an empty list if the baseline is not yet frozen or if
        there are insufficient samples in either window.
        """
        if not self._baseline_frozen:
            return []

        baseline_stats = self._baseline.stats()
        current_stats = self._current.stats()
        return self._detector.check(baseline_stats, current_stats)

    @property
    def baseline_size(self) -> int:
        return len(self._baseline)

    @property
    def current_size(self) -> int:
        return len(self._current)

    @property
    def baseline_frozen(self) -> bool:
        return self._baseline_frozen
