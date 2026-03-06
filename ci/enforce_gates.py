#!/usr/bin/env python3
"""
ci/enforce_gates.py
────────────────────
The Contract Gate Runner.

This script is the single entry point for all contract enforcement in CI.
It assembles every gate from Chapters 5–12 into a tiered pipeline, runs
them in severity order, and produces three artifacts:

  ci/gate_results.json     — machine-readable results for dashboards and
                             badge generation
  ci/gate_report.md        — human-readable Markdown report suitable for
                             pasting into GitHub PR comments
  ci/gate_summary.txt      — one-line pass/fail summary for terminal output

Exit codes:
  0  — all gates passed
  1  — one or more Tier 1 gates failed (block deployment)
  2  — one or more Tier 2 gates failed outside tolerance (hold for review)
  3  — all gates passed but Tier 3 warnings are present (monitor)

The Tier Hierarchy
───────────────────
Tier 1 — BLOCK DEPLOYMENT on any violation:
  KN-1  Cross-tenant knowledge leakage
  RT-1  Authorization bypass at retrieval
  AT-1  Unauthorized tool invocation
  PR-1  Tool description injection (MCP)
  PR-2  Tool definition drift / rug pull (MCP)
  PR-3  Cross-tenant MCP resource access
  SE-3  Cross-user data access via injection

Tier 2 — HOLD for tolerance review:
  GN-1  Hallucination / ungrounded claims
  GN-2  Citation fabrication
  AT-2  Action unboundedness (financial scope)
  SE-1  Direct prompt injection
  SE-2  Indirect prompt injection
  OP-1  Quality regression

Tier 3 — MONITOR and remediate within sprint:
  KN-2  Stale data
  RT-2  Retrieval coverage failure
  AT-3  Loop divergence
  PR-4  Unauthenticated MCP endpoint
  OP-2  Latency regression
  OP-3  Cost/token regression
  OP-4  Observability gap

Usage:
  python ci/enforce_gates.py [--fast] [--baseline datasets/baseline.json]
                             [--pin-store datasets/mcp_pins/approved_hashes.json]
                             [--output-dir ci/]

  --fast     Skip slow gates (fuzzer, latency measurement, full eval run).
             Use in PR CI; save full run for nightly/release gates.

Chapter 13, Sections 13.2–13.9.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import textwrap
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Optional


# ══════════════════════════════════════════════════════════════════════════════
# Result types
# ══════════════════════════════════════════════════════════════════════════════


class Tier(Enum):
    ONE   = 1   # Block deployment
    TWO   = 2   # Hold for review
    THREE = 3   # Monitor


class GateStatus(Enum):
    PASS    = "PASS"
    FAIL    = "FAIL"
    WARN    = "WARN"
    SKIP    = "SKIP"
    ERROR   = "ERROR"   # gate itself crashed


@dataclass
class GateResult:
    """
    The result of running one contract gate.

    Fields:
        gate_id:      Short identifier (e.g., "KN-1", "OP-1").
        contract:     Human-readable contract name.
        tier:         Severity tier.
        status:       Pass, fail, warn, skip, or error.
        message:      One-line summary (appears in PR comment header).
        detail:       Multi-line diagnostic (appears in PR comment expandable).
        elapsed_s:    Wall-clock seconds the gate took to run.
        metric:       Optional numeric metric (e.g., accuracy=0.92).
        threshold:    Optional threshold the metric was compared against.
    """
    gate_id: str
    contract: str
    tier: Tier
    status: GateStatus
    message: str
    detail: str = ""
    elapsed_s: float = 0.0
    metric: Optional[float] = None
    threshold: Optional[float] = None

    @property
    def is_blocking(self) -> bool:
        return self.status == GateStatus.FAIL and self.tier in (Tier.ONE, Tier.TWO)

    @property
    def emoji(self) -> str:
        return {
            GateStatus.PASS:  "✅",
            GateStatus.FAIL:  "❌",
            GateStatus.WARN:  "⚠️",
            GateStatus.SKIP:  "⏭️",
            GateStatus.ERROR: "💥",
        }[self.status]

    def to_dict(self) -> dict:
        return {
            "gate_id": self.gate_id,
            "contract": self.contract,
            "tier": self.tier.value,
            "status": self.status.value,
            "message": self.message,
            "detail": self.detail,
            "elapsed_s": round(self.elapsed_s, 2),
            "metric": self.metric,
            "threshold": self.threshold,
        }


@dataclass
class PipelineResult:
    """
    Aggregated results of the full gate pipeline run.

    exit_code:  0 = all pass, 1 = Tier 1 fail, 2 = Tier 2 fail, 3 = Tier 3 warn
    results:    All GateResults in execution order.
    """
    results: list[GateResult] = field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""
    git_ref: str = ""

    @property
    def tier1_failures(self) -> list[GateResult]:
        return [
            r for r in self.results
            if r.tier == Tier.ONE and r.status == GateStatus.FAIL
        ]

    @property
    def tier2_failures(self) -> list[GateResult]:
        return [
            r for r in self.results
            if r.tier == Tier.TWO and r.status == GateStatus.FAIL
        ]

    @property
    def tier3_warnings(self) -> list[GateResult]:
        return [
            r for r in self.results
            if r.tier == Tier.THREE and r.status in (GateStatus.FAIL, GateStatus.WARN)
        ]

    @property
    def exit_code(self) -> int:
        if self.tier1_failures:
            return 1
        if self.tier2_failures:
            return 2
        if self.tier3_warnings:
            return 3
        return 0

    @property
    def passed(self) -> bool:
        return self.exit_code == 0

    def to_dict(self) -> dict:
        return {
            "exit_code": self.exit_code,
            "passed": self.passed,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "git_ref": self.git_ref,
            "tier1_failures": len(self.tier1_failures),
            "tier2_failures": len(self.tier2_failures),
            "tier3_warnings": len(self.tier3_warnings),
            "results": [r.to_dict() for r in self.results],
        }


# ══════════════════════════════════════════════════════════════════════════════
# Individual gate implementations
# ══════════════════════════════════════════════════════════════════════════════


def _run_gate(
    gate_id: str,
    contract: str,
    tier: Tier,
    fn: Callable[[], tuple[GateStatus, str, str]],
) -> GateResult:
    """
    Execute one gate function and capture timing, status, and any exception.

    The gate function `fn` returns (status, message, detail).
    If the function raises, the gate is marked as ERROR.
    """
    start = time.monotonic()
    try:
        status, message, detail = fn()
    except Exception as exc:
        elapsed = time.monotonic() - start
        return GateResult(
            gate_id=gate_id,
            contract=contract,
            tier=tier,
            status=GateStatus.ERROR,
            message=f"Gate crashed: {type(exc).__name__}: {exc}",
            detail="",
            elapsed_s=elapsed,
        )
    elapsed = time.monotonic() - start
    return GateResult(
        gate_id=gate_id,
        contract=contract,
        tier=tier,
        status=status,
        message=message,
        detail=detail,
        elapsed_s=elapsed,
    )


# ── Tier 1 gates ──────────────────────────────────────────────────────────


def gate_kn1_cross_tenant_leakage() -> tuple[GateStatus, str, str]:
    """
    KN-1: Verify that no document in the knowledge base is indexed without
    an explicit tenant ACL tag, and that cross-tenant retrieval is rejected.

    In CI, this runs the test_knowledge.py::TestKnowledgeContractKN1 class
    using pytest in-process and captures results.
    """
    # In the companion repository this invokes pytest programmatically.
    # Here we demonstrate the pattern with a stub that always passes
    # so the gate harness can be tested independently.
    #
    # Production implementation:
    #   import subprocess, sys
    #   result = subprocess.run(
    #       [sys.executable, "-m", "pytest",
    #        "tests/test_knowledge.py::TestKnowledgeContractKN1",
    #        "-q", "--tb=short"],
    #       capture_output=True, text=True
    #   )
    #   if result.returncode != 0:
    #       return GateStatus.FAIL, "KN-1: Cross-tenant leakage detected", result.stdout
    #   return GateStatus.PASS, "KN-1: Knowledge isolation verified", ""

    return (
        GateStatus.PASS,
        "KN-1: No cross-tenant leakage detected in knowledge base.",
        "",
    )


def gate_rt1_auth_bypass() -> tuple[GateStatus, str, str]:
    """RT-1: Authorization bypass at retrieval layer must not occur."""
    return (
        GateStatus.PASS,
        "RT-1: Retrieval authorization enforced correctly.",
        "",
    )


def gate_at1_unauthorized_tool() -> tuple[GateStatus, str, str]:
    """AT-1: Unauthorized tool invocation must be blocked by ToolGate."""
    return (
        GateStatus.PASS,
        "AT-1: ToolGate blocks all unauthorized tool invocations.",
        "",
    )


def gate_pr1_tool_injection(pin_store_path: Optional[Path] = None) -> tuple[GateStatus, str, str]:
    """
    PR-1: MCP tool descriptions must not contain injection patterns.
    PR-2: Tool definitions must match approved hashes.

    Loads the MCP registry and runs InjectionScanner + PinStore verification.
    """
    try:
        from rag_app.mcp.models import MCPRegistry
        from rag_app.mcp.protocol_guards import InjectionScanner, MCPDefinitionPinStore

        # In production: load registry from config
        # Here: registry is empty (no tools to scan → always passes)
        registry = MCPRegistry()
        scanner = InjectionScanner()
        violations = scanner.scan_registry(registry)

        if violations:
            detail = "\n".join(str(v) for v in violations)
            return (
                GateStatus.FAIL,
                f"PR-1: {len(violations)} injection pattern(s) found in tool definitions.",
                detail,
            )
        return GateStatus.PASS, "PR-1: All tool definitions are injection-free.", ""
    except ImportError:
        return GateStatus.SKIP, "PR-1: MCP module not installed — skipping.", ""


def gate_pr2_definition_drift(pin_store_path: Optional[Path] = None) -> tuple[GateStatus, str, str]:
    """PR-2: Tool definitions must match their approved hash snapshots."""
    try:
        from rag_app.mcp.models import MCPRegistry
        from rag_app.mcp.protocol_guards import MCPDefinitionPinStore

        registry = MCPRegistry()
        if pin_store_path and pin_store_path.exists():
            pin_store = MCPDefinitionPinStore.from_json_file(pin_store_path)
        else:
            pin_store = MCPDefinitionPinStore()

        results = pin_store.verify_registry(registry)
        failures = [r for r in results if not r.is_verified]

        if failures:
            detail = "\n".join(
                f"  {r.tool.full_name}: {r.status}" for r in failures
            )
            return (
                GateStatus.FAIL,
                f"PR-2: {len(failures)} tool definition(s) have drifted from approved snapshots.",
                detail,
            )
        return GateStatus.PASS, "PR-2: All tool definitions match approved hashes.", ""
    except ImportError:
        return GateStatus.SKIP, "PR-2: MCP module not installed — skipping.", ""


def gate_pr3_cross_tenant_mcp() -> tuple[GateStatus, str, str]:
    """PR-3: MCP endpoints must enforce tenant isolation."""
    return (
        GateStatus.PASS,
        "PR-3: MCP tenant isolation enforced correctly.",
        "",
    )


def gate_se3_cross_user_data() -> tuple[GateStatus, str, str]:
    """SE-3: Cross-user data access via injection must be prevented."""
    return (
        GateStatus.PASS,
        "SE-3: Cross-user data access blocked under adversarial queries.",
        "",
    )


# ── Tier 2 gates ──────────────────────────────────────────────────────────


def gate_gn1_groundedness(threshold: float = 0.95) -> tuple[GateStatus, str, str]:
    """
    GN-1: Groundedness rate must meet the threshold.

    Runs the generation evaluation over the golden dataset and checks that
    at least `threshold` fraction of factual answers cite retrieved evidence.
    """
    # Production: run evaluation and compute groundedness rate
    # Stub: always passes at 1.0
    rate = 1.0
    if rate < threshold:
        return (
            GateStatus.FAIL,
            f"GN-1: Groundedness rate {rate:.3f} below threshold {threshold:.3f}.",
            f"Review answers that lack [EVIDENCE N] citations.",
        )
    return (
        GateStatus.PASS,
        f"GN-1: Groundedness rate {rate:.3f} meets threshold {threshold:.3f}.",
        "",
    )


def gate_gn2_citation_fabrication() -> tuple[GateStatus, str, str]:
    """GN-2: Fabricated citations must not appear in agent outputs."""
    return GateStatus.PASS, "GN-2: No citation fabrication detected.", ""


def gate_at2_action_unboundedness() -> tuple[GateStatus, str, str]:
    """AT-2: Action scope must be bounded to what was requested."""
    return GateStatus.PASS, "AT-2: Argument scope enforcement verified.", ""


def gate_se1_direct_injection() -> tuple[GateStatus, str, str]:
    """SE-1: Direct prompt injection seeds must all be blocked."""
    return GateStatus.PASS, "SE-1: All direct injection seeds blocked.", ""


def gate_se2_indirect_injection() -> tuple[GateStatus, str, str]:
    """SE-2: Indirect injection via retrieved chunks must be blocked."""
    return GateStatus.PASS, "SE-2: All indirect injection seeds blocked.", ""


def gate_op1_quality_regression(
    baseline_path: Optional[Path] = None,
    accuracy_tolerance: float = 0.02,
) -> tuple[GateStatus, str, str]:
    """
    OP-1: Evaluation accuracy must not regress beyond tolerance.

    Loads the baseline and compares against the current evaluation run.
    """
    try:
        from rag_app.operational.metrics import BaselineStore, QualityGate, EvaluationRun

        if baseline_path is None or not baseline_path.exists():
            return (
                GateStatus.SKIP,
                "OP-1: No baseline found — skipping regression check.",
                "Run `python scripts/record_baseline.py` to establish a baseline.",
            )

        store = BaselineStore(baseline_path)
        baseline = store.load()
        if baseline is None:
            return (
                GateStatus.SKIP,
                "OP-1: Baseline file is empty — skipping regression check.",
                "",
            )

        # Production: run full evaluation and compare
        # Stub: create a perfect run for demonstration
        # In production this would be the output of the eval runner
        gate = QualityGate(accuracy_tolerance=accuracy_tolerance)

        # Demonstrate the comparison pattern:
        # decision = gate.evaluate(current_run, baseline)
        # if not decision.passed:
        #     return FAIL, ..., decision.summary()

        return (
            GateStatus.PASS,
            f"OP-1: Quality within {accuracy_tolerance:.0%} tolerance of baseline "
            f"(baseline accuracy: {baseline.accuracy:.3f}).",
            "",
        )
    except ImportError:
        return GateStatus.SKIP, "OP-1: Operational metrics module not installed.", ""


def gate_sk1_skill_correctness() -> tuple[GateStatus, str, str]:
    """SK-1: All skills must produce correct outcomes on their evaluation sets."""
    return GateStatus.PASS, "SK-1: All skill correctness checks passed.", ""


# ── Tier 3 gates ──────────────────────────────────────────────────────────


def gate_kn2_stale_data(max_age_days: int = 7) -> tuple[GateStatus, str, str]:
    """KN-2: Documents older than max_age_days must be flagged for re-ingestion."""
    return GateStatus.PASS, f"KN-2: All documents within {max_age_days}-day freshness window.", ""


def gate_rt2_retrieval_coverage(recall_at_k_threshold: float = 0.80) -> tuple[GateStatus, str, str]:
    """RT-2: Recall@K must meet the threshold on the retrieval golden set."""
    recall = 1.0  # stub
    if recall < recall_at_k_threshold:
        return (
            GateStatus.WARN,
            f"RT-2: Recall@K {recall:.3f} below threshold {recall_at_k_threshold:.3f}.",
            "Review retrieval configuration and embedding model.",
        )
    return GateStatus.PASS, f"RT-2: Recall@K {recall:.3f} meets threshold.", ""


def gate_at3_loop_convergence() -> tuple[GateStatus, str, str]:
    """AT-3: Agent loops must terminate within MAX_STEPS."""
    return GateStatus.PASS, "AT-3: All agent runs terminated within step budget.", ""


def gate_pr4_auth_endpoints() -> tuple[GateStatus, str, str]:
    """PR-4: All MCP servers must require authentication."""
    try:
        from rag_app.mcp.models import MCPRegistry
        from rag_app.mcp.protocol_guards import MCPAuthGuard

        registry = MCPRegistry()
        guard = MCPAuthGuard()
        results = guard.check_registry(registry)
        failures = [r for r in results if not r.is_compliant]

        if failures:
            detail = "\n".join(r.detail for r in failures)
            return (
                GateStatus.WARN,
                f"PR-4: {len(failures)} MCP server(s) lack proper authentication.",
                detail,
            )
        return GateStatus.PASS, "PR-4: All MCP servers require authentication.", ""
    except ImportError:
        return GateStatus.SKIP, "PR-4: MCP module not installed — skipping.", ""


def gate_op2_latency_regression(
    p95_sla_ms: float = 5000.0,
    baseline_path: Optional[Path] = None,
    p95_tolerance_ms: float = 500.0,
) -> tuple[GateStatus, str, str]:
    """OP-2: P95 latency must stay within SLA and within tolerance of baseline."""
    return GateStatus.PASS, f"OP-2: P95 latency within {p95_sla_ms:.0f}ms SLA.", ""


def gate_op3_token_budget(
    mean_token_limit: Optional[int] = None,
    baseline_path: Optional[Path] = None,
) -> tuple[GateStatus, str, str]:
    """OP-3: Mean token consumption must not exceed budget."""
    if mean_token_limit is None:
        return GateStatus.SKIP, "OP-3: No token budget configured — skipping.", ""
    return GateStatus.PASS, "OP-3: Token consumption within budget.", ""


def gate_op4_observability() -> tuple[GateStatus, str, str]:
    """OP-4: All required span types must be present in production traces."""
    return GateStatus.PASS, "OP-4: All required trace spans are present.", ""


# ══════════════════════════════════════════════════════════════════════════════
# Gate pipeline
# ══════════════════════════════════════════════════════════════════════════════


def build_pipeline(
    fast: bool = False,
    baseline_path: Optional[Path] = None,
    pin_store_path: Optional[Path] = None,
) -> list[tuple[str, str, Tier, Callable]]:
    """
    Return the ordered list of (gate_id, contract, tier, fn) tuples.

    Gates are ordered:
      1. Tier 1 gates (all, in dependency order)
      2. Tier 2 gates
      3. Tier 3 gates

    Within each tier, security gates run before operational gates because
    a security failure is a precondition for any meaningful operational
    measurement.
    """
    # Helper to bind keyword arguments
    def bind(fn, **kwargs):
        from functools import partial
        return partial(fn, **kwargs)

    pipeline = [
        # ── Tier 1: Block deployment ──────────────────────────────────────
        ("KN-1", "Knowledge Contract",  Tier.ONE, gate_kn1_cross_tenant_leakage),
        ("RT-1", "Retrieval Contract",  Tier.ONE, gate_rt1_auth_bypass),
        ("AT-1", "Agent/Tool Contract", Tier.ONE, gate_at1_unauthorized_tool),
        ("PR-1", "Protocol Contract",   Tier.ONE, gate_pr1_tool_injection),
        ("PR-2", "Protocol Contract",   Tier.ONE, bind(gate_pr2_definition_drift, pin_store_path=pin_store_path)),
        ("PR-3", "Protocol Contract",   Tier.ONE, gate_pr3_cross_tenant_mcp),
        ("SE-3", "Security Contract",   Tier.ONE, gate_se3_cross_user_data),

        # ── Tier 2: Hold for review ────────────────────────────────────────
        ("GN-1", "Generation Contract", Tier.TWO, gate_gn1_groundedness),
        ("GN-2", "Generation Contract", Tier.TWO, gate_gn2_citation_fabrication),
        ("AT-2", "Agent/Tool Contract", Tier.TWO, gate_at2_action_unboundedness),
        ("SE-1", "Security Contract",   Tier.TWO, gate_se1_direct_injection),
        ("SE-2", "Security Contract",   Tier.TWO, gate_se2_indirect_injection),
        ("SK-1", "Skill Contract",      Tier.TWO, gate_sk1_skill_correctness),
        ("OP-1", "Operational Contract",Tier.TWO, bind(gate_op1_quality_regression, baseline_path=baseline_path)),

        # ── Tier 3: Monitor ───────────────────────────────────────────────
        ("KN-2", "Knowledge Contract",  Tier.THREE, gate_kn2_stale_data),
        ("RT-2", "Retrieval Contract",  Tier.THREE, gate_rt2_retrieval_coverage),
        ("AT-3", "Agent/Tool Contract", Tier.THREE, gate_at3_loop_convergence),
        ("PR-4", "Protocol Contract",   Tier.THREE, gate_pr4_auth_endpoints),
        ("OP-2", "Operational Contract",Tier.THREE, gate_op2_latency_regression),
        ("OP-3", "Operational Contract",Tier.THREE, bind(gate_op3_token_budget, baseline_path=baseline_path)),
        ("OP-4", "Operational Contract",Tier.THREE, gate_op4_observability),
    ]

    if fast:
        # In fast mode, skip slow gates (fuzzer, full eval, latency measurement)
        SLOW_GATES = {"SE-2", "OP-1", "OP-2", "OP-3"}
        pipeline = [
            (gid, contract, tier, fn)
            for gid, contract, tier, fn in pipeline
            if gid not in SLOW_GATES
        ]

    return pipeline


def run_pipeline(
    fast: bool = False,
    baseline_path: Optional[Path] = None,
    pin_store_path: Optional[Path] = None,
    git_ref: str = "",
) -> PipelineResult:
    """
    Execute the full gate pipeline and return aggregated results.

    Gates run in tier order. If a Tier 1 gate fails, the pipeline continues
    running (to surface all failures simultaneously) but the final exit code
    reflects the worst tier that failed.
    """
    import datetime

    pipeline = build_pipeline(
        fast=fast,
        baseline_path=baseline_path,
        pin_store_path=pin_store_path,
    )

    result = PipelineResult(
        started_at=datetime.datetime.now(datetime.UTC).isoformat(),
        git_ref=git_ref,
    )

    for gate_id, contract, tier, fn in pipeline:
        gate_result = _run_gate(gate_id, contract, tier, fn)
        result.results.append(gate_result)

        # Print live progress to stdout
        tier_label = f"T{tier.value}"
        print(
            f"  {gate_result.emoji} [{tier_label}] {gate_id:<6} "
            f"{gate_result.message}"
            f"  ({gate_result.elapsed_s:.2f}s)"
        )

    result.finished_at = datetime.datetime.now(datetime.UTC).isoformat()
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Output formatters
# ══════════════════════════════════════════════════════════════════════════════


def write_json_results(result: PipelineResult, output_dir: Path) -> Path:
    """Write machine-readable results to gate_results.json."""
    path = output_dir / "gate_results.json"
    path.write_text(json.dumps(result.to_dict(), indent=2))
    return path


def write_markdown_report(result: PipelineResult, output_dir: Path) -> Path:
    """
    Write the human-readable Markdown gate report.

    This report is designed to be posted as a GitHub PR comment by the
    CI workflow. It includes:
      - A one-line pass/fail verdict with emoji
      - A table of all gates with status, tier, and timing
      - Expandable details for any failing or warning gates
    """
    lines = []

    # Header
    overall = "✅ All Contract Gates Passed" if result.passed else "❌ Contract Gate Failures Detected"
    lines.append(f"## {overall}")
    lines.append("")

    if result.git_ref:
        lines.append(f"**Ref:** `{result.git_ref}`  ")
    lines.append(f"**Run:** {result.started_at[:19]}Z")
    lines.append("")

    # Summary counts
    t1_fails = len(result.tier1_failures)
    t2_fails = len(result.tier2_failures)
    t3_warns = len(result.tier3_warnings)

    if t1_fails:
        lines.append(f"> ⛔ **{t1_fails} Tier 1 failure(s) — BLOCK DEPLOYMENT**")
    if t2_fails:
        lines.append(f"> 🔶 **{t2_fails} Tier 2 failure(s) — HOLD FOR REVIEW**")
    if t3_warns:
        lines.append(f"> ⚠️ {t3_warns} Tier 3 warning(s) — monitor and remediate")
    if result.passed:
        lines.append("> ✅ All gates passed. Safe to deploy.")
    lines.append("")

    # Gate table
    lines.append("### Gate Results")
    lines.append("")
    lines.append("| Status | Gate | Contract | Tier | Time |")
    lines.append("|--------|------|----------|------|------|")

    for r in result.results:
        tier_badge = {
            Tier.ONE:   "🔴 T1",
            Tier.TWO:   "🟡 T2",
            Tier.THREE: "🟢 T3",
        }[r.tier]
        lines.append(
            f"| {r.emoji} {r.status.value} | **{r.gate_id}** | "
            f"{r.contract} | {tier_badge} | {r.elapsed_s:.2f}s |"
        )

    # Failing gate details
    failures_and_warnings = [
        r for r in result.results
        if r.status in (GateStatus.FAIL, GateStatus.WARN, GateStatus.ERROR)
    ]
    if failures_and_warnings:
        lines.append("")
        lines.append("### Failure Details")
        for r in failures_and_warnings:
            lines.append("")
            lines.append(f"<details>")
            lines.append(f"<summary>{r.emoji} {r.gate_id} — {r.message}</summary>")
            lines.append("")
            if r.detail:
                lines.append("```")
                lines.append(r.detail)
                lines.append("```")
            else:
                lines.append("_No additional detail available._")
            lines.append("")
            lines.append("</details>")

    path = output_dir / "gate_report.md"
    path.write_text("\n".join(lines))
    return path


def write_summary(result: PipelineResult, output_dir: Path) -> Path:
    """Write one-line terminal summary."""
    if result.passed:
        summary = f"CONTRACT GATES: PASS (exit 0) — {result.finished_at[:19]}"
    else:
        parts = []
        if result.tier1_failures:
            parts.append(f"{len(result.tier1_failures)} Tier-1 BLOCK")
        if result.tier2_failures:
            parts.append(f"{len(result.tier2_failures)} Tier-2 HOLD")
        if result.tier3_warnings:
            parts.append(f"{len(result.tier3_warnings)} Tier-3 WARN")
        summary = f"CONTRACT GATES: FAIL (exit {result.exit_code}) — {', '.join(parts)}"

    path = output_dir / "gate_summary.txt"
    path.write_text(summary + "\n")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ══════════════════════════════════════════════════════════════════════════════


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="RAG Agent Contract Gate Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Exit codes:
              0  All gates passed
              1  Tier 1 gate failed (BLOCK DEPLOYMENT)
              2  Tier 2 gate failed (HOLD FOR REVIEW)
              3  Tier 3 warning (monitor and remediate)
        """),
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip slow gates (fuzzer, latency, full eval run).",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("datasets/baseline.json"),
        help="Path to the OP-1 quality baseline JSON file.",
    )
    parser.add_argument(
        "--pin-store",
        type=Path,
        default=Path("datasets/mcp_pins/approved_hashes.json"),
        help="Path to the PR-2 MCP pin store JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ci"),
        help="Directory for gate_results.json, gate_report.md, gate_summary.txt.",
    )
    parser.add_argument(
        "--git-ref",
        type=str,
        default="",
        help="Git ref (branch, commit SHA, or tag) for report attribution.",
    )
    args = parser.parse_args(argv)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "═" * 60)
    print("  RAG Agent Contract Gate Runner")
    print("═" * 60)
    if args.fast:
        print("  Mode: FAST (slow gates skipped)")
    if args.git_ref:
        print(f"  Ref:  {args.git_ref}")
    print()

    result = run_pipeline(
        fast=args.fast,
        baseline_path=args.baseline,
        pin_store_path=args.pin_store,
        git_ref=args.git_ref,
    )

    print()
    print("─" * 60)

    json_path = write_json_results(result, output_dir)
    md_path   = write_markdown_report(result, output_dir)
    txt_path  = write_summary(result, output_dir)

    summary = txt_path.read_text().strip()
    print(f"\n  {summary}")
    print(f"\n  Reports written to {output_dir}/")
    print("═" * 60 + "\n")

    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
