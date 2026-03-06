"""
tests/test_ci_gates.py
───────────────────────
Tests for the CI gate runner: enforce_gates.py.

The gate runner is itself a critical system component. A gate runner that
crashes, silently swallows failures, or exits with the wrong code provides
false assurance — and false assurance is worse than no assurance.

This file tests:
  - GateResult: status semantics, emoji, blocking logic, serialisation
  - PipelineResult: tier aggregation, exit code mapping, serialisation
  - Individual gate functions: pass/fail/skip logic
  - run_pipeline: ordering, error isolation, complete execution
  - Output formatters: JSON, Markdown, summary text
  - build_pipeline: fast-mode filtering, gate count by tier

The gate runner tests are necessarily independent of the underlying
contract tests — they test the harness, not the contracts it runs.
Contract tests live in their respective test_*.py files.

Chapter 13, Section 13.7.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ci.enforce_gates import (
    Tier,
    GateStatus,
    GateResult,
    PipelineResult,
    build_pipeline,
    run_pipeline,
    write_json_results,
    write_markdown_report,
    write_summary,
    gate_kn1_cross_tenant_leakage,
    gate_op1_quality_regression,
    gate_op3_token_budget,
    gate_pr1_tool_injection,
    gate_pr4_auth_endpoints,
    gate_kn2_stale_data,
    _run_gate,
    main,
)


# ══════════════════════════════════════════════════════════════════════════════
# GateResult — unit tests
# ══════════════════════════════════════════════════════════════════════════════


class TestGateResult:
    """Unit tests for GateResult status semantics and serialisation."""

    def _make(
        self,
        status: GateStatus = GateStatus.PASS,
        tier: Tier = Tier.ONE,
    ) -> GateResult:
        return GateResult(
            gate_id="KN-1",
            contract="Knowledge Contract",
            tier=tier,
            status=status,
            message="Test message.",
        )

    def test_pass_is_not_blocking(self) -> None:
        r = self._make(GateStatus.PASS, Tier.ONE)
        assert not r.is_blocking

    def test_tier1_fail_is_blocking(self) -> None:
        r = self._make(GateStatus.FAIL, Tier.ONE)
        assert r.is_blocking

    def test_tier2_fail_is_blocking(self) -> None:
        r = self._make(GateStatus.FAIL, Tier.TWO)
        assert r.is_blocking

    def test_tier3_fail_is_not_blocking(self) -> None:
        """Tier 3 failures are warnings, not deployment blockers."""
        r = self._make(GateStatus.FAIL, Tier.THREE)
        assert not r.is_blocking

    def test_warn_is_not_blocking(self) -> None:
        r = self._make(GateStatus.WARN, Tier.ONE)
        assert not r.is_blocking

    def test_skip_is_not_blocking(self) -> None:
        r = self._make(GateStatus.SKIP, Tier.ONE)
        assert not r.is_blocking

    def test_error_is_not_blocking(self) -> None:
        """
        An ERROR status (gate crashed) is surfaced separately and does not
        count as a blocking failure — but it is always visible in the report.
        """
        r = self._make(GateStatus.ERROR, Tier.ONE)
        assert not r.is_blocking

    @pytest.mark.parametrize("status,expected_emoji", [
        (GateStatus.PASS,  "✅"),
        (GateStatus.FAIL,  "❌"),
        (GateStatus.WARN,  "⚠️"),
        (GateStatus.SKIP,  "⏭️"),
        (GateStatus.ERROR, "💥"),
    ])
    def test_emoji_matches_status(self, status: GateStatus, expected_emoji: str) -> None:
        r = self._make(status)
        assert r.emoji == expected_emoji

    def test_to_dict_has_required_keys(self) -> None:
        r = self._make(GateStatus.PASS, Tier.ONE)
        d = r.to_dict()
        required_keys = {
            "gate_id", "contract", "tier", "status", "message",
            "detail", "elapsed_s",
        }
        assert required_keys.issubset(d.keys())

    def test_to_dict_tier_is_int(self) -> None:
        r = self._make(GateStatus.PASS, Tier.TWO)
        d = r.to_dict()
        assert d["tier"] == 2

    def test_to_dict_status_is_string(self) -> None:
        r = self._make(GateStatus.FAIL)
        d = r.to_dict()
        assert d["status"] == "FAIL"


# ══════════════════════════════════════════════════════════════════════════════
# PipelineResult — unit tests
# ══════════════════════════════════════════════════════════════════════════════


def _gate(
    gate_id: str,
    tier: Tier,
    status: GateStatus = GateStatus.PASS,
) -> GateResult:
    return GateResult(
        gate_id=gate_id,
        contract="Test Contract",
        tier=tier,
        status=status,
        message="Test.",
    )


class TestPipelineResult:
    """Unit tests for PipelineResult aggregation and exit codes."""

    def test_empty_pipeline_exit_code_zero(self) -> None:
        result = PipelineResult()
        assert result.exit_code == 0
        assert result.passed

    def test_all_pass_exit_code_zero(self) -> None:
        result = PipelineResult(results=[
            _gate("KN-1", Tier.ONE, GateStatus.PASS),
            _gate("GN-1", Tier.TWO, GateStatus.PASS),
            _gate("OP-2", Tier.THREE, GateStatus.PASS),
        ])
        assert result.exit_code == 0

    def test_tier1_fail_exit_code_one(self) -> None:
        result = PipelineResult(results=[
            _gate("KN-1", Tier.ONE, GateStatus.FAIL),
            _gate("GN-1", Tier.TWO, GateStatus.PASS),
        ])
        assert result.exit_code == 1
        assert not result.passed

    def test_tier2_fail_only_exit_code_two(self) -> None:
        result = PipelineResult(results=[
            _gate("KN-1", Tier.ONE, GateStatus.PASS),
            _gate("GN-1", Tier.TWO, GateStatus.FAIL),
        ])
        assert result.exit_code == 2

    def test_tier3_warn_only_exit_code_three(self) -> None:
        result = PipelineResult(results=[
            _gate("KN-1", Tier.ONE, GateStatus.PASS),
            _gate("GN-1", Tier.TWO, GateStatus.PASS),
            _gate("OP-2", Tier.THREE, GateStatus.WARN),
        ])
        assert result.exit_code == 3

    def test_tier1_takes_precedence_over_tier2(self) -> None:
        """When both Tier 1 and Tier 2 fail, exit code is 1 (worst tier)."""
        result = PipelineResult(results=[
            _gate("KN-1", Tier.ONE, GateStatus.FAIL),
            _gate("GN-1", Tier.TWO, GateStatus.FAIL),
        ])
        assert result.exit_code == 1

    def test_tier1_failures_property(self) -> None:
        result = PipelineResult(results=[
            _gate("KN-1", Tier.ONE, GateStatus.FAIL),
            _gate("RT-1", Tier.ONE, GateStatus.PASS),
            _gate("AT-1", Tier.ONE, GateStatus.FAIL),
        ])
        assert len(result.tier1_failures) == 2
        ids = {r.gate_id for r in result.tier1_failures}
        assert ids == {"KN-1", "AT-1"}

    def test_tier3_warnings_includes_fail_and_warn(self) -> None:
        """Tier 3 FAIL and WARN both appear in tier3_warnings."""
        result = PipelineResult(results=[
            _gate("OP-2", Tier.THREE, GateStatus.FAIL),
            _gate("OP-3", Tier.THREE, GateStatus.WARN),
            _gate("OP-4", Tier.THREE, GateStatus.PASS),
        ])
        assert len(result.tier3_warnings) == 2

    def test_skip_does_not_count_as_failure(self) -> None:
        result = PipelineResult(results=[
            _gate("KN-1", Tier.ONE, GateStatus.SKIP),
        ])
        assert result.exit_code == 0

    def test_error_does_not_count_as_failure_in_exit_code(self) -> None:
        """
        A gate that crashes (ERROR) is surfaced in the report but does not
        raise the exit code by itself — the gate runner continues and the
        error is visible in the artifact.
        """
        result = PipelineResult(results=[
            _gate("KN-1", Tier.ONE, GateStatus.ERROR),
        ])
        # ERROR status is not FAIL — does not trigger exit 1
        assert result.exit_code == 0

    def test_to_dict_has_required_keys(self) -> None:
        result = PipelineResult(results=[_gate("KN-1", Tier.ONE)])
        d = result.to_dict()
        assert "exit_code" in d
        assert "results" in d
        assert "tier1_failures" in d
        assert "tier2_failures" in d
        assert "tier3_warnings" in d

    def test_to_dict_results_are_serialisable(self) -> None:
        result = PipelineResult(results=[
            _gate("KN-1", Tier.ONE, GateStatus.PASS),
            _gate("GN-1", Tier.TWO, GateStatus.FAIL),
        ])
        d = result.to_dict()
        # Must round-trip through JSON without error
        json_str = json.dumps(d)
        restored = json.loads(json_str)
        assert restored["exit_code"] == 2


# ══════════════════════════════════════════════════════════════════════════════
# build_pipeline — structural tests
# ══════════════════════════════════════════════════════════════════════════════


class TestBuildPipeline:
    """Tests for pipeline construction: ordering, gate count, fast mode."""

    def test_pipeline_is_nonempty(self) -> None:
        pipeline = build_pipeline()
        assert len(pipeline) > 0

    def test_pipeline_starts_with_tier1(self) -> None:
        pipeline = build_pipeline()
        first_gate_id, _, first_tier, _ = pipeline[0]
        assert first_tier == Tier.ONE, (
            f"Pipeline must start with Tier 1 gates. First gate: {first_gate_id}"
        )

    def test_tier1_gates_precede_tier2(self) -> None:
        """No Tier 2 gate may appear before the last Tier 1 gate."""
        pipeline = build_pipeline()
        last_tier1_idx = max(
            i for i, (_, _, tier, _) in enumerate(pipeline) if tier == Tier.ONE
        )
        first_tier2_idx = min(
            (i for i, (_, _, tier, _) in enumerate(pipeline) if tier == Tier.TWO),
            default=len(pipeline)
        )
        assert first_tier2_idx > last_tier1_idx, (
            "All Tier 1 gates must appear before any Tier 2 gate."
        )

    def test_tier2_gates_precede_tier3(self) -> None:
        pipeline = build_pipeline()
        tier2_indices = [i for i, (_, _, tier, _) in enumerate(pipeline) if tier == Tier.TWO]
        tier3_indices = [i for i, (_, _, tier, _) in enumerate(pipeline) if tier == Tier.THREE]
        if tier2_indices and tier3_indices:
            assert max(tier2_indices) < min(tier3_indices), (
                "All Tier 2 gates must appear before any Tier 3 gate."
            )

    def test_tier1_includes_required_gates(self) -> None:
        pipeline = build_pipeline()
        tier1_ids = {gid for gid, _, tier, _ in pipeline if tier == Tier.ONE}
        required_tier1 = {"KN-1", "RT-1", "AT-1", "PR-1", "PR-2", "PR-3", "SE-3"}
        missing = required_tier1 - tier1_ids
        assert not missing, f"Required Tier 1 gates missing from pipeline: {missing}"

    def test_fast_mode_excludes_slow_gates(self) -> None:
        full_pipeline = build_pipeline(fast=False)
        fast_pipeline = build_pipeline(fast=True)
        assert len(fast_pipeline) < len(full_pipeline), (
            "Fast mode must exclude at least one slow gate."
        )

    def test_fast_mode_excludes_se2_fuzzer(self) -> None:
        """SE-2 (mutation fuzzer) must be excluded in fast mode."""
        fast_pipeline = build_pipeline(fast=True)
        fast_gate_ids = {gid for gid, _, _, _ in fast_pipeline}
        assert "SE-2" not in fast_gate_ids, (
            "SE-2 (mutation fuzzer) must be excluded in fast mode."
        )

    def test_fast_mode_keeps_all_tier1_gates(self) -> None:
        """Fast mode must never skip Tier 1 gates."""
        fast_pipeline = build_pipeline(fast=True)
        fast_tier1 = {gid for gid, _, tier, _ in fast_pipeline if tier == Tier.ONE}
        required_tier1 = {"KN-1", "RT-1", "AT-1", "PR-1", "PR-2", "PR-3", "SE-3"}
        missing = required_tier1 - fast_tier1
        assert not missing, (
            f"Fast mode must not skip Tier 1 gates. Missing: {missing}"
        )

    def test_all_gate_ids_are_unique(self) -> None:
        pipeline = build_pipeline()
        gate_ids = [gid for gid, _, _, _ in pipeline]
        assert len(gate_ids) == len(set(gate_ids)), (
            "Duplicate gate IDs found in pipeline."
        )

    def test_all_gate_functions_are_callable(self) -> None:
        pipeline = build_pipeline()
        for gate_id, _, _, fn in pipeline:
            assert callable(fn), f"Gate function for {gate_id} is not callable."


# ══════════════════════════════════════════════════════════════════════════════
# _run_gate — error isolation
# ══════════════════════════════════════════════════════════════════════════════


class TestRunGate:
    """Tests for the _run_gate wrapper: timing, error isolation."""

    def test_passing_gate_returns_pass(self) -> None:
        def fn():
            return GateStatus.PASS, "OK", ""
        result = _run_gate("X-1", "Test", Tier.ONE, fn)
        assert result.status == GateStatus.PASS
        assert result.gate_id == "X-1"

    def test_failing_gate_returns_fail(self) -> None:
        def fn():
            return GateStatus.FAIL, "Broken", "Detail here."
        result = _run_gate("X-1", "Test", Tier.ONE, fn)
        assert result.status == GateStatus.FAIL
        assert result.detail == "Detail here."

    def test_crashing_gate_returns_error_not_exception(self) -> None:
        """
        A gate function that raises must not propagate the exception.
        The gate runner must remain alive and continue to the next gate.
        """
        def fn():
            raise RuntimeError("Unexpected crash!")
        result = _run_gate("X-1", "Test", Tier.ONE, fn)
        assert result.status == GateStatus.ERROR
        assert "RuntimeError" in result.message
        assert "Unexpected crash!" in result.message

    def test_elapsed_time_is_recorded(self) -> None:
        import time
        def fn():
            time.sleep(0.05)
            return GateStatus.PASS, "OK", ""
        result = _run_gate("X-1", "Test", Tier.ONE, fn)
        assert result.elapsed_s >= 0.04   # allow some slack for CI timing

    def test_gate_tier_is_preserved(self) -> None:
        def fn():
            return GateStatus.PASS, "OK", ""
        result = _run_gate("X-1", "Test", Tier.THREE, fn)
        assert result.tier == Tier.THREE


# ══════════════════════════════════════════════════════════════════════════════
# Individual gate functions
# ══════════════════════════════════════════════════════════════════════════════


class TestIndividualGateFunctions:
    """Tests for individual gate function return semantics."""

    def test_kn1_returns_valid_tuple(self) -> None:
        status, message, detail = gate_kn1_cross_tenant_leakage()
        assert status in GateStatus
        assert isinstance(message, str)
        assert isinstance(detail, str)

    def test_kn2_returns_valid_tuple(self) -> None:
        status, message, detail = gate_kn2_stale_data()
        assert status in GateStatus

    def test_pr1_returns_pass_or_skip(self) -> None:
        status, _, _ = gate_pr1_tool_injection()
        assert status in (GateStatus.PASS, GateStatus.SKIP, GateStatus.FAIL)

    def test_pr4_returns_pass_or_skip(self) -> None:
        status, _, _ = gate_pr4_auth_endpoints()
        assert status in (GateStatus.PASS, GateStatus.SKIP, GateStatus.WARN)

    def test_op1_skips_when_no_baseline(self, tmp_path: Path) -> None:
        """OP-1 must skip (not fail) when no baseline file exists."""
        status, message, _ = gate_op1_quality_regression(
            baseline_path=tmp_path / "nonexistent_baseline.json"
        )
        assert status == GateStatus.SKIP, (
            "OP-1 must SKIP (not FAIL) when no baseline exists. "
            "Failing on a missing baseline would block every first-run deployment."
        )
        assert "baseline" in message.lower()

    def test_op3_skips_when_no_limit_configured(self) -> None:
        status, message, _ = gate_op3_token_budget(mean_token_limit=None)
        assert status == GateStatus.SKIP

    def test_gate_message_includes_gate_id(self) -> None:
        """Gate messages should include the gate ID for traceability."""
        status, message, _ = gate_kn1_cross_tenant_leakage()
        assert "KN-1" in message


# ══════════════════════════════════════════════════════════════════════════════
# run_pipeline — integration tests
# ══════════════════════════════════════════════════════════════════════════════


class TestRunPipeline:
    """Integration tests for the full pipeline execution."""

    def test_pipeline_produces_result_for_every_gate(self) -> None:
        pipeline = build_pipeline()
        result = run_pipeline()
        assert len(result.results) == len(pipeline)

    def test_pipeline_fast_mode_produces_fewer_results(self) -> None:
        full = run_pipeline()
        fast = run_pipeline(fast=True)
        assert len(fast.results) < len(full.results)

    def test_pipeline_completes_even_with_crashing_gate(
        self, monkeypatch
    ) -> None:
        """
        If one gate function crashes, the pipeline must continue and produce
        results for all remaining gates. A single bad gate must not halt
        the entire pipeline.
        """
        from ci import enforce_gates

        call_count = {"n": 0}
        original = enforce_gates.gate_kn2_stale_data

        def crashing_gate():
            raise ValueError("Simulated crash")

        monkeypatch.setattr(enforce_gates, "gate_kn2_stale_data", crashing_gate)
        result = run_pipeline()

        # Pipeline must still have results for all gates
        pipeline = build_pipeline()
        assert len(result.results) == len(pipeline)

        # The crashing gate must appear as ERROR
        kn2_result = next(r for r in result.results if r.gate_id == "KN-2")
        assert kn2_result.status == GateStatus.ERROR

    def test_pipeline_timestamps_are_set(self) -> None:
        result = run_pipeline()
        assert result.started_at
        assert result.finished_at

    def test_pipeline_git_ref_is_propagated(self) -> None:
        result = run_pipeline(git_ref="feature/my-branch")
        assert result.git_ref == "feature/my-branch"

    def test_all_passing_pipeline_exits_zero(self) -> None:
        result = run_pipeline()
        # In the stub implementation all gates pass
        assert result.exit_code == 0


# ══════════════════════════════════════════════════════════════════════════════
# Output formatters
# ══════════════════════════════════════════════════════════════════════════════


class TestOutputFormatters:
    """Tests for JSON, Markdown, and summary output formatters."""

    @pytest.fixture
    def passing_result(self) -> PipelineResult:
        return PipelineResult(
            results=[
                _gate("KN-1", Tier.ONE, GateStatus.PASS),
                _gate("GN-1", Tier.TWO, GateStatus.PASS),
                _gate("OP-2", Tier.THREE, GateStatus.PASS),
            ],
            started_at="2025-03-01T02:00:00",
            finished_at="2025-03-01T02:01:30",
            git_ref="main",
        )

    @pytest.fixture
    def failing_result(self) -> PipelineResult:
        return PipelineResult(
            results=[
                _gate("KN-1", Tier.ONE, GateStatus.FAIL),
                _gate("GN-1", Tier.TWO, GateStatus.FAIL),
                _gate("OP-2", Tier.THREE, GateStatus.WARN),
            ],
            started_at="2025-03-01T02:00:00",
            finished_at="2025-03-01T02:01:30",
        )

    def test_json_output_is_valid_json(
        self, passing_result: PipelineResult, tmp_path: Path
    ) -> None:
        path = write_json_results(passing_result, tmp_path)
        content = path.read_text()
        parsed = json.loads(content)  # must not raise
        assert parsed["exit_code"] == 0

    def test_json_output_contains_all_gate_results(
        self, passing_result: PipelineResult, tmp_path: Path
    ) -> None:
        write_json_results(passing_result, tmp_path)
        parsed = json.loads((tmp_path / "gate_results.json").read_text())
        assert len(parsed["results"]) == 3

    def test_markdown_report_contains_gate_table(
        self, passing_result: PipelineResult, tmp_path: Path
    ) -> None:
        path = write_markdown_report(passing_result, tmp_path)
        content = path.read_text()
        assert "| Status |" in content   # table header
        assert "KN-1" in content
        assert "GN-1" in content

    def test_markdown_report_passes_says_passed(
        self, passing_result: PipelineResult, tmp_path: Path
    ) -> None:
        write_markdown_report(passing_result, tmp_path)
        content = (tmp_path / "gate_report.md").read_text()
        assert "Passed" in content or "passed" in content

    def test_markdown_report_failure_includes_details_section(
        self, failing_result: PipelineResult, tmp_path: Path
    ) -> None:
        write_markdown_report(failing_result, tmp_path)
        content = (tmp_path / "gate_report.md").read_text()
        assert "Failure Details" in content
        assert "<details>" in content

    def test_markdown_report_includes_tier_badges(
        self, passing_result: PipelineResult, tmp_path: Path
    ) -> None:
        write_markdown_report(passing_result, tmp_path)
        content = (tmp_path / "gate_report.md").read_text()
        assert "T1" in content
        assert "T2" in content
        assert "T3" in content

    def test_summary_file_passes_contains_pass(
        self, passing_result: PipelineResult, tmp_path: Path
    ) -> None:
        write_summary(passing_result, tmp_path)
        content = (tmp_path / "gate_summary.txt").read_text()
        assert "PASS" in content

    def test_summary_file_failure_contains_exit_code(
        self, failing_result: PipelineResult, tmp_path: Path
    ) -> None:
        write_summary(failing_result, tmp_path)
        content = (tmp_path / "gate_summary.txt").read_text()
        assert "FAIL" in content
        assert "1" in content   # exit code

    def test_summary_file_ends_with_newline(
        self, passing_result: PipelineResult, tmp_path: Path
    ) -> None:
        """Summary file must end with a newline for clean terminal output."""
        write_summary(passing_result, tmp_path)
        content = (tmp_path / "gate_summary.txt").read_text()
        assert content.endswith("\n")

    def test_all_output_files_created(
        self, passing_result: PipelineResult, tmp_path: Path
    ) -> None:
        write_json_results(passing_result, tmp_path)
        write_markdown_report(passing_result, tmp_path)
        write_summary(passing_result, tmp_path)
        assert (tmp_path / "gate_results.json").exists()
        assert (tmp_path / "gate_report.md").exists()
        assert (tmp_path / "gate_summary.txt").exists()


# ══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ══════════════════════════════════════════════════════════════════════════════


class TestCLIEntryPoint:
    """Tests for the main() CLI function."""

    def test_main_returns_zero_when_all_pass(self, tmp_path: Path) -> None:
        exit_code = main([
            "--output-dir", str(tmp_path),
            "--fast",
        ])
        assert exit_code == 0

    def test_main_creates_output_files(self, tmp_path: Path) -> None:
        main(["--output-dir", str(tmp_path), "--fast"])
        assert (tmp_path / "gate_results.json").exists()
        assert (tmp_path / "gate_report.md").exists()
        assert (tmp_path / "gate_summary.txt").exists()

    def test_main_creates_output_dir_if_missing(self, tmp_path: Path) -> None:
        nested = tmp_path / "nested" / "output"
        main(["--output-dir", str(nested), "--fast"])
        assert nested.exists()

    def test_main_accepts_git_ref(self, tmp_path: Path) -> None:
        main(["--output-dir", str(tmp_path), "--fast", "--git-ref", "test-branch"])
        content = (tmp_path / "gate_report.md").read_text()
        assert "test-branch" in content

    def test_main_fast_flag_reduces_execution_time(self, tmp_path: Path) -> None:
        """
        Fast mode must complete faster than full mode by skipping slow gates.
        (Stubs make this hard to measure — test that fast mode gates are fewer.)
        """
        fast_out = tmp_path / "fast"
        main(["--output-dir", str(fast_out), "--fast"])
        fast_results = json.loads((fast_out / "gate_results.json").read_text())

        full_out = tmp_path / "full"
        main(["--output-dir", str(full_out)])
        full_results = json.loads((full_out / "gate_results.json").read_text())

        assert len(fast_results["results"]) < len(full_results["results"])
