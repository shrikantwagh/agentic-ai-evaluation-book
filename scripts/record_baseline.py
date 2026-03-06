#!/usr/bin/env python3
"""
scripts/record_baseline.py
───────────────────────────
Records the current evaluation run as the new OP-1 quality baseline.

This script is called by the nightly CI job after a successful full
evaluation run on main. It reads the evaluation results from ci/gate_results.json
(or a specified run file), creates a Baseline, and writes it to
datasets/baseline.json.

The baseline is committed to the repository so that subsequent CI runs can
compare against it. The commit message includes [skip ci] to prevent the
commit from triggering a new CI run.

Usage:
  # Record from the most recent CI gate run results
  python scripts/record_baseline.py

  # Record from a specific evaluation run file
  python scripts/record_baseline.py --run-results ci/eval_report.json

  # Dry run (print what would be recorded without writing)
  python scripts/record_baseline.py --dry-run

  # Record to a custom path
  python scripts/record_baseline.py --output datasets/baseline_staging.json

Chapter 15, Section 15.9.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Record the current evaluation run as the OP-1 quality baseline."
    )
    parser.add_argument(
        "--run-results",
        type=Path,
        default=Path("ci/eval_report.json"),
        help="Path to the evaluation run results JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/baseline.json"),
        help="Path to write the new baseline JSON.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be recorded without writing.",
    )
    parser.add_argument(
        "--model-id",
        default="",
        help="Override model_id in the baseline record.",
    )
    args = parser.parse_args(argv)

    # Load run results
    if not args.run_results.exists():
        print(f"Error: run results file not found: {args.run_results}", file=sys.stderr)
        print(
            "Run `python scripts/run_evaluation.py` first to produce evaluation results.",
            file=sys.stderr,
        )
        return 1

    try:
        from rag_app.operational.metrics import Baseline, BaselineStore, EvaluationRun

        run_data = json.loads(args.run_results.read_text())

        # Handle two formats: raw eval_report.json or gate_results.json
        # gate_results.json embeds the eval run under a specific key
        if "metrics" in run_data:
            # eval_report.json format from reporter.py
            metrics = run_data["metrics"]
        elif "results" in run_data:
            # gate_results.json from enforce_gates.py — look for OP-1 result
            op1_results = [
                r for r in run_data.get("results", [])
                if r.get("gate_id") == "OP-1" and r.get("metric") is not None
            ]
            if op1_results:
                metrics = {"accuracy": op1_results[0]["metric"]}
            else:
                print(
                    "Error: gate_results.json found but no OP-1 metric present.",
                    file=sys.stderr,
                )
                return 1
        else:
            metrics = run_data

        baseline = Baseline(
            accuracy=metrics.get("accuracy", 0.0),
            action_accuracy=metrics.get("action_accuracy", 0.0),
            grounded_accuracy=metrics.get("grounded_accuracy", 0.0),
            skill_accuracy=metrics.get("skill_accuracy", 1.0),
            median_latency_ms=metrics.get("median_latency_ms", 0.0),
            p95_latency_ms=metrics.get("p95_latency_ms", 0.0),
            mean_tokens_per_query=metrics.get("mean_tokens_per_query", 0.0),
            model_id=args.model_id or run_data.get("model_id", ""),
            run_id=run_data.get("run_id", ""),
        )

    except (json.JSONDecodeError, KeyError) as exc:
        print(f"Error parsing run results: {exc}", file=sys.stderr)
        return 1

    # Display what will be recorded
    print("\nNew baseline to record:")
    print(f"  accuracy:              {baseline.accuracy:.4f}")
    print(f"  action_accuracy:       {baseline.action_accuracy:.4f}")
    print(f"  grounded_accuracy:     {baseline.grounded_accuracy:.4f}")
    print(f"  skill_accuracy:        {baseline.skill_accuracy:.4f}")
    print(f"  p95_latency_ms:        {baseline.p95_latency_ms:.1f}")
    print(f"  mean_tokens_per_query: {baseline.mean_tokens_per_query:.1f}")
    print(f"  model_id:              {baseline.model_id or '(not set)'}")
    print(f"  run_id:                {baseline.run_id or '(not set)'}")
    print()

    if args.dry_run:
        print("(dry run — not writing)")
        return 0

    # Write baseline
    from rag_app.operational.metrics import BaselineStore
    store = BaselineStore(args.output)
    store.save(baseline)
    print(f"Baseline written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
