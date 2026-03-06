#!/usr/bin/env python3
"""
scripts/run_evaluation.py
──────────────────────────
CLI entry point for running golden dataset evaluation.

This script is the human-facing interface to the evaluation runner. It is
used in two contexts:

  1. CI (nightly full gate): called by enforce_gates.py to produce the
     EvaluationRun that OP-1 compares against the baseline.

  2. Local debugging: called by engineers investigating regressions, with
     --item, --tags, and --sample flags to focus on specific failure classes.

Usage:
  # Run full evaluation
  python scripts/run_evaluation.py

  # Run a fast 20-item sample
  python scripts/run_evaluation.py --sample 20

  # Run only billing items
  python scripts/run_evaluation.py --tags billing

  # Investigate a specific item
  python scripts/run_evaluation.py --item q042

  # Run and write reports to a specific directory
  python scripts/run_evaluation.py --output-dir ci/ --format all

  # Run and compare to baseline
  python scripts/run_evaluation.py --baseline datasets/baseline.json

Exit codes:
  0  Evaluation complete; accuracy at or above baseline (or no baseline).
  1  Evaluation complete; accuracy regressed below baseline tolerance.
  2  Evaluation failed to run (missing dataset, agent crash, etc.).

Chapter 15, Section 15.8.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import textwrap
from pathlib import Path


def build_agent():
    """
    Build the production agent for evaluation.

    In production, this loads config from environment/files and constructs
    the real EnterpriseRAGAgent with the real VectorRetriever and LLM.
    In the companion repository, this uses the configured components.
    """
    from rag_app.agent.agent import EnterpriseRAGAgent
    from rag_app.core.tracer import InMemoryTracer
    from tests.fakes import FakeRetriever, FakeLLM
    from tests.helpers import make_chunk

    tracer = InMemoryTracer()
    retriever = FakeRetriever(chunks=[])
    llm = FakeLLM(
        response="Based on the policy [EVIDENCE 1], I can answer your question."
    )
    agent = EnterpriseRAGAgent(
        retriever=retriever,
        llm=llm,
        tracer=tracer,
        max_steps=10,
    )
    return agent, retriever


async def _run(args: argparse.Namespace) -> int:
    from rag_app.evaluation.runner import EvaluationRunner, EvaluationConfig
    from rag_app.evaluation.reporter import EvaluationReporter
    from rag_app.operational.metrics import BaselineStore, QualityGate
    from tests.helpers import make_context

    # Build agent and retriever
    agent, retriever = build_agent()

    # Build config
    config = EvaluationConfig(
        dataset_path=Path(args.dataset),
        concurrency=args.concurrency,
        model_id=args.model_id,
        sample_size=args.sample,
        tags_filter=args.tags.split(",") if args.tags else None,
        timeout_per_item_s=args.timeout,
    )

    # Progress display
    last_pct = [-1]

    def progress(n_done: int, n_total: int) -> None:
        pct = int(n_done / n_total * 100)
        if pct != last_pct[0] and (pct % 10 == 0 or n_done == n_total):
            print(f"  {n_done}/{n_total} items ({pct}%)", end="\r", flush=True)
        last_pct[0] = pct

    config.progress_callback = progress if not args.quiet else None

    print(f"\nRunning evaluation...")
    print(f"  Dataset: {config.dataset_path}")
    if config.sample_size:
        print(f"  Sample:  {config.sample_size} items")
    if config.tags_filter:
        print(f"  Tags:    {', '.join(config.tags_filter)}")
    print()

    # Run evaluation
    runner = EvaluationRunner(
        agent=agent,
        retriever=retriever,
        make_context=lambda: make_context(),
        config=config,
    )
    run = await runner.run()
    print()

    # Load baseline for comparison
    baseline = None
    if args.baseline and Path(args.baseline).exists():
        store = BaselineStore(Path(args.baseline))
        baseline = store.load()

    # Generate and write reports
    reporter = EvaluationReporter(run, baseline=baseline)
    output_dir = Path(args.output_dir)

    if args.format in ("all", "text", "plain"):
        print(reporter.plain_text())

    if args.format in ("all", "md", "markdown") or args.output_dir != "ci":
        paths = reporter.write(output_dir)
        if not args.quiet:
            print(f"\nReports written to {output_dir}/")
            for fmt, path in paths.items():
                print(f"  {fmt}: {path}")

    # Compare against baseline and determine exit code
    if baseline:
        gate = QualityGate(accuracy_tolerance=args.tolerance)
        decision = gate.evaluate(run, baseline)
        print(f"\nQuality gate: {'PASS' if decision.passed else 'FAIL'}")
        if not decision.passed:
            print(f"  {decision.summary()}")
            return 1
    else:
        if not args.quiet:
            print("\nNo baseline found — skipping gate comparison.")
            print(f"  Run `python scripts/record_baseline.py` to record this run as baseline.")

    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run golden dataset evaluation against the RAG agent.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              python scripts/run_evaluation.py
              python scripts/run_evaluation.py --sample 20 --tags billing
              python scripts/run_evaluation.py --baseline datasets/baseline.json
        """),
    )
    parser.add_argument(
        "--dataset",
        default="datasets/golden.jsonl",
        help="Path to the golden dataset JSONL file.",
    )
    parser.add_argument(
        "--baseline",
        default="datasets/baseline.json",
        help="Path to baseline JSON for comparison. Skip if absent.",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Evaluate a random sample of N items.",
    )
    parser.add_argument(
        "--tags",
        default=None,
        help="Comma-separated list of tags to filter on.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Maximum concurrent evaluations.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-item timeout in seconds.",
    )
    parser.add_argument(
        "--model-id",
        default="",
        help="Model version tag for this run.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="Accuracy drop tolerance for OP-1 gate (default 0.02 = 2%%).",
    )
    parser.add_argument(
        "--output-dir",
        default="ci",
        help="Directory for report files.",
    )
    parser.add_argument(
        "--format",
        choices=["all", "text", "plain", "md", "markdown", "json"],
        default="all",
        help="Report format to display/write.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output.",
    )

    args = parser.parse_args(argv)

    try:
        return asyncio.run(_run(args))
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
