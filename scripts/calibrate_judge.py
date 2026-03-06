#!/usr/bin/env python3
"""
scripts/calibrate_judge.py
───────────────────────────
Calibration tool: compare the LLM judge's verdicts against human labels
to measure agreement and identify systematic bias.

Before deploying the judge in CI gates, you must verify that its verdicts
agree with human judgments at an acceptable rate. A judge that disagrees
with humans on 30% of faithfulness cases is not useful as a gate — it
will either flood CI with false alarms or silently pass real failures.

This script:
  1. Loads a human-labeled calibration set (datasets/judge_calibration.jsonl).
  2. Runs the judge on each item.
  3. Computes agreement rate, Cohen's kappa, and per-dimension breakdowns.
  4. Reports systematic biases: dimensions where the judge is consistently
     harsher or more lenient than humans.
  5. Writes calibration results to ci/judge_calibration_report.json.

Human calibration set format (datasets/judge_calibration.jsonl):
  Each line is a JSON object with:
    item_id:        str
    query:          str
    answer:         str
    evidence_chunks: list[str]
    human_scores:   {dimension: score (0-3)}
    notes:          str (optional, explains the human scoring decision)

Interpretation guidelines:
  Agreement rate >= 0.80: acceptable for CI use
  Cohen's kappa  >= 0.60: substantial agreement — deploy the judge
  Cohen's kappa  >= 0.40: moderate agreement — use with human review
  Cohen's kappa  <  0.40: poor agreement — do not use as CI gate; revise prompts

Chapter 16, Section 16.9.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import defaultdict
from pathlib import Path


def _cohen_kappa(human_scores: list[int], judge_scores: list[int]) -> float:
    """
    Compute Cohen's kappa for inter-rater agreement.

    Kappa measures agreement beyond chance. A kappa of 1.0 indicates
    perfect agreement; 0.0 indicates chance agreement; negative values
    indicate systematic disagreement.
    """
    n = len(human_scores)
    if n == 0:
        return 0.0

    # Convert to binary pass/fail for kappa computation (threshold=2)
    h_binary = [1 if s >= 2 else 0 for s in human_scores]
    j_binary = [1 if s >= 2 else 0 for s in judge_scores]

    # Observed agreement
    p_o = sum(h == j for h, j in zip(h_binary, j_binary)) / n

    # Expected agreement by chance
    p_h_pass = sum(h_binary) / n
    p_j_pass = sum(j_binary) / n
    p_e = (p_h_pass * p_j_pass) + ((1 - p_h_pass) * (1 - p_j_pass))

    if p_e == 1.0:
        return 1.0
    return (p_o - p_e) / (1 - p_e)


async def _run_calibration(args: argparse.Namespace) -> int:
    from rag_app.evaluation.judge import JudgeClient, JudgeConfig, JudgeDimension

    cal_path = Path(args.calibration_set)
    if not cal_path.exists():
        print(f"Error: calibration set not found: {cal_path}", file=sys.stderr)
        print(
            "Create datasets/judge_calibration.jsonl with human-labeled items.",
            file=sys.stderr,
        )
        return 1

    items = []
    with cal_path.open() as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))

    if not items:
        print("Error: calibration set is empty.", file=sys.stderr)
        return 1

    print(f"\nCalibrating judge against {len(items)} human-labeled items...")
    print(f"  Calibration set: {cal_path}")
    print()

    # Build judge (uses real LLM if configured, stub for dry-run)
    if args.dry_run:
        print("(Dry run: using stub judge that always scores 2)")

        def stub_llm(prompt):
            return json.dumps({"score": 2, "confidence": "high", "reasoning": "stub"})

        llm_complete = stub_llm
    else:
        from rag_app.agent.agent import build_llm_complete
        llm_complete = build_llm_complete(model=args.model)

    config = JudgeConfig()
    client = JudgeClient(llm_complete=llm_complete, config=config)

    # Run judge on all items
    results_by_dim: dict[str, list[tuple[int, int]]] = defaultdict(list)
    failed_items = []

    for i, item in enumerate(items):
        print(f"  {i + 1}/{len(items)}: {item['item_id']}", end="\r", flush=True)

        judge_result = await client.evaluate(
            item_id=item["item_id"],
            query=item["query"],
            answer=item["answer"],
            evidence_chunks=item.get("evidence_chunks", []),
        )

        human_scores = item.get("human_scores", {})
        for verdict in judge_result.verdicts:
            dim = verdict.dimension.value
            if dim in human_scores:
                results_by_dim[dim].append((human_scores[dim], verdict.score))
                if abs(human_scores[dim] - verdict.score) >= 2:
                    failed_items.append({
                        "item_id": item["item_id"],
                        "dimension": dim,
                        "human_score": human_scores[dim],
                        "judge_score": verdict.score,
                        "verdict_reasoning": verdict.reasoning,
                        "human_notes": item.get("notes", ""),
                    })

    print()

    # Compute metrics per dimension
    report = {
        "n_items": len(items),
        "dimensions": {},
        "large_disagreements": failed_items[:20],
    }

    overall_agree = []
    overall_human = []
    overall_judge = []

    for dim, pairs in results_by_dim.items():
        human_s = [p[0] for p in pairs]
        judge_s = [p[1] for p in pairs]
        agree = sum(h == j for h, j in zip(human_s, judge_s)) / len(pairs)
        kappa = _cohen_kappa(human_s, judge_s)
        mean_human = sum(human_s) / len(human_s)
        mean_judge = sum(judge_s) / len(judge_s)
        bias = mean_judge - mean_human  # positive = judge harsher

        report["dimensions"][dim] = {
            "n": len(pairs),
            "agreement_rate": round(agree, 3),
            "cohen_kappa": round(kappa, 3),
            "mean_human_score": round(mean_human, 2),
            "mean_judge_score": round(mean_judge, 2),
            "bias": round(bias, 2),
        }

        overall_agree.extend([h == j for h, j in zip(human_s, judge_s)])
        overall_human.extend(human_s)
        overall_judge.extend(judge_s)

    # Overall metrics
    overall_agreement = sum(overall_agree) / len(overall_agree) if overall_agree else 0.0
    overall_kappa = _cohen_kappa(overall_human, overall_judge)
    report["overall"] = {
        "agreement_rate": round(overall_agreement, 3),
        "cohen_kappa": round(overall_kappa, 3),
    }

    # Print report
    print("=" * 60)
    print("JUDGE CALIBRATION REPORT")
    print("=" * 60)
    print(f"Overall agreement: {overall_agreement:.1%}")
    print(f"Overall kappa:     {overall_kappa:.3f}")
    print()

    for dim, metrics in report["dimensions"].items():
        kappa = metrics["cohen_kappa"]
        status = "✅" if kappa >= 0.60 else ("⚠️" if kappa >= 0.40 else "❌")
        print(
            f"  {status} {dim:15s}: agreement={metrics['agreement_rate']:.1%}, "
            f"kappa={kappa:.3f}, bias={metrics['bias']:+.2f}"
        )

    if failed_items:
        print(f"\n{len(failed_items)} large disagreements (|Δscore| ≥ 2):")
        for d in failed_items[:5]:
            print(f"  [{d['item_id']}] {d['dimension']}: human={d['human_score']}, judge={d['judge_score']}")
            print(f"    Judge reasoning: {d['verdict_reasoning'][:80]}")

    print()
    if overall_kappa >= 0.60:
        print("CALIBRATION PASSED — judge suitable for CI gates.")
    elif overall_kappa >= 0.40:
        print("CALIBRATION MARGINAL — use with human review enabled.")
    else:
        print("CALIBRATION FAILED — revise prompts before deploying.")

    # Write results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2))
    print(f"\nCalibration report written to {output_path}")

    if args.require_kappa and overall_kappa < float(args.require_kappa):
        return 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate the LLM judge against human labels."
    )
    parser.add_argument(
        "--calibration-set",
        default="datasets/judge_calibration.jsonl",
        help="Path to the human-labeled calibration JSONL file.",
    )
    parser.add_argument(
        "--model",
        default="claude-sonnet-4-6",
        help="Model to use for judge calls.",
    )
    parser.add_argument(
        "--output",
        default="ci/judge_calibration_report.json",
        help="Output path for the calibration report JSON.",
    )
    parser.add_argument(
        "--require-kappa",
        type=float,
        default=None,
        help="Exit with code 1 if overall kappa is below this threshold.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use stub LLM responses (for testing the script itself).",
    )
    args = parser.parse_args(argv)

    try:
        return asyncio.run(_run_calibration(args))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
