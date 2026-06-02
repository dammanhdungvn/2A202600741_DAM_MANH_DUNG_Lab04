"""
run_grader.py — Extended grader wrapper with Qwen provider support.

This script wraps the official grade/scoring.py grader but adds support for
the ``qwen`` provider, which is not available in the original CLI.

Usage:
    python src/run_grader.py --provider qwen
    python src/run_grader.py --provider google --model-name gemini-2.5-flash
    python src/run_grader.py --provider ollama

This is safe to run independently. It does not modify grade/scoring.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from grade.scoring import (
    CaseScore,
    grade_result,
    coerce_result,
    load_cases,
    summarize_scores,
)
from src.agent.graph import run_agent


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extended grader — supports google, ollama, and qwen providers"
    )
    parser.add_argument("--cases", default=str(ROOT_DIR / "data" / "graded_cases.json"))
    parser.add_argument("--provider", default="google", choices=["google", "ollama", "qwen"])
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--today", default="2026-06-01")
    parser.add_argument("--pass-threshold", type=float, default=80.0)
    parser.add_argument("--judge-provider", default=None, choices=["google", "ollama", "qwen"])
    parser.add_argument("--judge-model-name", default=None)
    parser.add_argument("--cases-limit", type=int, default=3, help="Number of cases to grade (default 3 to match official grader)")
    args = parser.parse_args()

    cases = load_cases(Path(args.cases))
    effective_judge_provider = args.judge_provider
    if effective_judge_provider is None and any(
        case["weights"].get("llm_judge", 0) > 0 for case in cases
    ):
        effective_judge_provider = args.provider

    scores: list[CaseScore] = []
    for case in cases[: args.cases_limit]:
        print(f"\n[*] Running case: {case['id']} ...", flush=True)
        raw_result = run_agent(
            case["query"],
            provider=args.provider,
            model_name=args.model_name,
            today=args.today,
        )
        result = coerce_result(
            raw_result,
            query=case["query"],
            provider=args.provider,
            model_name=args.model_name,
        )
        # Override judge_provider for cases requiring LLM judging
        scores.append(
            grade_result(
                result,
                case,
                judge_provider=effective_judge_provider,
                judge_model_name=args.judge_model_name,
            )
        )
        case_score = scores[-1]
        print(
            f"  [OK] {case['id']}: {case_score.score}/{case_score.max_score}",
            flush=True,
        )
        if case_score.feedback:
            for fb in case_score.feedback:
                print(f"     [!] {fb}")

    summary = summarize_scores(scores)
    print("\n" + "=" * 60)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("=" * 60)
    threshold = args.pass_threshold
    overall = summary["overall_score"]
    if overall >= threshold:
        print(f"[PASS] PASSED -- {overall:.1f}% (threshold: {threshold}%)")
        return 0
    else:
        print(f"[FAIL] FAILED -- {overall:.1f}% (threshold: {threshold}%)")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
