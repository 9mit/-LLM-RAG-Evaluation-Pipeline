"""CLI entry point for the local-first LLM / RAG Evaluation Pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from src.loader import load_data
from src.metrics import (
    DEFAULT_NLI_MODEL,
    DEFAULT_RELEVANCE_MODEL,
    LEGACY_NLI_MODEL,
    LEGACY_RELEVANCE_MODEL,
    LLMEvaluator,
)

# Default threshold — kept consistent with dashboard.py and README (0.7)
DEFAULT_THRESHOLD = 0.7

_PRESET_MODELS: dict[str, tuple[str, str]] = {
    "modern": (DEFAULT_RELEVANCE_MODEL, DEFAULT_NLI_MODEL),
    "legacy": (LEGACY_RELEVANCE_MODEL, LEGACY_NLI_MODEL),
}


def _configure_utf8_streams() -> None:
    """Ensure stdout/stderr handle Unicode (e.g. INR symbol, curly quotes) on Windows."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the evaluation runner."""
    parser = argparse.ArgumentParser(
        description="Evaluate RAG chatbot responses locally for relevance and hallucinations.",
    )
    parser.add_argument(
        "--chat",
        default="data/chat_history.json",
        help="Path to the chat history JSON file (default: data/chat_history.json).",
    )
    parser.add_argument(
        "--context",
        default="data/context_data.json",
        help="Path to the retrieved context JSON file (default: data/context_data.json).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Minimum faithfulness score to pass (0.0-1.0, default: {DEFAULT_THRESHOLD}).",
    )
    parser.add_argument(
        "--all-turns",
        action="store_true",
        help="Evaluate every User->AI turn pair instead of only the matched target turn.",
    )
    parser.add_argument(
        "--preset",
        choices=tuple(_PRESET_MODELS),
        default="modern",
        help="Local NLP model preset: modern (BGE-Small + DeBERTa-v3) or legacy (MiniLM + DistilRoBERTa).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device override (e.g. 'cpu' or 'cuda'). Auto-detected by default.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Print structured evaluation results as JSON.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 2 if any evaluated case fails the faithfulness threshold.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run batch evaluation over loaded test cases and return an exit status."""
    _configure_utf8_streams()
    args = parse_args(argv)

    if not 0.0 <= args.threshold <= 1.0:
        print(f"Error: --threshold must be between 0.0 and 1.0 (got {args.threshold}).", file=sys.stderr)
        return 1

    dataset, logs = load_data(args.chat, args.context, include_all_turns=args.all_turns)

    if not args.json_output:
        print("--- Starting LLM / RAG Evaluation Pipeline (CLI) ---")
        print(f"Loading data from {args.chat} and {args.context}...")
        for log in logs:
            print(f"  [LOG] {log}")

    if not dataset:
        if args.json_output:
            print(json.dumps({"error": "No evaluable data found", "logs": logs}, indent=2))
        else:
            print("Error: No evaluable data found.", file=sys.stderr)
        return 1

    rel_model, nli_model = _PRESET_MODELS[args.preset]
    evaluator = LLMEvaluator(
        device=args.device,
        relevance_model=rel_model,
        nli_model=nli_model,
    )

    if not args.json_output:
        print(
            f"Models ({args.preset}): {rel_model} + {nli_model} on {evaluator.device}\n"
            f"Evaluating {len(dataset)} test case(s) (threshold={args.threshold:.2f})...\n"
        )

    any_failed = False
    json_cases: list[dict[str, Any]] = []

    for i, data in enumerate(dataset):
        result = evaluator.evaluate(
            data["query"],
            data["response"],
            data["context"],
            chunks=data.get("chunks"),
        )
        passed = result["faithfulness"] >= args.threshold
        if not passed:
            any_failed = True

        if args.json_output:
            json_cases.append(
                {
                    "case": i + 1,
                    "turn": data.get("turn"),
                    "query": data["query"],
                    "response": data["response"],
                    "passed": passed,
                    "threshold": args.threshold,
                    **result,
                }
            )
            continue

        turn_label = f" (Turn {data['turn']})" if data.get("turn") is not None else ""
        print(f"--- Case {i + 1}{turn_label} ---")
        print(f"Query:             {data['query']}")
        print(f"Answer Relevance:  {result['answer_relevance']:.4f}")
        print(f"Context Relevance: {result['context_relevance']:.4f}")
        print(f"Faithfulness:      {result['faithfulness']:.4f}")
        print(
            f"Claims Supported:  {result['supported_claims']}/{result['total_claims']} "
            f"(Contradicted: {result['contradicted_claims']}, Unsupported: {result['unsupported_claims']})"
        )
        print(f"Latency:           {result['latency_ms']:.1f} ms")
        print(f"Status:            {'PASS' if passed else 'FAIL (Hallucination Detected)'}")
        if data.get("evaluation_note"):
            print(f"Note:              {data['evaluation_note']}")
        for idx, claim in enumerate(result["claims"], start=1):
            print(
                f"  [{idx}] {claim['status']:12s} ({claim['support_score']:.3f}) | "
                f"{claim['claim']}"
            )
        print("-" * 40)

    if args.json_output:
        payload = {
            "preset": args.preset,
            "models": {"embedding": rel_model, "nli": nli_model},
            "threshold": args.threshold,
            "logs": logs,
            "cases": json_cases,
            "all_passed": not any_failed,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))

    if args.strict and any_failed:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
