"""Run the shared evidence-verification & comparison pipeline for GPT vs. Gemini."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
for p in (str(PROJECT_ROOT), str(BACKEND_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from backend.llm_providers import load_backend_env
from backend.evaluation.llm_comparison import verify_and_compare_llm_answers

load_backend_env()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify and compare saved GPT and Gemini benchmark answers.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "llm_comparison" / "medical_questions.json",
    )
    parser.add_argument(
        "--responses",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "llm_comparison" / "raw_responses.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "llm_comparison",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metrics = verify_and_compare_llm_answers(
        questions_path=args.questions,
        responses_path=args.responses,
        out_dir=args.out_dir,
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
