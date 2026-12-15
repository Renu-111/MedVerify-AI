"""CLI script to build the leakage-free 3-class medical NLI dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
for p in (str(PROJECT_ROOT), str(BACKEND_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.evaluation.nli_dataset import build_nli_splits


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leakage-free 3-class medical NLI train/val splits.")
    parser.add_argument("--max-per-class-train", type=int, default=650)
    parser.add_argument("--max-per-class-val", type=int, default=150)
    parser.add_argument("--val-answer-pairs", type=int, default=150)
    args = parser.parse_args()

    summary = build_nli_splits(
        medhallu_preprocessed_path=PROJECT_ROOT / "datasets" / "preprocessed" / "medhallu_preprocessed.jsonl",
        pubmedqa_unlabeled_dir=PROJECT_ROOT / "datasets" / "pubmedqa" / "pqa_unlabeled",
        out_dir=PROJECT_ROOT / "datasets" / "nli_finetune",
        max_per_class_train=args.max_per_class_train,
        max_per_class_val=args.max_per_class_val,
        val_answer_pairs=args.val_answer_pairs,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
