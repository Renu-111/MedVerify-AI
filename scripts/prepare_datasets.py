"""Prepare evaluation-ready dataset copies in datasets/processed/.

Reads original downloaded datasets from `datasets/` without modifying them and
normalizes records into standardized JSONL evaluation files for MedVerify AI
benchmarking (MedHallu, PubMedQA, MedQA). Never leaks ground-truth answers into
live medical evidence retrieval.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_from_disk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_ROOT = PROJECT_ROOT / "datasets"
PROCESSED_ROOT = DATASETS_ROOT / "processed"


def _iter_hf_records(path: Path):
    obj = load_from_disk(str(path))
    if isinstance(obj, DatasetDict):
        for split_name, split_ds in obj.items():
            for idx, row in enumerate(split_ds):
                yield split_name, idx, row
    elif isinstance(obj, Dataset):
        for idx, row in enumerate(obj):
            yield "default", idx, row


def _pick(row: dict[str, Any], *keys: str, default: Any = "") -> Any:
    lower_map = {k.lower(): k for k in row}
    for candidate in keys:
        if candidate in row:
            return row[candidate]
        if candidate.lower() in lower_map:
            return row[lower_map[candidate.lower()]]
    return default


def prepare_medhallu() -> dict[str, Any]:
    out_file = PROCESSED_ROOT / "medhallu_eval.jsonl"
    written = 0
    subsets_used = []
    with out_file.open("w", encoding="utf-8") as fh:
        for subset in ("pqa_labeled", "pqa_artificial"):
            src = DATASETS_ROOT / "medhallu" / subset
            if not src.exists() or not any(src.iterdir()):
                continue
            subsets_used.append(subset)
            for split_name, idx, row in _iter_hf_records(src):
                question = _pick(row, "Question", "question")
                knowledge = _pick(row, "Knowledge", "knowledge", "context")
                ground_truth = _pick(row, "Ground Truth", "Ground_Truth", "ground_truth", "answer")
                hallucinated = _pick(row, "Hallucinated Answer", "Hallucinated_Answer", "hallucinated_answer")
                difficulty = _pick(row, "Difficulty Level", "Difficulty_Level", "difficulty_level")
                category = _pick(row, "Category of Hallucination", "category_of_hallucination")

                base_meta = {
                    "source": "medhallu",
                    "subset": subset,
                    "split": split_name,
                    "source_index": idx,
                    "difficulty_level": difficulty,
                    "hallucination_category": category,
                    "question": question,
                    "reference_knowledge": knowledge,
                }
                if ground_truth:
                    fh.write(
                        json.dumps(
                            {
                                **base_meta,
                                "candidate_answer": ground_truth,
                                "is_hallucinated": False,
                                "expected_claim_label": "SUPPORTED",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    written += 1
                if hallucinated:
                    fh.write(
                        json.dumps(
                            {
                                **base_meta,
                                "candidate_answer": hallucinated,
                                "is_hallucinated": True,
                                "expected_claim_label": "CONTRADICTED_OR_UNSUPPORTED",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    written += 1

    return {"file": str(out_file), "subsets": subsets_used, "records_written": written}


def prepare_pubmedqa() -> dict[str, Any]:
    out_file = PROCESSED_ROOT / "pubmedqa_eval.jsonl"
    written = 0
    gh_file = DATASETS_ROOT / "pubmedqa" / "github_official" / "ori_pqal.json"
    if gh_file.exists():
        raw = json.loads(gh_file.read_text(encoding="utf-8"))
        with out_file.open("w", encoding="utf-8") as fh:
            for pmid, item in raw.items():
                fh.write(
                    json.dumps(
                        {
                            "source": "pubmedqa",
                            "subset": "pqa_labeled",
                            "pmid": pmid,
                            "question": item.get("QUESTION", ""),
                            "contexts": item.get("CONTEXTS", []),
                            "long_answer": item.get("LONG_ANSWER", ""),
                            "final_decision": item.get("final_decision", ""),
                            "year": item.get("YEAR", ""),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1
    return {"file": str(out_file), "records_written": written}


def prepare_medqa() -> dict[str, Any]:
    out_file = PROCESSED_ROOT / "medqa_eval.jsonl"
    written = 0
    src = DATASETS_ROOT / "medqa" / "medqa_usmle"
    if src.exists() and any(src.iterdir()):
        with out_file.open("w", encoding="utf-8") as fh:
            for split_name, idx, row in _iter_hf_records(src):
                fh.write(
                    json.dumps(
                        {
                            "source": "medqa",
                            "split": split_name,
                            "source_index": idx,
                            "question": _pick(row, "question", "Question"),
                            "options": _pick(row, "options", "choices", default={}),
                            "answer": _pick(row, "answer", "answer_idx"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1
    return {"file": str(out_file), "records_written": written}


def main() -> int:
    PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "medhallu": prepare_medhallu(),
        "pubmedqa": prepare_pubmedqa(),
        "medqa": prepare_medqa(),
    }
    (PROCESSED_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
