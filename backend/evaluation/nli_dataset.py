"""Leakage-free 3-class medical NLI dataset construction utilities.

Constructs verified `(premise, hypothesis, label)` pairs strictly from:
- `MedHallu pqa_artificial` (single-claim Ground Truth -> ENTAILMENT;
  single-claim polarity-flipped Hallucinated Answer -> CONTRADICTION)
- `PubMedQA pqa_unlabeled` (full abstract context -> single-sentence long_answer = ENTAILMENT;
  BACKGROUND/METHODS-only context without RESULTS -> long_answer = NEUTRAL;
  cross-abstract hard negatives -> NEUTRAL)

Strictly excludes every question appearing in `MedHallu pqa_labeled` (untouched test set)
and `PubMedQA pqa_labeled`, and splits `train` vs `val` by source question/pubid.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any


if __package__ and __package__.startswith("backend."):
    from ..preprocessing.normalizer import normalize_medical_text, segment_sentences
else:
    from preprocessing.normalizer import normalize_medical_text, segment_sentences

NLI_LABEL2ID = {"contradiction": 0, "entailment": 1, "neutral": 2}
NLI_ID2LABEL = {0: "contradiction", 1: "entailment", 2: "neutral"}

NEGATION_WORDS = {
    "no",
    "not",
    "never",
    "without",
    "none",
    "neither",
    "nor",
    "cannot",
    "unable",
    "failed",
    "fail",
    "lack",
    "lacks",
    "absence",
    "absent",
}

ANTONYM_PAIRS = (
    ("increase", "decrease"),
    ("increases", "decreases"),
    ("increased", "decreased"),
    ("higher", "lower"),
    ("more", "less"),
    ("common", "uncommon"),
    ("effective", "ineffective"),
    ("dependent", "independent"),
    ("significant", "insignificant"),
    ("positive", "negative"),
    ("improve", "worsen"),
    ("improves", "worsens"),
    ("associated", "unrelated"),
    ("beneficial", "harmful"),
    ("safe", "unsafe"),
    ("reduces", "increases"),
    ("reduce", "increase"),
)


def _norm_q(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def has_explicit_polarity_flip(gt_text: str, hal_text: str) -> bool:
    """Return True if a single-claim pair exhibits an explicit negation or antonym flip."""
    gt_words = set(re.findall(r"[a-z]+", gt_text.lower()))
    hal_words = set(re.findall(r"[a-z]+", hal_text.lower()))
    if (gt_words & NEGATION_WORDS) ^ (hal_words & NEGATION_WORDS):
        return True
    return any(
        (a in gt_words and b in hal_words) or (b in gt_words and a in hal_words)
        for a, b in ANTONYM_PAIRS
    )


def _stable_group_bucket(group_id: str, val_ratio: float = 0.15) -> str:
    digest = hashlib.sha256(group_id.encode("utf-8")).hexdigest()
    score = int(digest[:8], 16) / float(0xFFFFFFFF)
    return "val" if score < val_ratio else "train"


def build_nli_splits(
    medhallu_preprocessed_path: Path,
    pubmedqa_unlabeled_dir: Path,
    out_dir: Path,
    max_per_class_train: int = 800,
    max_per_class_val: int = 150,
    val_answer_pairs: int = 150,
    seed: int = 42,
) -> dict[str, Any]:
    """Build balanced train/val NLI pairs and answer-level val records with zero test leakage."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load MedHallu and collect test-set exclusion keys from pqa_labeled
    test_questions: set[str] = set()
    art_pairs: dict[Any, dict[bool, dict[str, Any]]] = {}
    with medhallu_preprocessed_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("subset") == "pqa_labeled":
                test_questions.add(_norm_q(row.get("question", "")))
            elif row.get("subset") == "pqa_artificial":
                art_pairs.setdefault(row.get("record_id"), {})[bool(row.get("is_hallucinated"))] = row

    entail_pool: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    contra_pool: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    neutral_pool: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    val_answer_records: list[dict[str, Any]] = []

    # 2. Construct ENTAILMENT & CONTRADICTION pairs from MedHallu pqa_artificial
    #    and reserve a group-disjoint answer-level validation slice from pqa_artificial
    for rid, pair in art_pairs.items():
        if False not in pair or True not in pair:
            continue
        gt_row, hal_row = pair[False], pair[True]
        q_norm = _norm_q(gt_row.get("question", ""))
        if not q_norm or q_norm in test_questions:
            continue

        group_key = f"mh:{q_norm}"
        split = _stable_group_bucket(group_key, val_ratio=0.15)

        if split == "val" and len(val_answer_records) < val_answer_pairs * 2:
            val_answer_records.append(gt_row)
            val_answer_records.append(hal_row)

        premise = " ".join(gt_row.get("evidence_passages") or []).strip()
        if not premise or len(premise.split()) < 20:
            continue

        gt_claims = gt_row.get("claims") or []
        hal_claims = hal_row.get("claims") or []

        # Single-claim Ground Truth -> ENTAILMENT
        if len(gt_claims) == 1:
            entail_pool[split].append(
                {
                    "source": "medhallu_pqa_artificial",
                    "group_id": group_key,
                    "record_id": rid,
                    "premise": premise,
                    "hypothesis": gt_claims[0],
                    "label": NLI_LABEL2ID["entailment"],
                    "label_name": "entailment",
                    "rule": "single_claim_ground_truth",
                }
            )

        # Single-claim Hallucinated Answer with explicit negation/antonym flip -> CONTRADICTION
        if len(gt_claims) == 1 and len(hal_claims) == 1 and has_explicit_polarity_flip(gt_claims[0], hal_claims[0]):
            contra_pool[split].append(
                {
                    "source": "medhallu_pqa_artificial",
                    "group_id": group_key,
                    "record_id": rid,
                    "premise": premise,
                    "hypothesis": hal_claims[0],
                    "label": NLI_LABEL2ID["contradiction"],
                    "label_name": "contradiction",
                    "rule": "single_claim_explicit_polarity_flip",
                    "category": hal_row.get("hallucination_category"),
                }
            )

    # 3. Construct additional ENTAILMENT & non-fabricated NEUTRAL pairs from PubMedQA pqa_unlabeled
    from datasets import load_from_disk  # lazy: Hugging Face library, only needed for dataset building

    pq_u = load_from_disk(str(pubmedqa_unlabeled_dir))["train"]
    pqu_entail_candidates: list[dict[str, Any]] = []

    for idx in range(min(15000, len(pq_u))):
        row = pq_u[idx]
        q_norm = _norm_q(row.get("question", ""))
        if not q_norm or q_norm in test_questions:
            continue

        pubid = str(row.get("pubid", idx))
        group_key = f"pq:{q_norm}"
        split = _stable_group_bucket(group_key, val_ratio=0.15)

        long_ans = normalize_medical_text(row.get("long_answer", ""))
        ans_sents = segment_sentences(long_ans, min_words=4)
        if len(ans_sents) != 1:
            continue

        ctx_dict = row.get("context") or {}
        contexts = ctx_dict.get("contexts") or []
        labels = [str(x).upper() for x in (ctx_dict.get("labels") or [])]
        if len(contexts) != len(labels) or not contexts:
            continue

        full_premise = normalize_medical_text(" ".join(contexts))
        bg_methods = [
            normalize_medical_text(c)
            for c, lbl in zip(contexts, labels)
            if lbl in {"BACKGROUND", "OBJECTIVE", "OBJECTIVES", "PURPOSE", "METHODS", "METHOD", "DESIGN", "SETTING"}
        ]
        has_results = any("RESULT" in lbl for lbl in labels)

        # Insufficient premise (background/methods without results) -> NEUTRAL
        if has_results and bg_methods:
            partial_premise = " ".join(bg_methods).strip()
            if len(partial_premise.split()) >= 20:
                neutral_pool[split].append(
                    {
                        "source": "pubmedqa_pqa_unlabeled",
                        "group_id": group_key,
                        "record_id": pubid,
                        "premise": partial_premise,
                        "hypothesis": ans_sents[0],
                        "label": NLI_LABEL2ID["neutral"],
                        "label_name": "neutral",
                        "rule": "background_methods_without_results",
                    }
                )

        if has_results and len(full_premise.split()) >= 25:
            item = {
                "source": "pubmedqa_pqa_unlabeled",
                "group_id": group_key,
                "record_id": pubid,
                "premise": full_premise,
                "hypothesis": ans_sents[0],
                "label": NLI_LABEL2ID["entailment"],
                "label_name": "entailment",
                "rule": "full_abstract_to_single_conclusion",
            }
            pqu_entail_candidates.append(item)
            if len(entail_pool[split]) < (max_per_class_train if split == "train" else max_per_class_val) * 2:
                entail_pool[split].append(item)

    # Add cross-abstract NEUTRAL pairs (unrelated paper premise from same split)
    for split in ("train", "val"):
        split_items = [x for x in pqu_entail_candidates if _stable_group_bucket(x["group_id"], 0.15) == split]
        if len(split_items) >= 20:
            shifted = split_items[1:] + split_items[:1]
            for a, b in zip(split_items[:300], shifted[:300]):
                if a["group_id"] != b["group_id"]:
                    neutral_pool[split].append(
                        {
                            "source": "pubmedqa_pqa_unlabeled",
                            "group_id": a["group_id"],
                            "record_id": f"{a['record_id']}_x_{b['record_id']}",
                            "premise": b["premise"],
                            "hypothesis": a["hypothesis"],
                            "label": NLI_LABEL2ID["neutral"],
                            "label_name": "neutral",
                            "rule": "cross_abstract_unrelated_evidence",
                        }
                    )

    # 4. Balance classes 1:1:1 cleanly in train and val
    final_splits: dict[str, list[dict[str, Any]]] = {}
    split_stats: dict[str, Any] = {}
    for split, cap in (("train", max_per_class_train), ("val", max_per_class_val)):
        e_list = list(entail_pool[split])
        c_list = list(contra_pool[split])
        n_list = list(neutral_pool[split])
        rng.shuffle(e_list)
        rng.shuffle(c_list)
        rng.shuffle(n_list)

        n_bal = min(cap, len(e_list), len(c_list), len(n_list))
        combined = e_list[:n_bal] + c_list[:n_bal] + n_list[:n_bal]
        rng.shuffle(combined)
        final_splits[split] = combined
        split_stats[split] = {
            "total": len(combined),
            "per_class": n_bal,
            "available_before_balancing": {
                "entailment": len(e_list),
                "contradiction": len(c_list),
                "neutral": len(n_list),
            },
        }

    # Verify zero group overlap across train, val, and untouched test
    train_groups = {r["group_id"] for r in final_splits["train"]}
    val_groups = {r["group_id"] for r in final_splits["val"]}
    val_ans_groups = {f"mh:{_norm_q(r['question'])}" for r in val_answer_records}
    test_groups = {f"mh:{q}" for q in test_questions}

    # If any cross-abstract neutral pair happens to share group_id with val, filter strictly
    overlap_tv = train_groups & val_groups
    if overlap_tv:
        final_splits["train"] = [r for r in final_splits["train"] if r["group_id"] not in overlap_tv]
        train_groups = {r["group_id"] for r in final_splits["train"]}

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    val_ans_path = out_dir / "val_answer_level.jsonl"

    for path, rows in ((train_path, final_splits["train"]), (val_path, final_splits["val"]), (val_ans_path, val_answer_records)):
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "label2id": NLI_LABEL2ID,
        "id2label": NLI_ID2LABEL,
        "splits": split_stats,
        "val_answer_level_records": len(val_answer_records),
        "leakage_checks": {
            "train_val_group_overlap": len(train_groups & val_groups),
            "train_test_question_overlap": len(train_groups & test_groups),
            "val_test_question_overlap": len(val_groups & test_groups),
            "val_answer_test_question_overlap": len(val_ans_groups & test_groups),
        },
        "files": {
            "train": str(train_path),
            "val": str(val_path),
            "val_answer_level": str(val_ans_path),
        },
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
