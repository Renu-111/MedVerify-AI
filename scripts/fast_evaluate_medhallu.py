"""FAST PRELIMINARY 200-RECORD EVALUATION on untouched MedHallu pqa_labeled test set.

Uses a fixed random seed (42) to draw 100 paired questions (200 records: 100 Ground
Truth + 100 Hallucinated), stratified proportionally by difficulty_level (easy/medium/hard).
Evaluates BOTH zero-shot `cross-encoder/nli-deberta-v3-small` and the completed
Epoch 2 checkpoint `models/nli-deberta-v3-small-medverify/` on the EXACT SAME 200
records using identical claim extraction, SBERT evidence retrieval, and NLI rules.

Clearly labels all outputs as PRELIMINARY 200-RECORD TEST SAMPLE.
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
for p in (str(PROJECT_ROOT), str(BACKEND_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.evaluation import compute_binary_metrics, compute_group_metrics
from scripts.evaluate_finetuned_comparison import (
    FINETUNED_MODEL_DIR,
    MEDHALLU_PREPROCESSED,
    SBERT_MODEL,
    ZERO_SHOT_NLI_MODEL,
    apply_thresholds,
    load_jsonl,
    score_answer_records_with_nli,
)

FAST_OUT_DIR = PROJECT_ROOT / "reports" / "fast_evaluation"
FAST_REPORT_PATH = FAST_OUT_DIR / "fast_evaluation_report.md"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fast_eval_200")


def sample_stratified_200(rows: list[dict[str, Any]], seed: int = 42) -> list[dict[str, Any]]:
    """Sample 100 paired questions (200 records: 100 GT + 100 Hallucinated) stratified by difficulty."""
    pairs_by_id: dict[Any, dict[bool, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        pairs_by_id[r["record_id"]][bool(r["is_hallucinated"])] = r

    by_diff: dict[str, list[Any]] = defaultdict(list)
    for rid, pair in pairs_by_id.items():
        if False in pair and True in pair:
            by_diff[str(pair[False].get("difficulty_level", "unknown"))].append(rid)

    rng = random.Random(seed)
    # Match pqa_labeled difficulty proportions (274 easy / 318 medium / 408 hard -> 27 / 32 / 41 pairs = 100 pairs)
    targets = {"easy": 27, "medium": 32, "hard": 41}
    selected_ids: list[Any] = []
    for diff, count in targets.items():
        pool = sorted(by_diff.get(diff, []))
        rng.shuffle(pool)
        selected_ids.extend(pool[:count])

    sampled: list[dict[str, Any]] = []
    for rid in selected_ids:
        sampled.append(pairs_by_id[rid][False])
        sampled.append(pairs_by_id[rid][True])
    return sampled


def plot_fast_comparison(
    zs_single: dict[str, Any],
    ft_single: dict[str, Any],
    zs_tuned: dict[str, Any],
    ft_tuned: dict[str, Any],
    out_dir: Path,
) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    metrics = ["accuracy", "precision", "recall", "f1", "macro_f1"]
    x = list(range(len(metrics)))
    w = 0.2
    axes[0].bar([i - 1.5 * w for i in x], [zs_single[m] for m in metrics], width=w, label="ZS (Strict Single)", color="#94a3b8")
    axes[0].bar([i - 0.5 * w for i in x], [ft_single[m] for m in metrics], width=w, label="FT (Strict Single)", color="#60a5fa")
    axes[0].bar([i + 0.5 * w for i in x], [zs_tuned[m] for m in metrics], width=w, label="ZS (Val-Tuned Rule)", color="#f59e0b")
    axes[0].bar([i + 1.5 * w for i in x], [ft_tuned[m] for m in metrics], width=w, label="FT (Val-Tuned Rule)", color="#16a34a")
    axes[0].set_xticks(x, ["Acc", "Prec", "Rec", "Bin-F1", "Macro-F1"])
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("PRELIMINARY 200-RECORD TEST SAMPLE")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    cm = ft_tuned["confusion_matrix"]
    axes[1].imshow(cm, cmap="Blues")
    axes[1].set_xticks([0, 1], ["Grounded", "Halluc."])
    axes[1].set_yticks([0, 1], ["Grounded", "Halluc."])
    axes[1].set_title("Fine-Tuned (Val-Tuned) CM (n=200)")
    thresh = max(max(row) for row in cm) / 2.0
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, f"{cm[i][j]}", ha="center", va="center", color="white" if cm[i][j] > thresh else "black", fontsize=12, fontweight="bold")

    fig.tight_layout()
    out_path = out_dir / "fast_200_comparison.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return str(out_path)


def main() -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if not torch.cuda.is_available():
        torch.set_num_threads(min(6, os.cpu_count() or 4))

    t0 = time.time()
    FAST_OUT_DIR.mkdir(parents=True, exist_ok=True)

    pqa_labeled = [r for r in load_jsonl(MEDHALLU_PREPROCESSED) if r.get("subset") == "pqa_labeled"]
    sample_200 = sample_stratified_200(pqa_labeled, seed=42)
    logger.info(
        "Sampled %d records (GT=%d, Hal=%d, diff=%s)",
        len(sample_200),
        sum(not r["is_hallucinated"] for r in sample_200),
        sum(bool(r["is_hallucinated"]) for r in sample_200),
        dict(Counter(r["difficulty_level"] for r in sample_200)),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sbert = SentenceTransformer(SBERT_MODEL, device=device, local_files_only=True)

    # Validation-tuned configuration previously selected strictly on pqa_artificial (n=300):
    # premise_mode='top_k_combined', aggregation_mode='contradiction_only', ent_th=0.40, con_th=0.60
    # Plus original strict single-sentence baseline rule:
    # premise_mode='single_sentence', aggregation_mode='strict', ent_th=0.45, con_th=0.45
    zs_single_scores = score_answer_records_with_nli(sbert, ZERO_SHOT_NLI_MODEL, sample_200, premise_mode="single_sentence", batch_size=32, desc="ZS-200")
    ft_single_scores = score_answer_records_with_nli(sbert, str(FINETUNED_MODEL_DIR), sample_200, premise_mode="single_sentence", batch_size=32, desc="FT-200")
    zs_comb_scores = score_answer_records_with_nli(sbert, ZERO_SHOT_NLI_MODEL, sample_200, premise_mode="top_k_combined", batch_size=32, desc="ZS-200")
    ft_comb_scores = score_answer_records_with_nli(sbert, str(FINETUNED_MODEL_DIR), sample_200, premise_mode="top_k_combined", batch_size=32, desc="FT-200")

    zs_single_preds = apply_thresholds(zs_single_scores, ent_th=0.45, con_th=0.45, agg_mode="strict")
    ft_single_preds = apply_thresholds(ft_single_scores, ent_th=0.45, con_th=0.45, agg_mode="strict")
    zs_tuned_preds = apply_thresholds(zs_comb_scores, ent_th=0.40, con_th=0.60, agg_mode="contradiction_only")
    ft_tuned_preds = apply_thresholds(ft_comb_scores, ent_th=0.40, con_th=0.60, agg_mode="contradiction_only")

    y_true = [bool(r["is_hallucinated"]) for r in sample_200]
    m_zs_single = compute_binary_metrics(y_true, [p["y_pred"] for p in zs_single_preds])
    m_ft_single = compute_binary_metrics(y_true, [p["y_pred"] for p in ft_single_preds])
    m_zs_tuned = compute_binary_metrics(y_true, [p["y_pred"] for p in zs_tuned_preds])
    m_ft_tuned = compute_binary_metrics(y_true, [p["y_pred"] for p in ft_tuned_preds])

    by_diff_ft = compute_group_metrics(ft_tuned_preds, "difficulty_level", positive_only=False)
    by_cat_ft = compute_group_metrics(ft_tuned_preds, "hallucination_category", positive_only=True)

    preds_file = FAST_OUT_DIR / "fast_200_predictions.jsonl"
    with preds_file.open("w", encoding="utf-8") as fh:
        for z_s, f_s, z_t, f_t in zip(zs_single_preds, ft_single_preds, zs_tuned_preds, ft_tuned_preds):
            fh.write(
                json.dumps(
                    {
                        "record_id": f_t["record_id"],
                        "difficulty_level": f_t["difficulty_level"],
                        "hallucination_category": f_t["hallucination_category"],
                        "question": f_t["question"],
                        "candidate_answer": f_t["candidate_answer"],
                        "y_true": f_t["y_true"],
                        "zs_single_strict_pred": z_s["y_pred"],
                        "ft_single_strict_pred": f_s["y_pred"],
                        "zs_val_tuned_pred": z_t["y_pred"],
                        "ft_val_tuned_pred": f_t["y_pred"],
                        "ft_val_tuned_claims": f_t["claim_results"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    plot_path = plot_fast_comparison(m_zs_single, m_ft_single, m_zs_tuned, m_ft_tuned, FAST_OUT_DIR)

    metrics_payload = {
        "evaluation_scope": "PRELIMINARY 200-RECORD TEST SAMPLE (100 paired questions from MedHallu pqa_labeled, seed=42)",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "sample_stats": {
            "total_records": len(sample_200),
            "ground_truth_count": sum(not r["is_hallucinated"] for r in sample_200),
            "hallucinated_count": sum(bool(r["is_hallucinated"]) for r in sample_200),
            "difficulty_counts": dict(Counter(r["difficulty_level"] for r in sample_200)),
            "category_counts": dict(Counter(r["hallucination_category"] for r in sample_200)),
        },
        "zero_shot_single_strict": m_zs_single,
        "fine_tuned_single_strict": m_ft_single,
        "zero_shot_val_tuned_rule": m_zs_tuned,
        "fine_tuned_val_tuned_rule": m_ft_tuned,
        "fine_tuned_by_difficulty": by_diff_ft,
        "fine_tuned_by_category_hallucinated_only": by_cat_ft,
        "plot_path": plot_path,
        "predictions_file": str(preds_file),
    }
    (FAST_OUT_DIR / "fast_200_metrics.json").write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# MedVerify AI — PRELIMINARY 200-RECORD TEST SAMPLE Evaluation Report",
        "",
        "> [!WARNING]",
        "> **PRELIMINARY 200-RECORD TEST SAMPLE**: These metrics are computed on a stratified 200-record sample (100 paired questions, `seed=42`) from the untouched `MedHallu pqa_labeled` test set, not the full 2,000-record test set. They do not establish clinical correctness.",
        "",
        f"Generated: `{metrics_payload['evaluated_at']}` | Elapsed: `{metrics_payload['elapsed_seconds']}s`",
        "",
        "## 1. Models & Validation Reference (Untouched Checkpoint from Epoch 2)",
        "- **Zero-Shot Model**: `cross-encoder/nli-deberta-v3-small`",
        "- **Fine-Tuned Model**: `models/nli-deberta-v3-small-medverify` (`best_epoch=2`, `val_acc=0.8333`, `val_macro_f1=0.8326` on `datasets/nli_finetune/val.jsonl`, n=450; vs zero-shot `val_acc=0.4022`, `val_macro_f1=0.3318`).",
        "- **Validation-Tuned Decision Rule** (selected strictly on `pqa_artificial` `val_answer_level.jsonl`, n=300): `premise_mode=top_k_combined`, `aggregation=contradiction_only`, `entailment_th=0.40`, `contradiction_th=0.60` (val acc=`0.7433`, val macro-F1=`0.7425`).",
        "",
        "## 2. PRELIMINARY 200-RECORD TEST SAMPLE Comparison (`MedHallu pqa_labeled`, n=200)",
        "",
        "| Model & Rule | Accuracy | Precision | Recall | Binary F1 | Macro-F1 | Grounded F1 | Halluc. F1 | TN | FP | FN | TP |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for title, m in (
        ("Zero-Shot (Single-Sentence Strict)", m_zs_single),
        ("Fine-Tuned (Single-Sentence Strict)", m_ft_single),
        ("Zero-Shot (Val-Tuned Rule)", m_zs_tuned),
        ("Fine-Tuned (Val-Tuned Rule)", m_ft_tuned),
    ):
        lines.append(
            f"| **{title}** | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['macro_f1']:.4f} | {m['per_class']['grounded']['f1']:.4f} | {m['per_class']['hallucinated']['f1']:.4f} | {m['tn']} | {m['fp']} | {m['fn']} | {m['tp']} |"
        )

    lines.extend([
        "",
        "## 3. Fine-Tuned (Val-Tuned Rule) Breakdown by Difficulty (n=200)",
        "",
        "| Difficulty | Count | Accuracy | Precision | Recall | Binary F1 | Macro-F1 | CM `[[TN, FP], [FN, TP]]` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for diff in ("easy", "medium", "hard"):
        if diff in by_diff_ft:
            d = by_diff_ft[diff]
            lines.append(f"| **{diff.capitalize()}** | {d['count']} | {d['accuracy']:.4f} | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | {d['macro_f1']:.4f} | `{d['confusion_matrix']}` |")

    lines.extend([
        "",
        "## 4. Fine-Tuned Hallucination Recall by Category (Hallucinated Answers in n=200 Sample)",
        "",
        "| Category | Hallucinated Count | Detected (`TP`) | Missed (`FN`) | Recall |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for cat, c_m in by_cat_ft.items():
        lines.append(f"| {cat} | {c_m['count']} | {c_m['tp']} | {c_m['fn']} | {c_m['recall']:.4f} |")

    lines.extend([
        "",
        "## 5. Artifacts",
        f"- Predictions: `{preds_file}`",
        f"- Metrics JSON: `{FAST_OUT_DIR / 'fast_200_metrics.json'}`",
        f"- Chart: `{plot_path}`",
    ])
    FAST_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Fast preliminary 200-record evaluation done in %.2fs!", metrics_payload["elapsed_seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
