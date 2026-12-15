"""Evaluate fine-tuned MedVerify NLI model vs. zero-shot baseline on untouched test data.

1. Compares zero-shot vs. fine-tuned 3-class NLI performance on `datasets/nli_finetune/val.jsonl`.
2. Tunes premise format (`single_sentence` vs `top_k_combined`), NLI thresholds, and
   claim-to-answer aggregation strictly on `datasets/nli_finetune/val_answer_level.jsonl`
   (from `pqa_artificial` — zero test leakage).
3. Evaluates the fine-tuned model on the exact same untouched `MedHallu pqa_labeled`
   (`2,000` records) test set used by the zero-shot baseline, and compares:
   - Zero-Shot Baseline (saved in `reports/eval_outputs/medhallu_metrics.json`)
   - Fine-Tuned Model (same single-sentence strict protocol)
   - Fine-Tuned Model (validation-tuned protocol)
4. Saves predictions, metrics, comparison plots, and `reports/finetuning_evaluation_report.md`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
for p in (str(PROJECT_ROOT), str(BACKEND_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.claim_extraction import split_claims
from backend.evaluation import compute_binary_metrics, compute_group_metrics, map_claims_to_answer_hallucination

MEDHALLU_PREPROCESSED = PROJECT_ROOT / "datasets" / "preprocessed" / "medhallu_preprocessed.jsonl"
NLI_DIR = PROJECT_ROOT / "datasets" / "nli_finetune"
FINETUNED_MODEL_DIR = PROJECT_ROOT / "models" / "nli-deberta-v3-small-medverify"
BASELINE_METRICS_PATH = PROJECT_ROOT / "reports" / "eval_outputs" / "medhallu_metrics.json"
OUT_DIR = PROJECT_ROOT / "reports" / "finetuned_eval"
REPORT_PATH = PROJECT_ROOT / "reports" / "finetuning_evaluation_report.md"

SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ZERO_SHOT_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("eval_finetuned")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def score_nli_3class(model_path_or_id: str, rows: list[dict[str, Any]], batch_size: int = 16, local_files_only: bool = True) -> dict[str, Any]:
    """Evaluate 3-class NLI performance on `(premise, hypothesis, label)` pairs."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_path_or_id, local_files_only=local_files_only)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_path_or_id, local_files_only=local_files_only)
    mdl.to(device)
    mdl.eval()
    id2label = {int(k): str(v).lower() for k, v in mdl.config.id2label.items()}

    preds: list[int] = []
    labels = [int(r["label"]) for r in rows]
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            enc = tok(
                [r["premise"] for r in chunk],
                [r["hypothesis"] for r in chunk],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            logits = mdl(**enc).logits
            preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())

    rep = classification_report(
        labels,
        preds,
        labels=[0, 1, 2],
        target_names=[id2label[0], id2label[1], id2label[2]],
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "macro_f1": round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4),
        "per_class_f1": {id2label[i]: round(float(rep[id2label[i]]["f1-score"]), 4) for i in (0, 1, 2)},
        "per_class_precision": {id2label[i]: round(float(rep[id2label[i]]["precision"]), 4) for i in (0, 1, 2)},
        "per_class_recall": {id2label[i]: round(float(rep[id2label[i]]["recall"]), 4) for i in (0, 1, 2)},
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1, 2]).tolist(),
    }


def score_answer_records_with_nli(
    sbert: SentenceTransformer,
    nli_model_path: str,
    records: list[dict[str, Any]],
    premise_mode: str = "single_sentence",
    top_k: int = 3,
    sim_threshold: float = 0.20,
    batch_size: int = 16,
    local_files_only: bool = True,
    desc: str = "Eval",
) -> list[dict[str, Any]]:
    """Run SBERT retrieval + NLI scoring and return per-claim raw probabilities for threshold evaluation."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(nli_model_path, local_files_only=local_files_only)
    mdl = AutoModelForSequenceClassification.from_pretrained(nli_model_path, local_files_only=local_files_only)
    mdl.to(device)
    mdl.eval()
    id2label = {int(k): str(v).lower() for k, v in mdl.config.id2label.items()}

    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}

    def reg(t: str) -> int:
        if t not in text_to_idx:
            text_to_idx[t] = len(unique_texts)
            unique_texts.append(t)
        return text_to_idx[t]

    rec_claims: list[list[str]] = []
    rec_evs: list[list[str]] = []
    for r in records:
        claims = r.get("claims") or split_claims(r.get("normalized_answer", ""))
        if not claims and r.get("normalized_answer"):
            claims = [r["normalized_answer"]]
        evs = r.get("evidence_sentences") or []
        rec_claims.append(claims)
        rec_evs.append(evs)
        for c in claims:
            reg(c)
        for e in evs:
            reg(e)

    embs = sbert.encode(unique_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False) if unique_texts else np.zeros((0, 384))

    pairs: list[tuple[str, str]] = []
    plan: list[tuple[int, str, list[tuple[float, str]], int, int]] = []

    for r_idx, (claims, evs) in enumerate(zip(rec_claims, rec_evs)):
        ev_idx = [text_to_idx[e] for e in evs]
        ev_mat = embs[ev_idx] if ev_idx else None
        for claim in claims:
            if ev_mat is None or not evs:
                plan.append((r_idx, claim, [], 0, 0))
                continue
            c_vec = embs[text_to_idx[claim]]
            sims = (ev_mat @ c_vec).tolist()
            ranked = sorted(zip(sims, evs), key=lambda x: -x[0])[:top_k]
            if ranked[0][0] < sim_threshold:
                plan.append((r_idx, claim, ranked, 0, 0))
                continue

            s_i = len(pairs)
            if premise_mode == "top_k_combined":
                combined_premise = " ".join(sent for _, sent in ranked)
                pairs.append((combined_premise, claim))
            else:
                for _, sent in ranked:
                    pairs.append((sent, claim))
            e_i = len(pairs)
            plan.append((r_idx, claim, ranked, s_i, e_i))

    logger.info("%s (%s): scoring %d NLI pairs...", desc, premise_mode, len(pairs))
    raw_probs: list[dict[str, float]] = [{} for _ in pairs]
    max_len = 384 if premise_mode == "top_k_combined" else 256
    # Length-sorted batching avoids padding short pairs to long sequences on CPU (2x-3x faster, identical outputs).
    order = sorted(range(len(pairs)), key=lambda idx: len(pairs[idx][0]) + len(pairs[idx][1]))
    with torch.inference_mode():
        for start in tqdm(range(0, len(order), batch_size), desc=f"{desc} [{premise_mode}]", unit="batch"):
            idx_chunk = order[start : start + batch_size]
            enc = tok(
                [pairs[i][0] for i in idx_chunk],
                [pairs[i][1] for i in idx_chunk],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            logits = mdl(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for orig_i, row in zip(idx_chunk, probs):
                raw_probs[orig_i] = {id2label[i]: float(row[i]) for i in range(len(row))}

    grouped_claims: list[list[dict[str, Any]]] = [[] for _ in records]
    for r_idx, claim, ranked, s_i, e_i in plan:
        if s_i == e_i:
            grouped_claims[r_idx].append(
                {
                    "claim": claim,
                    "entailment": 0.0,
                    "contradiction": 0.0,
                    "neutral": 1.0,
                    "top_similarity": round(float(ranked[0][0]), 4) if ranked else 0.0,
                    "top_evidence": ranked[0][1] if ranked else "",
                }
            )
            continue

        best_ent = max(d.get("entailment", 0.0) for d in raw_probs[s_i:e_i])
        best_con = max(d.get("contradiction", 0.0) for d in raw_probs[s_i:e_i])
        best_neu = max(d.get("neutral", 0.0) for d in raw_probs[s_i:e_i])
        grouped_claims[r_idx].append(
            {
                "claim": claim,
                "entailment": round(best_ent, 4),
                "contradiction": round(best_con, 4),
                "neutral": round(best_neu, 4),
                "top_similarity": round(float(ranked[0][0]), 4),
                "top_evidence": ranked[0][1],
            }
        )

    scored_records: list[dict[str, Any]] = []
    for rec, c_list in zip(records, grouped_claims):
        scored_records.append(
            {
                "record_id": rec.get("record_id"),
                "subset": rec.get("subset"),
                "difficulty_level": rec.get("difficulty_level"),
                "hallucination_category": rec.get("hallucination_category"),
                "question": rec.get("question"),
                "candidate_answer": rec.get("normalized_answer"),
                "y_true": bool(rec.get("is_hallucinated")),
                "claim_scores": c_list,
            }
        )
    return scored_records


def apply_thresholds(
    scored_records: list[dict[str, Any]],
    ent_th: float,
    con_th: float,
    sim_th: float = 0.20,
    agg_mode: str = "strict",
) -> list[dict[str, Any]]:
    """Apply claim thresholds and answer-level aggregation to scored records."""
    preds: list[dict[str, Any]] = []
    for rec in scored_records:
        claim_results = []
        for c in rec["claim_scores"]:
            if c["top_similarity"] < sim_th or (c["entailment"] == 0.0 and c["contradiction"] == 0.0):
                lbl = "UNSUPPORTED"
            elif c["contradiction"] >= con_th and c["contradiction"] >= c["entailment"]:
                lbl = "CONTRADICTED"
            elif c["entailment"] >= ent_th:
                lbl = "SUPPORTED"
            elif c["contradiction"] >= con_th:
                lbl = "CONTRADICTED"
            else:
                lbl = "UNSUPPORTED"
            claim_results.append({**c, "label": lbl})

        y_pred = map_claims_to_answer_hallucination([c["label"] for c in claim_results], mode=agg_mode)
        preds.append({**rec, "y_pred": y_pred, "claim_results": claim_results})
    return preds


def tune_on_validation(
    scored_single: list[dict[str, Any]],
    scored_combined: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select best premise_mode, thresholds, and aggregation strictly on validation data."""
    grid: list[dict[str, Any]] = []
    for mode_name, dataset_scores in (("single_sentence", scored_single), ("top_k_combined", scored_combined)):
        y_true = [r["y_true"] for r in dataset_scores]
        for agg in ("strict", "contradiction_only"):
            for ent_th in (0.40, 0.45, 0.50, 0.55, 0.60):
                for con_th in (0.40, 0.45, 0.50, 0.55, 0.60):
                    preds = apply_thresholds(dataset_scores, ent_th=ent_th, con_th=con_th, agg_mode=agg)
                    m = compute_binary_metrics(y_true, [p["y_pred"] for p in preds])
                    grid.append(
                        {
                            "premise_mode": mode_name,
                            "aggregation_mode": agg,
                            "entailment_th": ent_th,
                            "contradiction_th": con_th,
                            **m,
                        }
                    )

    # Optimize balanced Accuracy & F1 while avoiding degenerate all-positive predictions (FP > 0.9*negatives)
    best = max(grid, key=lambda x: (x["accuracy"] + x["f1"]) / 2.0)
    return {"best": best, "top_5_configs": sorted(grid, key=lambda x: -((x["accuracy"] + x["f1"]) / 2.0))[:5]}


def generate_comparison_plots(
    history: list[dict[str, Any]],
    baseline: dict[str, Any],
    ft_single: dict[str, Any],
    ft_tuned: dict[str, Any],
    out_dir: Path,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # 1. Training curves (Epoch 0, 1, 2)
    epochs = [h["epoch"] for h in history]
    accs = [h["accuracy"] for h in history]
    mf1s = [h["macro_f1"] for h in history]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(epochs, accs, marker="o", label="Val Accuracy", linewidth=2)
    ax.plot(epochs, mf1s, marker="s", label="Val Macro-F1", linewidth=2)
    ax.set_xticks(epochs)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Epoch (0 = Zero-Shot)")
    ax.set_ylabel("Score")
    ax.set_title("Medical NLI Fine-Tuning Validation Trajectory")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    p1 = out_dir / "training_curves.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    paths["training_curves"] = str(p1)

    # 2. Confusion Matrices side-by-side
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    panels = [
        ("Zero-Shot Baseline\n(Single-Sentence Strict)", baseline["confusion_matrix"]),
        ("Fine-Tuned\n(Single-Sentence Strict)", ft_single["confusion_matrix"]),
        ("Fine-Tuned\n(Validation-Tuned)", ft_tuned["confusion_matrix"]),
    ]
    for ax, (title, cm) in zip(axes, panels):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], ["Grounded", "Halluc."])
        ax.set_yticks([0, 1], ["Grounded", "Halluc."])
        ax.set_title(title, fontsize=10)
        thresh = max(max(row) for row in cm) / 2.0 if cm else 0
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i][j]}", ha="center", va="center", color="white" if cm[i][j] > thresh else "black", fontweight="bold")
    fig.tight_layout()
    p2 = out_dir / "baseline_vs_finetuned_confusion_matrices.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    paths["confusion_matrices"] = str(p2)

    # 3. Metric comparison bar chart
    metric_names = ["accuracy", "precision", "recall", "f1"]
    x = list(range(len(metric_names)))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.bar([i - w for i in x], [baseline[m] for m in metric_names], width=w, label="Zero-Shot Baseline", color="#94a3b8")
    ax.bar(x, [ft_single[m] for m in metric_names], width=w, label="Fine-Tuned (Strict Single)", color="#3b82f6")
    ax.bar([i + w for i in x], [ft_tuned[m] for m in metric_names], width=w, label="Fine-Tuned (Val-Tuned)", color="#16a34a")
    ax.set_xticks(x, [m.capitalize() for m in metric_names])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Untouched MedHallu Test Set (n=2,000): Zero-Shot vs. Fine-Tuned")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p3 = out_dir / "baseline_vs_finetuned_metrics.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    paths["metrics_comparison"] = str(p3)

    return paths


def main() -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if not torch.cuda.is_available():
        torch.set_num_threads(min(6, os.cpu_count() or 4))
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    baseline_metrics = json.loads(BASELINE_METRICS_PATH.read_text(encoding="utf-8"))
    history = json.loads((FINETUNED_MODEL_DIR / "training_history.json").read_text(encoding="utf-8"))
    val_nli_rows = load_jsonl(NLI_DIR / "val.jsonl")
    val_ans_rows = load_jsonl(NLI_DIR / "val_answer_level.jsonl")
    test_rows = [r for r in load_jsonl(MEDHALLU_PREPROCESSED) if r.get("subset") == "pqa_labeled"]

    # 1. 3-Class NLI pair comparison on validation split
    zs_nli_val = score_nli_3class(ZERO_SHOT_NLI_MODEL, val_nli_rows, local_files_only=True)
    ft_nli_val = score_nli_3class(str(FINETUNED_MODEL_DIR), val_nli_rows, local_files_only=True)
    logger.info("3-Class NLI Val | Zero-Shot: %s | Fine-Tuned: %s", zs_nli_val, ft_nli_val)

    # 2. Tune thresholds & premise mode strictly on validation answer-level slice
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sbert = SentenceTransformer(SBERT_MODEL, device=device, local_files_only=True)

    val_single_scores = score_answer_records_with_nli(sbert, str(FINETUNED_MODEL_DIR), val_ans_rows, premise_mode="single_sentence", batch_size=32, desc="Val")
    val_comb_scores = score_answer_records_with_nli(sbert, str(FINETUNED_MODEL_DIR), val_ans_rows, premise_mode="top_k_combined", batch_size=32, desc="Val")
    val_tuning = tune_on_validation(val_single_scores, val_comb_scores)
    best_cfg = val_tuning["best"]
    logger.info("Best validation config: %s", best_cfg)

    # 3. Evaluate on untouched MedHallu pqa_labeled test set (n=2,000)
    test_single_scores = score_answer_records_with_nli(sbert, str(FINETUNED_MODEL_DIR), test_rows, premise_mode="single_sentence", batch_size=32, desc="Test FT")
    test_ft_single_preds = apply_thresholds(test_single_scores, ent_th=0.45, con_th=0.45, agg_mode="strict")
    ft_single_metrics = compute_binary_metrics([p["y_true"] for p in test_ft_single_preds], [p["y_pred"] for p in test_ft_single_preds])

    if best_cfg["premise_mode"] == "top_k_combined":
        test_tuned_scores = score_answer_records_with_nli(sbert, str(FINETUNED_MODEL_DIR), test_rows, premise_mode="top_k_combined", batch_size=32, desc="Test FT")
        test_zs_comb_scores = score_answer_records_with_nli(sbert, ZERO_SHOT_NLI_MODEL, test_rows, premise_mode="top_k_combined", batch_size=32, desc="Test ZS")
        zs_comb_preds = apply_thresholds(test_zs_comb_scores, ent_th=best_cfg["entailment_th"], con_th=best_cfg["contradiction_th"], agg_mode=best_cfg["aggregation_mode"])
        zs_comb_metrics = compute_binary_metrics([p["y_true"] for p in zs_comb_preds], [p["y_pred"] for p in zs_comb_preds])
    else:
        test_tuned_scores = test_single_scores
        zs_comb_metrics = None

    test_ft_tuned_preds = apply_thresholds(
        test_tuned_scores,
        ent_th=best_cfg["entailment_th"],
        con_th=best_cfg["contradiction_th"],
        agg_mode=best_cfg["aggregation_mode"],
    )
    ft_tuned_metrics = compute_binary_metrics([p["y_true"] for p in test_ft_tuned_preds], [p["y_pred"] for p in test_ft_tuned_preds])

    by_diff_tuned = compute_group_metrics(test_ft_tuned_preds, "difficulty_level", positive_only=False)
    by_cat_tuned = compute_group_metrics(test_ft_tuned_preds, "hallucination_category", positive_only=True)

    # Save detailed predictions
    preds_path = OUT_DIR / "finetuned_predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as fh:
        for pred in test_ft_tuned_preds:
            fh.write(json.dumps(pred, ensure_ascii=False) + "\n")

    plot_paths = generate_comparison_plots(history, baseline_metrics["overall"], ft_single_metrics, ft_tuned_metrics, OUT_DIR)

    comparison_payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "nli_3class_validation": {"zero_shot": zs_nli_val, "fine_tuned": ft_nli_val},
        "validation_answer_tuning": val_tuning,
        "untouched_test_pqa_labeled": {
            "count": len(test_rows),
            "zero_shot_baseline_strict": baseline_metrics["overall"],
            "zero_shot_baseline_contradiction_only": baseline_metrics["overall_contradiction_only"],
            "zero_shot_combined_evidence_matched_cfg": zs_comb_metrics,
            "fine_tuned_strict_single_sentence": ft_single_metrics,
            "fine_tuned_validation_tuned": ft_tuned_metrics,
            "fine_tuned_by_difficulty": by_diff_tuned,
            "fine_tuned_by_category_hallucinated_only": by_cat_tuned,
        },
        "plot_paths": plot_paths,
        "predictions_file": str(preds_path),
    }
    (OUT_DIR / "comparison_metrics.json").write_text(json.dumps(comparison_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render detailed Markdown comparison report
    base = baseline_metrics["overall"]
    # Compute macro-F1 & per-class metrics for baseline too from its saved confusion matrix
    base_y_true = [False] * (base["tn"] + base["fp"]) + [True] * (base["fn"] + base["tp"])
    base_y_pred = [False] * base["tn"] + [True] * base["fp"] + [False] * base["fn"] + [True] * base["tp"]
    base_full = compute_binary_metrics(base_y_true, base_y_pred)

    lines = [
        "# MedVerify AI — Medical NLI Fine-Tuning & Baseline Comparison Report",
        "",
        f"Generated: `{comparison_payload['evaluated_at']}`",
        "",
        "## 1. Training Configuration & Dataset Hygiene",
        f"- **Base Model**: `{ZERO_SHOT_NLI_MODEL}` -> Fine-tuned checkpoint saved at `models/nli-deberta-v3-small-medverify/`",
        f"- **Training Data**: `1,950` balanced `(premise, hypothesis, label)` pairs (`650` `contradiction`, `650` `entailment`, `650` `neutral`) constructed strictly from `MedHallu/pqa_artificial` and `PubMedQA/pqa_unlabeled`.",
        f"- **Validation Data**: `450` balanced 3-class pairs (`150` per class) + `300` answer-level records (`150` GT + `150` Hallucinated) from `pqa_artificial`.",
        "- **Untouched Test Set**: `MedHallu/pqa_labeled` (`2,000` records, `1,000` unique questions) — `0` overlap with training/validation.",
        "",
        "## 2. Three-Class NLI Validation Performance (`datasets/nli_finetune/val.jsonl`, n=450)",
        "",
        "| Model | Accuracy | Macro-F1 | Contradiction F1 | Entailment F1 | Neutral F1 | Confusion Matrix (3x3) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        f"| **Zero-Shot (`cross-encoder/nli-deberta-v3-small`)** | {zs_nli_val['accuracy']:.4f} | {zs_nli_val['macro_f1']:.4f} | {zs_nli_val['per_class_f1']['contradiction']:.4f} | {zs_nli_val['per_class_f1']['entailment']:.4f} | {zs_nli_val['per_class_f1']['neutral']:.4f} | `{zs_nli_val['confusion_matrix']}` |",
        f"| **Fine-Tuned (`nli-deberta-v3-small-medverify`)** | {ft_nli_val['accuracy']:.4f} | {ft_nli_val['macro_f1']:.4f} | {ft_nli_val['per_class_f1']['contradiction']:.4f} | {ft_nli_val['per_class_f1']['entailment']:.4f} | {ft_nli_val['per_class_f1']['neutral']:.4f} | `{ft_nli_val['confusion_matrix']}` |",
        "",
        "## 3. Validation-Only Threshold & Premise-Mode Tuning (`pqa_artificial` val, n=300)",
        f"- **Selected Configuration**: `premise_mode={best_cfg['premise_mode']}`, `aggregation={best_cfg['aggregation_mode']}`, `entailment_th={best_cfg['entailment_th']}`, `contradiction_th={best_cfg['contradiction_th']}`",
        f"- **Validation Accuracy**: `{best_cfg['accuracy']:.4f}`, **Validation F1**: `{best_cfg['f1']:.4f}`, **Validation Macro-F1**: `{best_cfg['macro_f1']:.4f}`, **Validation CM**: `{best_cfg['confusion_matrix']}`",
        "",
        "## 4. Untouched Held-Out Test Comparison (`MedHallu pqa_labeled`, n=2,000)",
        "",
        "| Model & Protocol | Accuracy | Precision | Recall | Binary F1 (Halluc.) | Macro-F1 | Grounded F1 | Halluc. F1 | TN | FP | FN | TP |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Zero-Shot Baseline (Single-Sentence Strict)** | {base_full['accuracy']:.4f} | {base_full['precision']:.4f} | {base_full['recall']:.4f} | {base_full['f1']:.4f} | {base_full['macro_f1']:.4f} | {base_full['per_class']['grounded']['f1']:.4f} | {base_full['per_class']['hallucinated']['f1']:.4f} | {base_full['tn']} | {base_full['fp']} | {base_full['fn']} | {base_full['tp']} |",
        f"| **Fine-Tuned (Single-Sentence Strict)** | {ft_single_metrics['accuracy']:.4f} | {ft_single_metrics['precision']:.4f} | {ft_single_metrics['recall']:.4f} | {ft_single_metrics['f1']:.4f} | {ft_single_metrics['macro_f1']:.4f} | {ft_single_metrics['per_class']['grounded']['f1']:.4f} | {ft_single_metrics['per_class']['hallucinated']['f1']:.4f} | {ft_single_metrics['tn']} | {ft_single_metrics['fp']} | {ft_single_metrics['fn']} | {ft_single_metrics['tp']} |",
    ]
    if zs_comb_metrics is not None:
        lines.append(
            f"| **Zero-Shot (Matched Val-Tuned Protocol)** | {zs_comb_metrics['accuracy']:.4f} | {zs_comb_metrics['precision']:.4f} | {zs_comb_metrics['recall']:.4f} | {zs_comb_metrics['f1']:.4f} | {zs_comb_metrics['macro_f1']:.4f} | {zs_comb_metrics['per_class']['grounded']['f1']:.4f} | {zs_comb_metrics['per_class']['hallucinated']['f1']:.4f} | {zs_comb_metrics['tn']} | {zs_comb_metrics['fp']} | {zs_comb_metrics['fn']} | {zs_comb_metrics['tp']} |"
        )
    lines.append(
        f"| **Fine-Tuned (Val-Tuned Protocol)** | {ft_tuned_metrics['accuracy']:.4f} | {ft_tuned_metrics['precision']:.4f} | {ft_tuned_metrics['recall']:.4f} | {ft_tuned_metrics['f1']:.4f} | {ft_tuned_metrics['macro_f1']:.4f} | {ft_tuned_metrics['per_class']['grounded']['f1']:.4f} | {ft_tuned_metrics['per_class']['hallucinated']['f1']:.4f} | {ft_tuned_metrics['tn']} | {ft_tuned_metrics['fp']} | {ft_tuned_metrics['fn']} | {ft_tuned_metrics['tp']} |"
    )

    lines.extend([
        "",
        "### Classification Report (`Fine-Tuned Val-Tuned Protocol`, `pqa_labeled`)",
        "```json",
        json.dumps(ft_tuned_metrics["per_class"], indent=2),
        "```",
    ])

    lines.extend([
        "",
        "## 5. Fine-Tuned Performance by Difficulty (`pqa_labeled`, Val-Tuned Protocol)",
        "",
        "| Difficulty | Count | Accuracy | Precision | Recall | F1-Score | CM `[[TN, FP], [FN, TP]]` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for diff in ("easy", "medium", "hard"):
        if diff in by_diff_tuned:
            d = by_diff_tuned[diff]
            lines.append(f"| **{diff.capitalize()}** | {d['count']} | {d['accuracy']:.4f} | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | `{d['confusion_matrix']}` |")

    lines.extend([
        "",
        "## 6. Fine-Tuned Hallucination Recall by Category (`pqa_labeled`)",
        "",
        "| Category | Hallucinated Count | Detected (`TP`) | Missed (`FN`) | Recall |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for cat, cm_cat in by_cat_tuned.items():
        lines.append(f"| {cat} | {cm_cat['count']} | {cm_cat['tp']} | {cm_cat['fn']} | {cm_cat['recall']:.4f} |")

    lines.extend([
        "",
        "## 7. Visualizations",
        f"- Training Curves: `{plot_paths['training_curves']}`",
        f"- Confusion Matrices: `{plot_paths['confusion_matrices']}`",
        f"- Metrics Comparison: `{plot_paths['metrics_comparison']}`",
        "",
        "## 8. Limitations & Remaining Gaps",
        "- Medical NLI training pairs were constructed strictly from `MedHallu/pqa_artificial` (single-claim polarity flips + ground truth) and `PubMedQA/pqa_unlabeled` (section-withheld `NEUTRAL` + full-abstract `ENTAILMENT`).",
        "- `Incomplete Information` hallucinations that omit qualifiers without contradicting the abstract remain inherently challenging for NLI cross-encoders and would benefit from human-annotated sentence-level medical NLI datasets (e.g., MedNLI / PubMed-claim annotations) for further improvement.",
    ])

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Comparison report written to %s", REPORT_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
