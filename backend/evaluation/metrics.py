"""Classification metrics, stratified breakdowns, and Matplotlib visualizations."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

def _pyplot():
    """Import Matplotlib lazily so the API server can start without it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def map_claims_to_answer_hallucination(claim_labels: list[str], mode: str = "strict") -> bool:
    """Map claim-level predictions to a binary answer-level hallucination prediction.

    - `strict` (default): Any claim labeled CONTRADICTED or UNSUPPORTED marks the answer
      as hallucinated (`True`); only if all claims are SUPPORTED is it non-hallucinated (`False`).
    - `contradiction_only`: Only CONTRADICTED claims trigger hallucination (`True`).
    """
    if not claim_labels:
        return True
    if mode == "contradiction_only":
        return any(lbl == "CONTRADICTED" for lbl in claim_labels)
    return any(lbl in {"CONTRADICTED", "UNSUPPORTED"} for lbl in claim_labels)

def compute_binary_metrics(y_true: list[bool], y_pred: list[bool]) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, and 2x2 confusion matrix."""
    if not y_true:
        return {
            "count": 0,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "confusion_matrix": [[0, 0], [0, 0]],
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
        }

    cm = confusion_matrix(y_true, y_pred, labels=[False, True])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    cls_rep = classification_report(
        y_true,
        y_pred,
        labels=[False, True],
        target_names=["grounded", "hallucinated"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "count": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "per_class": {
            lbl: {
                "precision": round(float(cls_rep[lbl]["precision"]), 4),
                "recall": round(float(cls_rep[lbl]["recall"]), 4),
                "f1": round(float(cls_rep[lbl]["f1-score"]), 4),
                "support": int(cls_rep[lbl]["support"]),
            }
            for lbl in ("grounded", "hallucinated")
        },
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

def compute_group_metrics(
    predictions: list[dict[str, Any]],
    group_key: str,
    positive_only: bool = False,
) -> dict[str, Any]:
    """Compute metrics grouped by difficulty_level or hallucination_category."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pred in predictions:
        if positive_only and not pred["y_true"]:
            continue
        key = str(pred.get(group_key) or "unknown")
        buckets[key].append(pred)

    out: dict[str, Any] = {}
    for key in sorted(buckets):
        rows = buckets[key]
        y_true = [bool(r["y_true"]) for r in rows]
        y_pred = [bool(r["y_pred"]) for r in rows]
        claim_counts = Counter(
            c["label"] for r in rows for c in r.get("claim_results", [])
        )
        metrics = compute_binary_metrics(y_true, y_pred)
        metrics["claim_label_counts"] = dict(claim_counts)
        if positive_only:
            metrics["detection_rate_recall"] = metrics["recall"]
        out[key] = metrics
    return out

def generate_evaluation_plots(metrics: dict[str, Any], out_dir: Path) -> dict[str, str]:
    """Render confusion matrix, difficulty breakdown, category detection, and claim label plots."""
    plt = _pyplot()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # 1. Confusion Matrix
    cm = metrics["overall"]["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    labels = ["Grounded (0)", "Hallucinated (1)"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Dataset Ground Truth")
    ax.set_title("MedHallu Answer-Level Confusion Matrix")
    thresh = max(max(row) for row in cm) / 2.0 if cm else 0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i][j]}",
                ha="center",
                va="center",
                color="white" if cm[i][j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )
    fig.tight_layout()
    cm_path = out_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=160)
    plt.close(fig)
    paths["confusion_matrix"] = str(cm_path)

    # 2. Performance by Difficulty Level
    diff_data = metrics.get("by_difficulty", {})
    if diff_data:
        ordered = [d for d in ("easy", "medium", "hard") if d in diff_data] + [
            d for d in diff_data if d not in ("easy", "medium", "hard")
        ]
        metric_names = ("accuracy", "precision", "recall", "f1")
        x = list(range(len(ordered)))
        width = 0.2
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for idx, m_name in enumerate(metric_names):
            vals = [diff_data[d][m_name] for d in ordered]
            offsets = [xi + (idx - 1.5) * width for xi in x]
            ax.bar(offsets, vals, width=width, label=m_name.capitalize())
        ax.set_xticks(x, [d.capitalize() for d in ordered])
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Score")
        ax.set_title("Hallucination Detection Performance by Difficulty Level")
        ax.legend(loc="lower right")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        diff_path = out_dir / "difficulty_performance.png"
        fig.savefig(diff_path, dpi=160)
        plt.close(fig)
        paths["difficulty_performance"] = str(diff_path)

    # 3. Hallucination Detection Rate by Category (paired ground-truth vs hallucinated-only recall)
    cat_data = metrics.get("by_category_hallucinated_only", {})
    if cat_data:
        cats = list(cat_data.keys())
        recalls = [cat_data[c]["recall"] for c in cats]
        counts = [cat_data[c]["count"] for c in cats]
        fig, ax = plt.subplots(figsize=(9, 4.8))
        y_pos = list(range(len(cats)))
        bars = ax.barh(y_pos, recalls, color="#2563eb")
        ax.set_yticks(y_pos, [f"{c} (n={n})" for c, n in zip(cats, counts)])
        ax.set_xlim(0, 1.12)
        ax.set_xlabel("Hallucination Detection Rate (Recall)")
        ax.set_title("Hallucination Detection Recall by Category")
        for bar, val in zip(bars, recalls):
            ax.text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.2%}", va="center")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        cat_path = out_dir / "category_performance.png"
        fig.savefig(cat_path, dpi=160)
        plt.close(fig)
        paths["category_performance"] = str(cat_path)

    # 4. Claim-Level Label Distribution (Ground Truth vs Hallucinated Answers)
    claim_dist = metrics.get("claim_distribution_by_answer_type", {})
    if claim_dist:
        labels_3 = ["SUPPORTED", "UNSUPPORTED", "CONTRADICTED"]
        gt_counts = [claim_dist.get("ground_truth_answers", {}).get(k, 0) for k in labels_3]
        hal_counts = [claim_dist.get("hallucinated_answers", {}).get(k, 0) for k in labels_3]
        x = list(range(len(labels_3)))
        width = 0.35
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar([i - width / 2 for i in x], gt_counts, width=width, label="Ground Truth Answers", color="#16a34a")
        ax.bar([i + width / 2 for i in x], hal_counts, width=width, label="Hallucinated Answers", color="#dc2626")
        ax.set_xticks(x, labels_3)
        ax.set_ylabel("Number of Extracted Claims")
        ax.set_title("Claim-Level NLI Predictions: Ground Truth vs. Hallucinated Answers")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        dist_path = out_dir / "claim_label_distribution.png"
        fig.savefig(dist_path, dpi=160)
        plt.close(fig)
        paths["claim_label_distribution"] = str(dist_path)

    return paths