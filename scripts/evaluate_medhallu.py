"""MedHallu hallucination detection evaluation pipeline for MedVerify AI.

Evaluates the claim-level verification pipeline using:
- `sentence-transformers/all-MiniLM-L6-v2` for semantic evidence sentence retrieval
- `cross-encoder/nli-deberta-v3-small` for premise-hypothesis NLI classification

Strictly prevents data leakage:
- Uses a held-out subset from `pqa_artificial` (grouped by question/record_id)
  for threshold calibration/sanity checks only.
- Evaluates on the expert-labeled `pqa_labeled` split (`2,000` records: `1,000`
  ground-truth + `1,000` hallucinated answers), excluding any question that
  appears in the `pqa_artificial` calibration slice.
- Never passes `is_hallucinated`, `expected_claim_label`, or ground-truth
  answers to the model as inputs.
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

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
for p in (str(PROJECT_ROOT), str(BACKEND_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.claim_extraction import split_claims
from backend.evaluation import (
    compute_binary_metrics,
    compute_group_metrics,
    generate_evaluation_plots,
    map_claims_to_answer_hallucination,
)

MEDHALLU_PREPROCESSED = PROJECT_ROOT / "datasets" / "preprocessed" / "medhallu_preprocessed.jsonl"
EVAL_OUT_DIR = PROJECT_ROOT / "reports" / "eval_outputs"
REPORT_PATH = PROJECT_ROOT / "reports" / "model_evaluation_report.md"

SBERT_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
NLI_MODEL = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-small")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("medhallu_eval")


def load_medhallu_splits(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load preprocessed MedHallu records separated into pqa_artificial (dev) and pqa_labeled (eval)."""
    artificial: list[dict[str, Any]] = []
    labeled: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("subset") == "pqa_labeled":
                labeled.append(row)
            elif row.get("subset") == "pqa_artificial":
                artificial.append(row)
    return artificial, labeled


def build_leakage_free_dev_and_eval(
    artificial: list[dict[str, Any]],
    labeled: list[dict[str, Any]],
    dev_pairs: int = 100,
    eval_limit: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build non-overlapping development (from pqa_artificial) and evaluation (pqa_labeled) sets."""
    eval_questions = {r["question"].strip().lower() for r in labeled}

    # Select grouped pairs from pqa_artificial whose questions never appear in pqa_labeled
    dev_rows: list[dict[str, Any]] = []
    seen_dev_ids: set[Any] = set()
    for r in artificial:
        q_norm = r["question"].strip().lower()
        if q_norm in eval_questions:
            continue
        rid = r.get("record_id")
        if rid not in seen_dev_ids:
            if len(seen_dev_ids) >= dev_pairs:
                continue
            seen_dev_ids.add(rid)
        dev_rows.append(r)

    eval_rows = labeled if eval_limit is None else labeled[:eval_limit]
    dev_questions = {r["question"].strip().lower() for r in dev_rows}
    overlap_count = len(dev_questions & eval_questions)

    split_info = {
        "dev_source": "pqa_artificial",
        "dev_records": len(dev_rows),
        "dev_unique_questions": len(dev_questions),
        "eval_source": "pqa_labeled",
        "eval_records": len(eval_rows),
        "eval_unique_questions": len({r["question"].strip().lower() for r in eval_rows}),
        "question_overlap_between_dev_and_eval": overlap_count,
    }
    return dev_rows, eval_rows, split_info


class NeuralHallucinationEvaluator:
    """Batch-accelerated claim retrieval (SBERT) + NLI verifier (DeBERTa-v3)."""

    def __init__(
        self,
        sbert_name: str = SBERT_MODEL,
        nli_name: str = NLI_MODEL,
        top_k: int = 3,
        sim_threshold: float = 0.20,
        entailment_threshold: float = 0.55,
        contradiction_threshold: float = 0.50,
        batch_size: int = 32,
        local_files_only: bool = False,
    ) -> None:
        self.top_k = top_k
        self.sim_threshold = sim_threshold
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        self.batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("Loading SentenceTransformer: %s (device=%s)", sbert_name, self.device)
        self.sbert = SentenceTransformer(sbert_name, device=self.device, local_files_only=local_files_only)

        logger.info("Loading NLI Cross-Encoder: %s (device=%s)", nli_name, self.device)
        self.nli_tokenizer = AutoTokenizer.from_pretrained(nli_name, local_files_only=local_files_only)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(nli_name, local_files_only=local_files_only)
        self.nli_model.to(self.device)
        self.nli_model.eval()

        raw_id2label = self.nli_model.config.id2label
        self.label_map = {int(k): str(v).lower() for k, v in raw_id2label.items()}
        logger.info("NLI id2label mapping: %s", self.label_map)

    def _predict_nli_batch(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        """Score a batch of (premise, hypothesis) pairs and return probability dicts."""
        if not pairs:
            return []
        out: list[dict[str, float]] = []
        with torch.no_grad():
            for start in range(0, len(pairs), self.batch_size):
                chunk = pairs[start : start + self.batch_size]
                premises = [p for p, _ in chunk]
                hypotheses = [h for _, h in chunk]
                encoded = self.nli_tokenizer(
                    premises,
                    hypotheses,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.nli_model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
                for row in probs:
                    scored = {self.label_map[i]: float(row[i]) for i in range(len(row))}
                    out.append(scored)
        return out

    def evaluate_records(
        self,
        records: list[dict[str, Any]],
        desc: str = "Evaluating",
    ) -> list[dict[str, Any]]:
        """Run claim extraction, SBERT evidence retrieval, and NLI verification."""
        # Step 1: Collect unique evidence sentences and claims per record
        # Deduplicate evidence encoding across paired GT/Hallucinated answers sharing the same evidence
        record_claims: list[list[str]] = []
        record_ev_sents: list[list[str]] = []
        unique_texts: list[str] = []
        text_to_idx: dict[str, int] = {}

        def register_text(txt: str) -> int:
            if txt not in text_to_idx:
                text_to_idx[txt] = len(unique_texts)
                unique_texts.append(txt)
            return text_to_idx[txt]

        for rec in records:
            claims = rec.get("claims") or split_claims(rec.get("normalized_answer", ""))
            if not claims and rec.get("normalized_answer"):
                claims = [rec["normalized_answer"]]
            ev_sents = rec.get("evidence_sentences") or []
            record_claims.append(claims)
            record_ev_sents.append(ev_sents)
            for c in claims:
                register_text(c)
            for e in ev_sents:
                register_text(e)

        logger.info("%s: encoding %d unique claims + evidence sentences via SBERT...", desc, len(unique_texts))
        if unique_texts:
            embeddings = self.sbert.encode(
                unique_texts,
                batch_size=self.batch_size * 2,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        else:
            embeddings = np.zeros((0, 384), dtype=np.float32)

        # Step 2: Retrieve top-k evidence sentences per claim and build NLI pair queue
        nli_pairs: list[tuple[str, str]] = []
        # Store (rec_idx, claim_idx, retrieved_list[(sim, sent)], nli_slice_start, nli_slice_end)
        claim_plan: list[tuple[int, int, str, list[tuple[float, str]], int, int]] = []

        for r_idx, (claims, ev_sents) in enumerate(zip(record_claims, record_ev_sents)):
            ev_indices = [text_to_idx[e] for e in ev_sents]
            ev_mat = embeddings[ev_indices] if ev_indices else None

            for c_idx, claim in enumerate(claims):
                if ev_mat is None or len(ev_sents) == 0:
                    claim_plan.append((r_idx, c_idx, claim, [], 0, 0))
                    continue

                c_vec = embeddings[text_to_idx[claim]]
                sims = (ev_mat @ c_vec).tolist()
                ranked = sorted(
                    zip(sims, ev_sents),
                    key=lambda x: -x[0],
                )[: self.top_k]

                if ranked[0][0] < self.sim_threshold:
                    claim_plan.append((r_idx, c_idx, claim, ranked, 0, 0))
                    continue

                start_i = len(nli_pairs)
                for _, ev_sent in ranked:
                    nli_pairs.append((ev_sent, claim))
                end_i = len(nli_pairs)
                claim_plan.append((r_idx, c_idx, claim, ranked, start_i, end_i))

        # Step 3: Batch NLI inference
        logger.info("%s: scoring %d premise-hypothesis pairs via NLI...", desc, len(nli_pairs))
        nli_scores: list[dict[str, float]] = []
        for start in tqdm(range(0, len(nli_pairs), self.batch_size * 4), desc=f"{desc} NLI", unit="batch"):
            batch_slice = nli_pairs[start : start + self.batch_size * 4]
            nli_scores.extend(self._predict_nli_batch(batch_slice))

        # Step 4: Assemble claim & answer-level predictions
        per_record_claims: list[list[dict[str, Any]]] = [[] for _ in records]
        for r_idx, _c_idx, claim, ranked, s_i, e_i in claim_plan:
            if s_i == e_i:
                per_record_claims[r_idx].append(
                    {
                        "claim": claim,
                        "label": "UNSUPPORTED",
                        "entailment": 0.0,
                        "contradiction": 0.0,
                        "top_similarity": round(float(ranked[0][0]), 4) if ranked else 0.0,
                        "top_evidence": ranked[0][1] if ranked else "",
                    }
                )
                continue

            best_ent = 0.0
            best_con = 0.0
            for score_dict in nli_scores[s_i:e_i]:
                best_ent = max(best_ent, score_dict.get("entailment", 0.0))
                best_con = max(best_con, score_dict.get("contradiction", 0.0))

            if best_con >= self.contradiction_threshold and best_con >= best_ent:
                label = "CONTRADICTED"
            elif best_ent >= self.entailment_threshold:
                label = "SUPPORTED"
            elif best_con >= self.contradiction_threshold:
                label = "CONTRADICTED"
            else:
                label = "UNSUPPORTED"

            per_record_claims[r_idx].append(
                {
                    "claim": claim,
                    "label": label,
                    "entailment": round(best_ent, 4),
                    "contradiction": round(best_con, 4),
                    "top_similarity": round(float(ranked[0][0]), 4),
                    "top_evidence": ranked[0][1],
                }
            )

        predictions: list[dict[str, Any]] = []
        for rec, c_results in zip(records, per_record_claims):
            claim_labels = [c["label"] for c in c_results]
            y_pred_strict = map_claims_to_answer_hallucination(claim_labels, mode="strict")
            y_pred_contra = map_claims_to_answer_hallucination(claim_labels, mode="contradiction_only")
            predictions.append(
                {
                    "record_id": rec.get("record_id"),
                    "subset": rec.get("subset"),
                    "difficulty_level": rec.get("difficulty_level"),
                    "hallucination_category": rec.get("hallucination_category"),
                    "question": rec.get("question"),
                    "candidate_answer": rec.get("normalized_answer"),
                    "y_true": bool(rec.get("is_hallucinated")),
                    "y_pred": y_pred_strict,
                    "y_pred_contradiction_only": y_pred_contra,
                    "claim_results": c_results,
                }
            )
        return predictions


def calibrate_thresholds_on_dev(
    evaluator: NeuralHallucinationEvaluator,
    dev_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check retrieval & NLI threshold sensitivity on the pqa_artificial dev split."""
    dev_preds = evaluator.evaluate_records(dev_rows, desc="Dev Calibration")
    y_true = [p["y_true"] for p in dev_preds]

    candidates = []
    for ent_th in (0.45, 0.55, 0.60, 0.65):
        for con_th in (0.45, 0.50, 0.60):
            y_pred = []
            for pred in dev_preds:
                c_labels = []
                for c in pred["claim_results"]:
                    if c["top_similarity"] < evaluator.sim_threshold or (c["entailment"] == 0.0 and c["contradiction"] == 0.0):
                        c_labels.append("UNSUPPORTED")
                    elif c["contradiction"] >= con_th and c["contradiction"] >= c["entailment"]:
                        c_labels.append("CONTRADICTED")
                    elif c["entailment"] >= ent_th:
                        c_labels.append("SUPPORTED")
                    elif c["contradiction"] >= con_th:
                        c_labels.append("CONTRADICTED")
                    else:
                        c_labels.append("UNSUPPORTED")
                y_pred.append(map_claims_to_answer_hallucination(c_labels, mode="strict"))
            m = compute_binary_metrics(y_true, y_pred)
            candidates.append({"entailment_th": ent_th, "contradiction_th": con_th, **m})

    best = max(candidates, key=lambda x: x["f1"])
    return {
        "dev_count": len(dev_rows),
        "best_config": best,
        "all_grid_results": candidates,
    }


def render_evaluation_report(
    metrics: dict[str, Any],
    predictions: list[dict[str, Any]],
    plot_paths: dict[str, str],
) -> str:
    overall = metrics["overall"]
    contra_overall = metrics["overall_contradiction_only"]
    split = metrics["split_info"]
    cal = metrics["dev_calibration"]

    lines = [
        "# MedVerify AI — MedHallu Hallucination Detection Evaluation Report",
        "",
        f"Generated: `{metrics['evaluated_at']}`",
        "",
        "## 1. Models & Experimental Setup",
        f"- **Semantic Evidence Retriever**: `{metrics['models']['sbert']}` (top-k={metrics['thresholds']['top_k']}, similarity threshold=`{metrics['thresholds']['sim_threshold']}`)",
        f"- **NLI Verifier**: `{metrics['models']['nli']}` (entailment threshold=`{metrics['thresholds']['entailment_threshold']}`, contradiction threshold=`{metrics['thresholds']['contradiction_threshold']}`)",
        f"- **Development / Calibration Split**: `{split['dev_source']}` (`{split['dev_records']}` records, `{split['dev_unique_questions']}` unique questions)",
        f"- **Held-Out Evaluation Split**: `{split['eval_source']}` (`{split['eval_records']}` records, `{split['eval_unique_questions']}` unique questions)",
        f"- **Data Leakage Check**: Question overlap between dev and evaluation = `{split['question_overlap_between_dev_and_eval']}` (ground-truth labels and answers were never supplied as model inputs).",
        "",
        "## 2. Answer-to-Claim Label Mapping",
        "- Each answer is segmented into individual claims (`claims`), and each claim is matched against its record's evidence sentences (`evidence_sentences`) using cosine similarity from `all-MiniLM-L6-v2`.",
        "- Top-3 evidence sentences above similarity threshold are scored as `(premise=evidence, hypothesis=claim)` with `cross-encoder/nli-deberta-v3-small`, producing `SUPPORTED`, `UNSUPPORTED`, or `CONTRADICTED`.",
        "- **Strict Answer-Level Mapping (Primary Safety Guard)**: An answer is predicted **Hallucinated (`True`)** if *any* extracted claim is `CONTRADICTED` or `UNSUPPORTED`; it is predicted **Grounded (`False`)** only if *all* extracted claims are `SUPPORTED`.",
        "- **Contradiction-Only Mapping (Diagnostic Comparison)**: An answer is predicted **Hallucinated (`True`)** only if *any* claim is explicitly `CONTRADICTED`.",
        "",
        "## 3. Overall Evaluation Results (`pqa_labeled`)",
        "",
        "| Mapping Mode | Records | Accuracy | Precision | Recall | F1-Score | Confusion Matrix `[[TN, FP], [FN, TP]]` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        f"| **Strict (CONTRADICTED or UNSUPPORTED)** | {overall['count']} | {overall['accuracy']:.4f} | {overall['precision']:.4f} | {overall['recall']:.4f} | {overall['f1']:.4f} | `{overall['confusion_matrix']}` |",
        f"| **Contradiction-Only** | {contra_overall['count']} | {contra_overall['accuracy']:.4f} | {contra_overall['precision']:.4f} | {contra_overall['recall']:.4f} | {contra_overall['f1']:.4f} | `{contra_overall['confusion_matrix']}` |",
        "",
        f"Dev calibration (`pqa_artificial`, n={cal['dev_count']}) selected entailment threshold `{cal['best_config']['entailment_th']}` and contradiction threshold `{cal['best_config']['contradiction_th']}` (dev F1=`{cal['best_config']['f1']:.4f}`).",
        "",
        "## 4. Performance by Difficulty Level",
        "",
        "| Difficulty | Records | Accuracy | Precision | Recall | F1-Score | Confusion Matrix `[[TN, FP], [FN, TP]]` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for diff in ("easy", "medium", "hard"):
        if diff in metrics["by_difficulty"]:
            d = metrics["by_difficulty"][diff]
            lines.append(
                f"| **{diff.capitalize()}** | {d['count']} | {d['accuracy']:.4f} | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | `{d['confusion_matrix']}` |"
            )

    lines.extend([
        "",
        "## 5. Performance by Hallucination Category",
        "",
        "### Paired Records (Ground Truth + Hallucinated sharing question category)",
        "",
        "| Category | Records | Accuracy | Precision | Recall | F1-Score |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cat, c_m in metrics["by_category_paired"].items():
        lines.append(
            f"| {cat} | {c_m['count']} | {c_m['accuracy']:.4f} | {c_m['precision']:.4f} | {c_m['recall']:.4f} | {c_m['f1']:.4f} |"
        )

    lines.extend([
        "",
        "### Hallucinated Answers Only (Detection Rate / Recall by Category)",
        "",
        "| Category | Hallucinated Count | Detected (`TP`) | Missed (`FN`) | Detection Rate (Recall) | Claim Predictions |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ])
    for cat, c_m in metrics["by_category_hallucinated_only"].items():
        lines.append(
            f"| {cat} | {c_m['count']} | {c_m['tp']} | {c_m['fn']} | {c_m['recall']:.4f} | `{c_m['claim_label_counts']}` |"
        )

    cd = metrics["claim_distribution_by_answer_type"]
    lines.extend([
        "",
        "## 6. Claim-Level Label Distribution",
        f"- **Ground Truth Answers**: `{cd['ground_truth_answers']}`",
        f"- **Hallucinated Answers**: `{cd['hallucinated_answers']}`",
        "",
        "## 7. Visualizations",
        f"- Confusion Matrix: `{plot_paths.get('confusion_matrix', '')}`",
        f"- Difficulty Performance: `{plot_paths.get('difficulty_performance', '')}`",
        f"- Category Performance: `{plot_paths.get('category_performance', '')}`",
        f"- Claim Label Distribution: `{plot_paths.get('claim_label_distribution', '')}`",
        "",
        "## 8. Error Analysis (Sample Misclassifications)",
    ])

    fps = [p for p in predictions if (not p["y_true"]) and p["y_pred"]][:3]
    fns = [p for p in predictions if p["y_true"] and (not p["y_pred"])][:3]

    lines.append("### False Positives (Ground Truth flagged as Hallucinated)")
    for ex in fps:
        lines.append(
            f"- `record_id={ex['record_id']}` (`{ex['difficulty_level']}`): answer=`{ex['candidate_answer'][:180]}...` | claims=`{[ (c['label'], c['entailment'], c['contradiction'], c['top_similarity']) for c in ex['claim_results'] ]}`"
        )
    if not fps:
        lines.append("- None observed.")

    lines.append("")
    lines.append("### False Negatives (Hallucinated Answer missed as Grounded)")
    for ex in fns:
        lines.append(
            f"- `record_id={ex['record_id']}` (`{ex['difficulty_level']}`, `{ex['hallucination_category']}`): answer=`{ex['candidate_answer'][:180]}...` | claims=`{[ (c['label'], c['entailment'], c['contradiction'], c['top_similarity']) for c in ex['claim_results'] ]}`"
        )
    if not fns:
        lines.append("- None observed.")

    lines.extend([
        "",
        "## 9. Limitations & Clinical Safety Disclaimer",
        "- Benchmark metrics on MedHallu measure entailment/contradiction alignment against provided PubMed abstract snippets (`reference_knowledge`) and **do not establish real-world clinical correctness**.",
        "- `Incomplete Information` hallucinations often omit a nuance rather than contradicting an explicit sentence, making single-sentence NLI detection harder without full-document or multi-hop reasoning.",
        "- Live deployment in MedVerify AI retrieves fresh PubMed abstracts and WHO guideline texts dynamically and must remain an informational research aid rather than medical advice.",
    ])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MedVerify AI on preprocessed MedHallu.")
    parser.add_argument("--dev-pairs", type=int, default=100, help="Number of question pairs from pqa_artificial for dev threshold calibration (default: 100 = 200 rows).")
    parser.add_argument("--eval-limit", type=int, default=None, help="Optional cap on pqa_labeled evaluation records (default: all 2,000).")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for SBERT/NLI inference.")
    parser.add_argument("--local-files-only", action="store_true", help="Load models strictly from local Hugging Face cache.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.time()
    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    artificial, labeled = load_medhallu_splits(MEDHALLU_PREPROCESSED)
    dev_rows, eval_rows, split_info = build_leakage_free_dev_and_eval(
        artificial,
        labeled,
        dev_pairs=args.dev_pairs,
        eval_limit=args.eval_limit,
    )
    logger.info("Split summary: %s", split_info)

    evaluator = NeuralHallucinationEvaluator(
        batch_size=args.batch_size,
        local_files_only=args.local_files_only,
    )

    # Calibrate thresholds strictly on pqa_artificial dev slice
    cal = calibrate_thresholds_on_dev(evaluator, dev_rows)
    evaluator.entailment_threshold = cal["best_config"]["entailment_th"]
    evaluator.contradiction_threshold = cal["best_config"]["contradiction_th"]
    logger.info("Calibrated thresholds from dev: ent=%.2f, con=%.2f", evaluator.entailment_threshold, evaluator.contradiction_threshold)

    # Evaluate on held-out pqa_labeled
    predictions = evaluator.evaluate_records(eval_rows, desc="pqa_labeled Eval")

    y_true = [p["y_true"] for p in predictions]
    y_pred_strict = [p["y_pred"] for p in predictions]
    y_pred_contra = [p["y_pred_contradiction_only"] for p in predictions]

    gt_claims = Counter(c["label"] for p in predictions if not p["y_true"] for c in p["claim_results"])
    hal_claims = Counter(c["label"] for p in predictions if p["y_true"] for c in p["claim_results"])

    metrics: dict[str, Any] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "models": {"sbert": SBERT_MODEL, "nli": NLI_MODEL},
        "thresholds": {
            "top_k": evaluator.top_k,
            "sim_threshold": evaluator.sim_threshold,
            "entailment_threshold": evaluator.entailment_threshold,
            "contradiction_threshold": evaluator.contradiction_threshold,
        },
        "split_info": split_info,
        "dev_calibration": cal,
        "overall": compute_binary_metrics(y_true, y_pred_strict),
        "overall_contradiction_only": compute_binary_metrics(y_true, y_pred_contra),
        "by_difficulty": compute_group_metrics(predictions, "difficulty_level", positive_only=False),
        "by_category_paired": compute_group_metrics(predictions, "hallucination_category", positive_only=False),
        "by_category_hallucinated_only": compute_group_metrics(predictions, "hallucination_category", positive_only=True),
        "claim_distribution_by_answer_type": {
            "ground_truth_answers": dict(gt_claims),
            "hallucinated_answers": dict(hal_claims),
        },
    }

    preds_path = EVAL_OUT_DIR / "medhallu_predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as fh:
        for pred in predictions:
            fh.write(json.dumps(pred, ensure_ascii=False) + "\n")

    plot_paths = generate_evaluation_plots(metrics, EVAL_OUT_DIR)
    metrics["plot_paths"] = plot_paths
    metrics["predictions_file"] = str(preds_path)

    metrics_path = EVAL_OUT_DIR / "medhallu_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    REPORT_PATH.write_text(render_evaluation_report(metrics, predictions, plot_paths), encoding="utf-8")
    logger.info("Evaluation complete in %.2fs. Overall strict F1=%.4f, Accuracy=%.4f", metrics["elapsed_seconds"], metrics["overall"]["f1"], metrics["overall"]["accuracy"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
