# MedVerify AI — PRELIMINARY 200-RECORD TEST SAMPLE Evaluation Report

> [!WARNING]
> **PRELIMINARY 200-RECORD TEST SAMPLE**: These metrics are computed on a stratified 200-record sample (100 paired questions, `seed=42`) from the untouched `MedHallu pqa_labeled` test set, not the full 2,000-record test set. They do not establish clinical correctness.

Generated: `2026-12-01T07:19:31.453646+00:00` | Elapsed: `325.0s`

## 1. Models & Validation Reference (Untouched Checkpoint from Epoch 2)
- **Zero-Shot Model**: `cross-encoder/nli-deberta-v3-small`
- **Fine-Tuned Model**: `models/nli-deberta-v3-small-medverify` (`best_epoch=2`, `val_acc=0.8333`, `val_macro_f1=0.8326` on `datasets/nli_finetune/val.jsonl`, n=450; vs zero-shot `val_acc=0.4022`, `val_macro_f1=0.3318`).
- **Validation-Tuned Decision Rule** (selected strictly on `pqa_artificial` `val_answer_level.jsonl`, n=300): `premise_mode=top_k_combined`, `aggregation=contradiction_only`, `entailment_th=0.40`, `contradiction_th=0.60` (val acc=`0.7433`, val macro-F1=`0.7425`).

## 2. PRELIMINARY 200-RECORD TEST SAMPLE Comparison (`MedHallu pqa_labeled`, n=200)

| Model & Rule | Accuracy | Precision | Recall | Binary F1 | Macro-F1 | Grounded F1 | Halluc. F1 | TN | FP | FN | TP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Zero-Shot (Single-Sentence Strict)** | 0.5150 | 0.5076 | 1.0000 | 0.6734 | 0.3658 | 0.0583 | 0.6734 | 3 | 97 | 0 | 100 |
| **Fine-Tuned (Single-Sentence Strict)** | 0.5250 | 0.5128 | 1.0000 | 0.6780 | 0.3866 | 0.0952 | 0.6780 | 5 | 95 | 0 | 100 |
| **Zero-Shot (Val-Tuned Rule)** | 0.4900 | 0.4762 | 0.2000 | 0.2817 | 0.4432 | 0.6047 | 0.2817 | 78 | 22 | 80 | 20 |
| **Fine-Tuned (Val-Tuned Rule)** | 0.6600 | 0.7286 | 0.5100 | 0.6000 | 0.6522 | 0.7043 | 0.6000 | 81 | 19 | 49 | 51 |

## 3. Fine-Tuned (Val-Tuned Rule) Breakdown by Difficulty (n=200)

| Difficulty | Count | Accuracy | Precision | Recall | Binary F1 | Macro-F1 | CM `[[TN, FP], [FN, TP]]` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Easy** | 54 | 0.5741 | 0.6111 | 0.4074 | 0.4889 | 0.5619 | `[[20, 7], [16, 11]]` |
| **Medium** | 64 | 0.7031 | 0.7407 | 0.6250 | 0.6780 | 0.7013 | `[[25, 7], [12, 20]]` |
| **Hard** | 82 | 0.6829 | 0.8000 | 0.4878 | 0.6061 | 0.6704 | `[[36, 5], [21, 20]]` |

## 4. Fine-Tuned Hallucination Recall by Category (Hallucinated Answers in n=200 Sample)

| Category | Hallucinated Count | Detected (`TP`) | Missed (`FN`) | Recall |
| :--- | ---: | ---: | ---: | ---: |
| Incomplete Information | 24 | 11 | 13 | 0.4583 |
| Misinterpretation of #Question# | 76 | 40 | 36 | 0.5263 |

## 5. Artifacts
- Predictions: `C:\Users\Renuka\Desktop\MedVerify-AI\reports\fast_evaluation\fast_200_predictions.jsonl`
- Metrics JSON: `C:\Users\Renuka\Desktop\MedVerify-AI\reports\fast_evaluation\fast_200_metrics.json`
- Chart: `C:\Users\Renuka\Desktop\MedVerify-AI\reports\fast_evaluation\fast_200_comparison.png`