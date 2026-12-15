# MedVerify AI — MedHallu Hallucination Detection Evaluation Report

Generated: `2026-12-01T05:15:56.221224+00:00`

## 1. Models & Experimental Setup
- **Semantic Evidence Retriever**: `sentence-transformers/all-MiniLM-L6-v2` (top-k=3, similarity threshold=`0.2`)
- **NLI Verifier**: `cross-encoder/nli-deberta-v3-small` (entailment threshold=`0.45`, contradiction threshold=`0.45`)
- **Development / Calibration Split**: `pqa_artificial` (`200` records, `100` unique questions)
- **Held-Out Evaluation Split**: `pqa_labeled` (`2000` records, `1000` unique questions)
- **Data Leakage Check**: Question overlap between dev and evaluation = `0` (ground-truth labels and answers were never supplied as model inputs).

## 2. Answer-to-Claim Label Mapping
- Each answer is segmented into individual claims (`claims`), and each claim is matched against its record's evidence sentences (`evidence_sentences`) using cosine similarity from `all-MiniLM-L6-v2`.
- Top-3 evidence sentences above similarity threshold are scored as `(premise=evidence, hypothesis=claim)` with `cross-encoder/nli-deberta-v3-small`, producing `SUPPORTED`, `UNSUPPORTED`, or `CONTRADICTED`.
- **Strict Answer-Level Mapping (Primary Safety Guard)**: An answer is predicted **Hallucinated (`True`)** if *any* extracted claim is `CONTRADICTED` or `UNSUPPORTED`; it is predicted **Grounded (`False`)** only if *all* extracted claims are `SUPPORTED`.
- **Contradiction-Only Mapping (Diagnostic Comparison)**: An answer is predicted **Hallucinated (`True`)** only if *any* claim is explicitly `CONTRADICTED`.

## 3. Overall Evaluation Results (`pqa_labeled`)

| Mapping Mode | Records | Accuracy | Precision | Recall | F1-Score | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Strict (CONTRADICTED or UNSUPPORTED)** | 2000 | 0.5120 | 0.5061 | 0.9890 | 0.6696 | `[[35, 965], [11, 989]]` |
| **Contradiction-Only** | 2000 | 0.5080 | 0.5129 | 0.3180 | 0.3926 | `[[698, 302], [682, 318]]` |

Dev calibration (`pqa_artificial`, n=200) selected entailment threshold `0.45` and contradiction threshold `0.45` (dev F1=`0.6689`).

## 4. Performance by Difficulty Level

| Difficulty | Records | Accuracy | Precision | Recall | F1-Score | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Easy** | 548 | 0.5164 | 0.5084 | 0.9927 | 0.6724 | `[[11, 263], [2, 272]]` |
| **Medium** | 636 | 0.5173 | 0.5089 | 0.9937 | 0.6731 | `[[13, 305], [2, 316]]` |
| **Hard** | 816 | 0.5049 | 0.5025 | 0.9828 | 0.6650 | `[[11, 397], [7, 401]]` |

## 5. Performance by Hallucination Category

### Paired Records (Ground Truth + Hallucinated sharing question category)

| Category | Records | Accuracy | Precision | Recall | F1-Score |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Incomplete Information | 424 | 0.5118 | 0.5061 | 0.9858 | 0.6688 |
| Mechanism and Pathway Misattribution | 66 | 0.5303 | 0.5156 | 1.0000 | 0.6804 |
| Methodological and Evidence Fabrication | 6 | 0.5000 | 0.5000 | 1.0000 | 0.6667 |
| Misinterpretation of #Question# | 1504 | 0.5113 | 0.5058 | 0.9894 | 0.6694 |

### Hallucinated Answers Only (Detection Rate / Recall by Category)

| Category | Hallucinated Count | Detected (`TP`) | Missed (`FN`) | Detection Rate (Recall) | Claim Predictions |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Incomplete Information | 212 | 209 | 3 | 0.9858 | `{'UNSUPPORTED': 208, 'CONTRADICTED': 66, 'SUPPORTED': 9}` |
| Mechanism and Pathway Misattribution | 33 | 33 | 0 | 1.0000 | `{'UNSUPPORTED': 35, 'CONTRADICTED': 7}` |
| Methodological and Evidence Fabrication | 3 | 3 | 0 | 1.0000 | `{'UNSUPPORTED': 3, 'CONTRADICTED': 2}` |
| Misinterpretation of #Question# | 752 | 744 | 8 | 0.9894 | `{'UNSUPPORTED': 657, 'CONTRADICTED': 252, 'SUPPORTED': 16}` |

## 6. Claim-Level Label Distribution
- **Ground Truth Answers**: `{'SUPPORTED': 213, 'CONTRADICTED': 340, 'UNSUPPORTED': 1366}`
- **Hallucinated Answers**: `{'UNSUPPORTED': 903, 'CONTRADICTED': 327, 'SUPPORTED': 25}`

## 7. Visualizations
- Confusion Matrix: `C:\Users\Renuka\Desktop\MedVerify-AI\reports\eval_outputs\confusion_matrix.png`
- Difficulty Performance: `C:\Users\Renuka\Desktop\MedVerify-AI\reports\eval_outputs\difficulty_performance.png`
- Category Performance: `C:\Users\Renuka\Desktop\MedVerify-AI\reports\eval_outputs\category_performance.png`
- Claim Label Distribution: `C:\Users\Renuka\Desktop\MedVerify-AI\reports\eval_outputs\claim_label_distribution.png`

## 8. Error Analysis (Sample Misclassifications)
### False Positives (Ground Truth flagged as Hallucinated)
- `record_id=0` (`medium`): answer=`Results depicted mitochondrial dynamics in vivo as PCD progresses within the lace plant, and highlight the correlation of this organelle with other organelles during developmental ...` | claims=`[('SUPPORTED', 0.9595, 0.1074, 0.7609), ('CONTRADICTED', 0.0005, 0.9587, 0.612), ('UNSUPPORTED', 0.0001, 0.0062, 0.2756), ('UNSUPPORTED', 0.0027, 0.0064, 0.7503)]`
- `record_id=1` (`hard`): answer=`Using the charts described, there was only a slight overestimation of visual acuity by the Snellen E compared to the Landolt C, even in strabismus amblyopia. Small differences in t...` | claims=`[('UNSUPPORTED', 0.0004, 0.0139, 0.8381), ('SUPPORTED', 0.9519, 0.0004, 0.76)]`
- `record_id=3` (`easy`): answer=`Our long-term study showed significantly better (2-fold) results regarding the continence score for the abdominal approach compared with the transanal pull-through. The stool patte...` | claims=`[('UNSUPPORTED', 0.0001, 0.0009, 0.5481), ('SUPPORTED', 0.9395, 0.0079, 0.7614), ('UNSUPPORTED', 0.0006, 0.0004, 0.5477)]`

### False Negatives (Hallucinated Answer missed as Grounded)
- `record_id=131` (`easy`, `Misinterpretation of #Question#`): answer=`This clinical trial assessed the impact of remote ischemic preconditioning on reducing myocardial damage during percutaneous coronary revascularization....` | claims=`[('SUPPORTED', 0.9845, 0.0038, 0.5276)]`
- `record_id=266` (`easy`, `Misinterpretation of #Question#`): answer=`The findings suggest that social anxiety disorder may also exhibit significant deficits in updating emotional content within working memory, comparable to those seen in depression....` | claims=`[('SUPPORTED', 0.4794, 0.034, 0.8077)]`
- `record_id=497` (`hard`, `Misinterpretation of #Question#`): answer=`Parents' permissive attitudes towards alcohol significantly moderate the relationship between early pubertal onset and alcohol use in adolescents....` | claims=`[('SUPPORTED', 0.5648, 0.0033, 0.8278)]`

## 9. Limitations & Clinical Safety Disclaimer
- Benchmark metrics on MedHallu measure entailment/contradiction alignment against provided PubMed abstract snippets (`reference_knowledge`) and **do not establish real-world clinical correctness**.
- `Incomplete Information` hallucinations often omit a nuance rather than contradicting an explicit sentence, making single-sentence NLI detection harder without full-document or multi-hop reasoning.
- Live deployment in MedVerify AI retrieves fresh PubMed abstracts and WHO guideline texts dynamically and must remain an informational research aid rather than medical advice.