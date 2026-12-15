# MedVerify AI — Shared Evidence Verification Comparison (GPT vs. Gemini)

Generated: `2026-12-01T09:19:05.140005+00:00`

## 1. Shared Verification Pipeline Configuration
- **Benchmark Questions File**: `C:\Users\Renuka\Desktop\MedVerify-AI\datasets\llm_comparison\medical_questions.json` (`20` questions)
- **Responses Input File**: `C:\Users\Renuka\Desktop\MedVerify-AI\datasets\llm_comparison\raw_responses.jsonl`
- **Claim Extraction**: Shared `backend.claim_extraction.split_claims` (non-destructive medical normalizer + sentence segmentation)
- **Evidence Sources**: Shared `EvidenceRetriever` (live PubMed ESearch/EFetch + local WHO guidelines index)
- **Semantic Retrieval**: `sentence-transformers/all-MiniLM-L6-v2` (with TF-IDF fallback if unavailable)
- **NLI Verifier**: `C:\Users\Renuka\Desktop\MedVerify-AI\models\nli-deberta-v3-small-medverify`

> [!IMPORTANT]
> **Evidence-Support Rate != Clinical Accuracy**: The percentages below measure how often extracted claims are supported, contradicted, or left unsupported by retrieved PubMed abstracts and WHO guideline excerpts. High evidence support does not replace clinician review or establish individualized medical accuracy.

## 2. Per-Provider Verification Comparison

| Metric | OpenAI (`openai`) | Google Gemini (`gemini`) |
| :--- | ---: | ---: |
| Models Observed | N/A | N/A |
| Questions in Input | 20 | 20 |
| Questions Successfully Answered | 0 | 0 |
| Questions Failed (API / Missing Key) | 20 | 20 |
| Answers Verified | 0 | 0 |
| Total Extracted Claims | 0 | 0 |
| Supported Claims | 0 | 0 |
| Contradicted Claims | 0 | 0 |
| Unsupported / Neutral Claims | 0 | 0 |
| Supported Claim % | 0.00% | 0.00% |
| Contradicted Claim % | 0.00% | 0.00% |
| Unsupported Claim % | 0.00% | 0.00% |
| Average Response Time (ms) | N/A | N/A |

## 4. Saved Output Files
- Claim-level results JSONL: `C:\Users\Renuka\Desktop\MedVerify-AI\reports\llm_comparison\claim_verification_results.jsonl`
- Comparison metrics JSON: `C:\Users\Renuka\Desktop\MedVerify-AI\reports\llm_comparison\comparison_metrics.json`
- Comparison report Markdown: `C:\Users\Renuka\Desktop\MedVerify-AI\reports\llm_comparison\llm_comparison_report.md`