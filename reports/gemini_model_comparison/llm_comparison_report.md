# Gemini Model Comparison (MedVerify AI)

Evaluated: 2026-12-16T15:35:46.060007+00:00  
Verifier (NLI): `cross-encoder/nli-deberta-v3-small`  
Evidence: live PubMed (NCBI E-utilities) + local WHO guideline passages

| Metric | `gemini-flash-latest`<br>(gemini-3.8-flash) | `gemini-3-flash-preview`<br>(gemini-3-flash-preview) | `gemini-flash-lite-latest`<br>(gemini-3.5-flash-lite) |
|---|---|---|---|
| Questions answered | 20 | 20 | 20 |
| Failed answers | 0 | 0 | 0 |
| Claims extracted | 100 | 120 | 101 |
| ✅ Supported | 4.0% | 5.8% | 7.9% |
| ❌ Contradicted | 7.0% | 1.7% | 3.0% |
| ⚠️ Unsupported | 89.0% | 92.5% | 89.1% |
| Avg. response time | 2.9 s | 1.9 s | 2.2 s |

**How to read this:** *Supported* = a retrieved PubMed/WHO sentence entails the claim. *Contradicted* = a retrieved sentence conflicts with it (needs a human look: the NLI model can mistake a related-but-different finding for a contradiction). *Unsupported* = no retrieved sentence clearly confirmed or refuted it; this is **not** the same as false.
