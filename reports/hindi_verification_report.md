# MedVerify AI — Hindi Verification Testing Report

Generated: `2026-12-01T13:30:00+05:30`

## 1. Architecture Verified

- **Backend Module**: `backend/translation/hindi_pipeline.py` (`HindiTranslator`, `split_hindi_claims`, `extract_numbers`, `validate_translation_integrity`, `verify_hindi_medical_query`, `HINDI_LABEL_MAP`)
- **Flask Endpoints**: `POST /api/translate` and `POST /api/hindi/verify` in `backend/app.py`
- **Frontend UI**: Language selector (`#lang-select`), Hindi input form, `Switch to English` button, side-by-side Hindi/English claim cards (`.hi-claim-pair`), bilingual flag explanations (`flag_reason`), clickable PubMed/WHO evidence citations, and `Noto Sans Devanagari` font styling across `frontend/index.html`, `frontend/src/App.jsx`, and `frontend/src/App.css`.

---

## 2. Unit & API Test Coverage (`pytest -q backend/test_app.py`)

All 5 Hindi-focused test functions (within the **22 passing** tests in `backend/test_app.py`) passed:

1. **`test_hindi_claim_extraction_preserves_poorna_viram_and_dosages`**:
   - Verified segmentation on Devanagari poorna viram (`।`), double danda (`॥`), and newlines while stripping only list prefixes (`1.`, `2.`) and preserving `500 mg`, `7 दिनों`, and `नहीं लेनी चाहिए`.
2. **`test_hindi_translation_integrity_negation_and_devanagari_dosage`**:
   - Verified valid negation preservation (`नहीं` -> `not`) passes (`integrity_ok=True`).
   - Verified dropped negation (`नहीं` missing in `"Cinnamon cures diabetes."`) fails integrity check.
   - Verified Devanagari digit normalization (`५००` -> `500`) preserves dosages across translation, while dropped numbers (`500`) trigger integrity failure.
3. **`test_hindi_verify_question_translation_and_label_mapping`**:
   - Verified `original_question_hi` and `original_claim_hi` retention, English query translation (`translated_question_en`), LLM Hindi generation, and NLI mapping (`SUPPORTED` -> `समर्थित (Supported)`, `UNSUPPORTED` -> `अपर्याप्त साक्ष्य (Insufficient evidence)`).
4. **`test_hindi_contradiction_empty_evidence_and_translation_failure`**:
   - Verified empty evidence never yields `CONTRADICTED` (enforces `UNSUPPORTED` -> `अपर्याप्त साक्ष्य (Insufficient evidence)` with `flag_reason`).
   - Verified contradicted evidence yields `CONTRADICTED` -> `विरोधाभासी (Contradicted)` with `flag_reason`.
   - Verified `TranslationError` and dropped negation route cleanly to `MANUAL_REVIEW` (`मैनुअल समीक्षा आवश्यक (Manual review required)`) with `manual_review_required=True` and explanatory `flag_reason`.
5. **`test_flask_hindi_and_translate_endpoints`**:
   - Verified `400` validation on empty payloads, `200` verification flow, and `503` error propagation on `TranslationError`.

---

## 3. Live DeBERTa + PubMed + WHO Pipeline Probe

### A. Unconfigured Live Environment Guard
- Request: `POST http://127.0.0.1:5000/api/hindi/verify` with `{"question": "टाइप 2 डायबिटीज में मेटफॉर्मिन की भूमिका क्या है?"}` (no API keys / `LIBRETRANSLATE_URL` set).
- Result: HTTP **`503`**, `{"error": "No translation service is configured. Set OPENAI_API_KEY, GEMINI_API_KEY, or LIBRETRANSLATE_URL."}` (no fabricated answer).

### B. Real Verifier End-to-End Flow (`PubMed` + `WHO` + `models/nli-deberta-v3-small-medverify`)
Using deterministic test Hindi generation and deterministic Hindi-to-English translations strictly in place of missing paid LLM/translation API keys, while executing **real live PubMed retrieval, real `WHOGuidelineRetriever`, and real fine-tuned DeBERTa NLI inference** over HTTP `POST /api/hindi/verify`:

- **Preserved Hindi Question**: `"टाइप 2 डायबिटीज में मेटफॉर्मिन की भूमिका क्या है?"`
- **English Search Translation**: `"What is the role of metformin in type 2 diabetes?"`
- **HTTP Status**: `200`, `summary = {'CONTRADICTED': 0, 'MANUAL_REVIEW': 0, 'SUPPORTED': 1, 'UNSUPPORTED': 2}`

| # | Preserved Original Claim / Verification Role | Label | Method & Confidence | Evidence Citations Returned | Flag Reason |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Metformin `500 mg` first-line therapy claim | `SUPPORTED` (`समर्थित (Supported)`) | `nli` (`0.99`) | `PubMed:37130947`, `PubMed:37397787`, `PubMed:28770321` (clickable URLs) | `प्राप्त PubMed/WHO चिकित्सा साक्ष्य इस दावे का समर्थन करते हैं (Supported by retrieved evidence).` |
| 2 | Insulin never needed claim | `UNSUPPORTED` (`अपर्याप्त साक्ष्य (Insufficient evidence)`) | `nli` (`0.94`) | `WHO:WHO-03` (clickable URL) | `प्राप्त PubMed/WHO साक्ष्य इस दावे की पुष्टि या खंडन करने के लिए अपर्याप्त हैं (Retrieved evidence is neutral/insufficient to verify this claim).` |
| 3 | Cinnamon cures diabetes in 7 days claim | `UNSUPPORTED` (`अपर्याप्त साक्ष्य (Insufficient evidence)`) | `retrieval` (`0.50`) | `[]` | `इस दावे के लिए कोई प्रासंगिक PubMed या WHO साक्ष्य नहीं मिला, इसलिए इसे प्रमाणित नहीं किया जा सका (No relevant PubMed or WHO evidence found).` |

---

## 4. Known Gaps & Operational Limitations

1. **Live Translation & Hindi Generation Keys**: End-to-end unmocked translation/generation requires configuring `OPENAI_API_KEY`, `GEMINI_API_KEY`, or `LIBRETRANSLATE_URL` in `backend/.env`.
2. **Heuristic Integrity Bounds**: `validate_translation_integrity` checks numeric tokens (ASCII + Devanagari) and explicit negation lexicons; complex medical idioms or implicit negations still benefit from clinician review.
3. **Interactive Browser UI Inspection**: Built bundle served cleanly (`http://127.0.0.1:4173/` -> `200`, Vite `✓ built in 505ms`), though live Chrome DevTools automation could not attach (`DevToolsActivePort` absent).
