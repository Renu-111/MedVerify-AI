# MedVerify AI (PS-03): Hallucination Guard for Medical Chatbot Answers

MedVerify AI decomposes LLM-generated medical answers into individual claims, retrieves live biomedical evidence from PubMed (NCBI E-utilities) and local WHO guideline passages, ranks passages using semantic similarity, and classifies each claim as `SUPPORTED`, `UNSUPPORTED`, or `CONTRADICTED` using a pretrained Natural Language Inference (NLI) model (with lexical/TF-IDF fallback when transformer packages are not installed).

## Project Structure

```text
MedVerify-AI/
├── datasets/
│   ├── medhallu/                  # UTAustin-AIHealth/MedHallu (pqa_artificial + pqa_labeled)
│   ├── pubmedqa/                  # PubMedQA PQA-L / PQA-U
│   ├── medqa/                     # MedQA USMLE dataset
│   ├── who_guidelines/            # Collected WHO publications & extracted text
│   ├── llm_comparison/
│   │   └── medical_questions.json # Fixed 20-question GPT vs. Gemini medical benchmark
│   └── processed/                 # Standardized evaluation JSONL files
├── models/
│   └── nli-deberta-v3-small-medverify/ # Fine-tuned medical NLI DeBERTa checkpoint
├── backend/
│   ├── app.py                     # Flask API server
│   ├── .env.example               # Backend environment variable template
│   ├── requirements.txt           # Python dependencies
│   ├── test_app.py                # Backend unit & API test suite (22 tests)
│   ├── claim_extraction/          # spaCy + regex English claim splitting
│   ├── evidence_retrieval/        # PubMed ESearch/EFetch + WHO guideline retriever
│   ├── llm_providers/             # OpenAI GPT & Google Gemini modular services
│   ├── translation/               # Hindi-to-English medical translator & integrity checks
│   ├── evaluation/                # Shared LLM comparison & evaluation metrics
│   └── verification/              # Sentence-Transformer/TF-IDF similarity + NLI + correction
├── frontend/                      # React + Vite web UI (English/Hindi verify + LLM Comparison)
├── scripts/
│   ├── download_datasets.py       # Download MedHallu, PubMedQA, MedQA, and WHO guidelines
│   ├── inspect_datasets.py        # Inspect schemas, counts, missing/duplicates, samples
│   ├── prepare_datasets.py        # Export evaluation-ready JSONL files into datasets/processed/
│   ├── run_llm_benchmark.py       # Run 20-question medical benchmark on GPT and Gemini
│   └── compare_llm_answers.py     # Verify & compare saved GPT vs. Gemini benchmark answers
└── reports/
    ├── final_testing_report.md             # Complete end-to-end project audit & test results
    ├── hindi_verification_report.md        # Hindi pipeline & live verifier test report
    ├── llm_comparison/llm_comparison_report.md # GPT vs. Gemini comparison report
    ├── fast_evaluation/fast_evaluation_report.md # Preliminary 200-record DeBERTa eval
    ├── model_evaluation_report.md          # Zero-shot MedHallu baseline report
    └── dataset_report.md                   # Dataset & WHO guideline inspection report
```

## Setup & Dataset Scripts

1. **Install Python dependencies**:
   ```bash
   pip install -r backend/requirements.txt
   # Optional for spaCy English sentencizer model:
   python -m spacy download en_core_web_sm
   ```

2. **Download datasets and WHO guidelines**:
   ```bash
   python scripts/download_datasets.py
   # Optional flags:
   #   --include-pqa-artificial   Also download PubMedQA PQA-A (~211k rows, ~233 MB)
   #   --who-max-docs 20          Fetch up to 20 WHO guideline items
   #   --force                    Re-download cached datasets
   ```

3. **Inspect downloaded datasets & generate `reports/dataset_report.md`**:
   ```bash
   python scripts/inspect_datasets.py --write-report
   ```

4. **Prepare separate evaluation files in `datasets/processed/`**:
   ```bash
   python scripts/prepare_datasets.py
   ```

5. **Run the 20-question GPT vs. Gemini medical benchmark & shared verification comparison**:
   ```bash
   python scripts/run_llm_benchmark.py
   python scripts/compare_llm_answers.py
   ```

## Run the Web Application Locally

```bash
# Backend
cd backend
cp .env.example .env                # set OPENAI_API_KEY and/or GEMINI_API_KEY here (never in frontend/.env)
export NCBI_EMAIL=you@example.com   # recommended by NCBI; NCBI_API_KEY optional
python app.py                       # http://localhost:5000

# Backend tests (PubMed and LLM APIs mocked, no network or paid calls needed)
pytest -q backend/test_app.py

# Frontend (new terminal)
cd frontend
cp .env.example .env
npm install
npm run dev
```

## LLM Provider Configuration (`backend/.env`)

- Copy `backend/.env.example` to `backend/.env` (`.env` files are excluded via `.gitignore`).
- Set `OPENAI_API_KEY` and/or `GEMINI_API_KEY` in `backend/.env` or your shell environment.
- Optional model & reliability settings: `OPENAI_MODEL` (default `gpt-4o-mini`), `GEMINI_MODEL` (default `gemini-flash-latest`; `gemini-2.5-flash` has been retired by Google), `LLM_TIMEOUT_SECONDS` (default `30`), `LLM_MAX_RETRIES` (default `2`).
- Hindi translation settings: `TRANSLATION_PROVIDER` (`auto` by default, or `openai`, `gemini`, `libretranslate`) and optional `LIBRETRANSLATE_URL` (used when `TRANSLATION_PROVIDER` is `libretranslate` or as fallback when LLM keys are not configured).

## API Endpoints

- `GET /api/health`
- `POST /api/extract-claims` (`{answer}`)
- `GET /api/search-pubmed?q=&n=`
- `GET /api/search-who?q=&n=`
- `GET /api/llm/providers` (lists providers, default models, and boolean `configured` flags)
- `POST /api/generate` (`{question, provider, model?, temperature?, max_tokens?, verify?}`)
- `POST /api/generate/openai` (`{question, model?, temperature?, max_tokens?, verify?}`)
- `POST /api/generate/gemini` (`{question, model?, temperature?, max_tokens?, verify?}`)
- `POST /api/verify` (`{question, answer}`)
- `POST /api/translate` (`{text, source_lang?, target_lang?}`)
- `POST /api/hindi/verify` (`{question, answer?, provider?, model?}`)
- `GET /api/llm/comparison` (returns saved comparison metrics and claim-level records without triggering paid API calls)
- `POST /api/llm/comparison/run` (executes benchmark generation and/or shared verification)
- `GET /api/llm/comparison/status` (live progress status for background benchmark comparison runs)
- `GET /api/llm/comparison/report?format=md|json` (downloadable GPT vs. Gemini comparison report)

## Hindi Verification Workflow & Translation Limitations

- Because the fine-tuned DeBERTa NLI checkpoint (`models/nli-deberta-v3-small-medverify`) was trained on English medical claim–evidence pairs, Hindi queries (`POST /api/hindi/verify`) preserve `original_question_hi` and every `original_claim_hi`, translate the question and extracted Hindi claims (splitting on `।`, `॥`, `.`, `!`, `?`, and newlines) into English, retrieve English PubMed and WHO evidence, and map NLI outputs to bilingual labels:
  - `SUPPORTED` -> `समर्थित (Supported)`
  - `CONTRADICTED` -> `विरोधाभासी (Contradicted)`
  - `UNSUPPORTED` -> `अपर्याप्त साक्ष्य (Insufficient evidence)`
  - `MANUAL_REVIEW` -> `मैनुअल समीक्षा आवश्यक (Manual review required)`
- **Integrity safeguards & limitations**:
  - `validate_translation_integrity` checks that Devanagari/ASCII numbers (e.g., dosages like `500` or `५००`) and explicit negation polarity (`नहीं`, `कभी नहीं`, `बिना`, `रहित`, `मना`, `निषेध`, `अनुपस्थित`, `अप्रभावी`, `न`, `मत` vs. English markers such as `no`, `not`, `never`, `without`, `avoid`, `contraindicated`, `ineffective`, `cannot`) are not dropped or inverted during translation. Claims failing translation or integrity checks are flagged `MANUAL_REVIEW` rather than verified silently.
  - Complex Hindi medical idioms, mixed Hinglish spellings, or implicit negations not caught by token heuristics can still exhibit semantic drift under machine translation; manual clinician review is recommended whenever clinical stakes are high.
  - Claims with no retrieved PubMed or WHO evidence are marked `UNSUPPORTED` (`अपर्याप्त साक्ष्य (Insufficient evidence)`) and are never classified as `CONTRADICTED` simply due to missing evidence.

## Evaluation vs. Live Evidence Separation

- **MedHallu**, **PubMedQA**, and **MedQA** are stored offline for hallucination-detection benchmarking, threshold calibration, and error analysis. Their ground-truth answers are **never** treated as live medical evidence during runtime verification.
- Live runtime verification queries **PubMed (NCBI E-utilities ESearch + EFetch)** and searches extracted **WHO publication/guideline text** (`datasets/who_guidelines/`), returning verifiable citations (`PMID`, title, year, and URL).

## Notes

- Without `sentence-transformers`, evidence ranking falls back to `scikit-learn` TF-IDF. Without `transformers` + `torch`, there is NO verification model: every claim is returned as `UNSUPPORTED` with `method: "nli_unavailable"` (a deliberate safety guard). Install the full `requirements.txt` for real results.
- MedVerify AI is a research/hackathon prototype and does not provide medical advice.
