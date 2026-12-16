# MedVerify AI: The Guide Book

*A plain-language walkthrough of what this project does, how it works, what was broken, and how to run it.*

---

## Your Hook (say this first when presenting)

> **"Every day, millions of people ask AI chatbots about their health. The chatbot never says 'I don't know.' It always sounds sure, even when it's wrong.**
> **So who checks the chatbot?**
> **MedVerify AI does. It reads every sentence the AI writes, finds the real medical research behind it, and marks each one ✅ true, ❌ false, or ⚠️ unproven, with the source to prove it."**

**One-line version:** *"MedVerify AI is a fact-checker for medical chatbots: it catches AI's confident lies before they reach a patient."*

**Hindi version:** *"AI डॉक्टर जैसा बोलता है, पर हमेशा सही नहीं होता। MedVerify AI हर जवाब को असली मेडिकल रिसर्च से जाँचता है।"*

---

## Problem Statement, in depth (PS-03: Hallucination Guard for Medical Chatbot Answers)

### 1. The problem in one sentence
Large Language Models (ChatGPT, Gemini…) produce medical answers that sound authoritative but **sometimes contain false or invented facts (hallucinations)**, and ordinary users **have no way to tell which sentences are true**.

### 2. Why it happens
- An LLM is a **next-word predictor**, not a medical database. It writes what *sounds* likely, not what is *proven*.
- It doesn't show **sources**, so you can't check it.
- It mixes true and false sentences **in the same paragraph**. One wrong dose or one wrong "yes" inside five correct sentences is very hard to spot.
- It is **equally confident** when right and when wrong.

### 3. Why it's dangerous in medicine specifically
| Kind of hallucination | Example | Possible harm |
|---|---|---|
| Wrong treatment | "Antibiotics cure viral colds" | Antibiotic resistance, side effects |
| Wrong dose | "Take 4 g paracetamol every 4 hours" | Liver damage |
| Missing warning | Omits "not for pregnant women" | Harm to mother or baby |
| Invented fact | Fake study or fake statistic | False trust, wrong decisions |
| Negation flip (especially in translation) | "Do **not** take" becomes "take" | Opposite of the correct advice |

### 4. Who suffers most
- **Patients and families** searching late at night with no doctor available.
- **Rural and non-English users** (e.g. Hindi speakers). Translation adds a *second* chance for errors, and fewer people there can cross-check English research.
- **Health workers and students** who use AI as a quick reference.

### 5. What's missing today
- Chatbots give **no claim-by-claim check** and **no citations**.
- Existing fact-checkers are mostly **English-only** and **general-purpose**, not medical.
- There's **no simple way to compare** which AI (GPT vs Gemini) hallucinates more on medical questions.

### 6. What a solution must do (our requirements)
1. **Break** an answer into individual checkable claims.
2. **Find real evidence** for each claim from trusted sources (PubMed research and WHO guidelines), not from another chatbot.
3. **Judge** each claim: Supported / Contradicted / Unsupported.
4. **Show proof**: the evidence sentence and a link (PMID / WHO).
5. **Correct** the answer and keep only the safe, proven parts.
6. **Be safe when unsure**: never call something "proven" without evidence, and flag risky translations for a human.
7. **Support Hindi**, so it isn't only for English speakers.
8. **Measure**: benchmark GPT vs Gemini on the same 20 questions.

### 7. How MedVerify AI answers each requirement
| Requirement | MedVerify feature |
|---|---|
| Break into claims | `claim_extraction/` sentence splitter |
| Real evidence | Live PubMed search and WHO guideline search |
| Judge | DeBERTa NLI model (fine-tuned on medical claim–evidence pairs) |
| Show proof | Evidence sentence, PMID, title, year and URL on every claim card |
| Correct | `corrected_answer()` keeps supported claims and replaces contradicted ones |
| Safe when unsure | No model or no evidence means UNSUPPORTED, never a guess. Translation number or negation check means MANUAL_REVIEW |
| Hindi | Hindi pipeline with bilingual labels |
| Measure | GPT vs Gemini 20-question dashboard |

### 8. Success looks like
A user pastes any chatbot answer and, within seconds, sees **every sentence colour-coded with a real source**, plus a corrected, safer answer.

---

## Chapter 0: The story

It's 11 p.m. Priya's mother has a fever and a sore throat. Priya opens a chatbot and asks: *"Should she take antibiotics?"*

The chatbot replies at once, calm and confident:

> "Yes, antibiotics will cure a viral sore throat quickly. Take amoxicillin for 3 days."

It sounds like a doctor, but it's **wrong**. Antibiotics do nothing against viruses, and taking them when they aren't needed helps create drug-resistant bacteria.

AI chatbots sometimes invent facts and state them confidently. This is called **hallucination**. In most topics it's annoying. In medicine it can hurt people.

**MedVerify AI is a fact-checker that sits between the chatbot and Priya.** It takes the chatbot's answer, breaks it into individual statements, looks each one up in real medical research (PubMed) and WHO guidelines, and labels each statement:

| Label | Meaning | Shown as |
|---|---|---|
| `SUPPORTED` | Real evidence agrees with it | ✅ |
| `CONTRADICTED` | Real evidence says the opposite | ❌ |
| `UNSUPPORTED` | No good evidence found either way | ⚠️ |

It then writes a **corrected answer** with citations (PubMed IDs and WHO references).

So instead of *"Yes, antibiotics will cure it"*, Priya sees:
❌ *"Antibiotics cure viral sore throat"*, CONTRADICTED by evidence, followed by the evidence sentence and a link to the paper.

---

## Chapter 1: The project in one picture

```
 User question + chatbot answer
            │
            ▼
 ┌────────────────────────┐
 │ 1. Claim extraction    │  Split the answer into short factual sentences ("claims")
 └──────────┬─────────────┘
            ▼
 ┌────────────────────────┐
 │ 2. Evidence retrieval  │  For each claim: search PubMed (live, internet)
 │                        │  + search local WHO guideline text
 └──────────┬─────────────┘
            ▼
 ┌────────────────────────┐
 │ 3. Ranking             │  Pick the 3 evidence sentences most similar to the claim
 │                        │  (sentence-transformers, or TF-IDF if not installed)
 └──────────┬─────────────┘
            ▼
 ┌────────────────────────┐
 │ 4. NLI judge           │  An AI model (DeBERTa) reads "evidence ⇄ claim" and decides:
 │                        │  entails → SUPPORTED, contradicts → CONTRADICTED, else UNSUPPORTED
 └──────────┬─────────────┘
            ▼
 ┌────────────────────────┐
 │ 5. Corrected answer    │  Keep supported claims, replace contradicted ones with
 │                        │  the evidence, add citations and a "not medical advice" note
 └────────────────────────┘
```

**NLI** stands for *Natural Language Inference*: "Given sentence A, is sentence B true, false, or can't tell?" That is the core judgement the project depends on.

### Three extra features on top

1. **Generate and verify.** Instead of pasting an answer, you can ask GPT (OpenAI) or Gemini (Google) to answer, and MedVerify checks the answer straight away.
2. **Hindi support.** Ask in Hindi. The question and claims are translated to English (the judge model only understands English), verified, and the labels come back in Hindi (e.g. `समर्थित (Supported)`). If translation could change a number (dose) or flip a negation ("नहीं" = "not"), the claim is flagged **MANUAL_REVIEW** instead of being trusted.
3. **GPT vs Gemini benchmark.** 20 fixed medical questions (TB, dengue, diabetes, vaccines…) go to both AIs. Every answer is fact-checked, and the dashboard shows which AI hallucinated more.

---

## Chapter 2: The folders, explained simply

| Folder | What lives there | Simple meaning |
|---|---|---|
| `backend/app.py` | Flask web server | The "front desk" that receives requests from the website |
| `backend/claim_extraction/` | Sentence splitter | Cuts an answer into claims |
| `backend/evidence_retrieval/` | PubMed + WHO search | The "librarian" |
| `backend/verification/` | Similarity + NLI + correction | The "judge" |
| `backend/llm_providers/` | OpenAI + Gemini clients | Calls the chatbots (**needs API keys**) |
| `backend/translation/` | Hindi ⇄ English | The "interpreter" |
| `backend/evaluation/` | Metrics, charts, GPT-vs-Gemini comparison | The "report card" |
| `backend/test_app.py` | 24 automated tests | Checks everything works, with no internet or paid calls |
| `frontend/` | React website (Vite) | What the user sees in the browser |
| `scripts/` | Download datasets, fine-tune model, run benchmarks | One-off research tools |
| `reports/` | Results of past runs | Saved evidence of what was tested |
| `datasets/` | Benchmark questions and downloaded research datasets | Mostly downloaded locally, not stored in git |
| `models/` | Fine-tuned DeBERTa judge | Not stored in git; the code falls back to the public base model |

---

## Chapter 3: The problems, in depth

When I cloned the repo and ran its own tests, **5 of the 24 tests failed**, and one whole feature could not work. Here is each problem, why it happened, and what I changed.

### Problem 1: The GPT vs Gemini benchmark file was never uploaded (the big one)

**Symptom.** The "LLM Comparison" page had no questions, and running the benchmark crashed with
`FileNotFoundError: datasets/llm_comparison/medical_questions.json`.

**Why.** `.gitignore` contained `/datasets/`, which tells git to skip the entire `datasets` folder. That rule was meant to keep huge downloaded datasets (hundreds of MB) out of GitHub. It also caught the small, hand-written 20-question file that the app needs. It existed on the author's computer, so everything worked for them, but it never reached GitHub.

**Fix.**
- Rebuilt `datasets/llm_comparison/medical_questions.json`. All 20 questions, IDs and categories were recovered word-for-word from the saved results in `reports/llm_comparison/claim_verification_results.jsonl`.
- Added the fields the code expects: `benchmark_name`, `version`, `generation_instruction` (the instruction sent to GPT/Gemini), `temperature`, `max_tokens`.
- Changed `.gitignore` so this one file is committed while the big datasets stay ignored.

> ⚠️ The original `generation_instruction` text was lost, so I wrote a sensible one: *answer in 4–6 short factual sentences, consistent with WHO guidelines*. You can change it in the JSON file.

### Problem 2: Both AI providers were failing in the author's last run

The saved report shows **0 out of 40** answers succeeded:

| Provider | Error | Real cause |
|---|---|---|
| OpenAI `gpt-4o-mini` | HTTP 429 `credit_balance_exhausted` | The OpenAI account had **no billing credits**. This isn't a code bug: the account needs money added. |
| Gemini `gemini-2.5-flash` | HTTP 404 "no longer available to new users" | **Google retired that model.** The code still asked for it. |

**Fix.** Changed the default Gemini model to `gemini-flash-latest`, an alias that Google keeps pointed at the current Flash model, so it shouldn't go out of date again. Also updated `.env.example` (which had a different, mismatched model name) and the README.

### Problem 3: The web server crashed on startup without a charting library

**Why.** `evaluation/metrics.py` imported `matplotlib` (a chart-drawing library) on its very first line. `app.py` imports that file, so the whole API server refused to start if matplotlib was missing, even though charts are only drawn by offline report scripts.

**Fix.** matplotlib is now imported only inside the function that draws charts.

### Problem 4: Same issue with the Hugging Face `datasets` library

`evaluation/nli_dataset.py` imported `datasets.load_from_disk` at the top, so even small helper functions couldn't be used without that large library. It's now imported only where it's actually used.

### Problem 5: The README promised a fallback that doesn't exist

The README said that without `transformers`, the app would use "lexical scoring". It doesn't. The code **deliberately** marks every claim `UNSUPPORTED` (`method: nli_unavailable`) when the judge model isn't installed, because guessing is unsafe in medicine.

**What this means for you:** if you skip installing `torch` + `transformers`, the app runs, but **every claim shows ⚠️ UNSUPPORTED**. That isn't a bug in your setup. You need the full `requirements.txt`. I corrected the README.

### Problem 6: Packages that couldn't be installed together

`spacy<3.8` needs NumPy 1, but the current `pyarrow`/`datasets` need NumPy 2, so `sentence-transformers` crashed on import. **Fix:** allow `spacy` 3.8, which works with NumPy 2.

### Problem 7: Gemini answers were cut off mid-sentence

Newer Gemini models "think" before answering, and that thinking uses up the same token budget as the answer. With a 300-token limit, only 12 tokens were left for the actual answer ("The primary first-line medication for type 2 diabetes is"). **Fix:** thinking is turned off by default (adjustable with `GEMINI_THINKING_BUDGET` in `.env`).

### Problem 8: Chatbot formatting was confusing the claim splitter

Gemini answers use Markdown: `**bold headings**`, `*` bullets, "Treatment includes:" lead-ins. The splitter glued headings onto the next sentence (e.g. "**Severe Dengue Treatment** Severe dengue is…"), producing garbage claims. **Fix:** Markdown is removed and each line is split separately. Headings and lead-in lines are dropped, and doses like "500 mg" are kept.

### Problem 9: PubMed found nothing for most claims

The search joined about 13 words (including "how", "treated", "standard", "used") and PubMed requires **every** word to match, so most claims got **0 papers** and were marked unsupported for lack of evidence. **Fix:** a search ladder. Try the strict search first. If it finds nothing, keep the question's topic (e.g. "dengue") and allow **any** claim word to match. Last, allow any claim word at all.
**Effect on a real Gemini dengue answer:** claims with evidence went from **1 of 14 to 14 of 14**.

### Problem 10: The judge marked true claims as "contradicted" (the most important fix)

**Symptom.** In the first model comparison, 12–22% of claims were "contradicted", including obvious truths like *"Smoking is the main risk factor for COPD"*.

**Why.** Each claim is compared with its top 3 evidence sentences. The old code took the **highest "contradiction" score from any of the 3**. AI judges often say "contradiction" when two sentences are simply **unrelated**. In one case a heart-attack claim was "contradicted" by a sentence about **childhood migraines**. So one off-topic sentence was enough to brand a true claim as false.

**Fix.** Each evidence sentence is now judged on its own. A contradiction only counts if:
1. the sentence is **on the same topic** (similarity ≥ 0.4), **and**
2. the conflict holds **in both directions** (evidence vs claim *and* claim vs evidence), **or** the claim makes an absolute negative statement ("never", "not") that the evidence doesn't share.

Known true contradictions ("antibiotics cure colds", "aspirin for dengue", "vaccines cause autism", "insulin is never needed") are still caught. False alarms dropped from **51 to 12**.

### Problem 11: One provider's error stopped the whole comparison

When OpenAI refused (no credits), the entire GPT-vs-Gemini run crashed and Gemini never ran. The cause: the error types were imported twice under two different names (`backend.llm_providers` vs `llm_providers`), so Python treated them as different errors and the safety net missed them. **Fix:** one import path. A failing provider is now recorded as failed and the run continues.

### Problem 12: Some Gemini models reject the "thinking off" setting

`gemini-flash-lite-latest` returns HTTP 400 for it. **Fix:** if a model refuses it, the request is retried without it.

### Result

```
Before:  5 failed, 19 passed   (plus server crash on partial install)
After:  24 passed
```

I also tested the real running app with your Gemini key: Gemini generates answers and MedVerify checks them against live PubMed. In the website example, "Metformin is first-line" came out ✅ Supported, "Insulin is never needed" ❌ Contradicted and "Cinnamon tea cures diabetes in a week" ⚠️ Unsupported, each with real PubMed citations. After the Problem 10 fix all 24 tests still pass.

---

## Chapter 3½: Model Comparison results (real run, 16 Dec 2026)

**Why Gemini only?** The OpenAI key is valid but the account has **no credits**, so GPT refuses every request. Instead we compared **three Gemini models** on the same 20 medical questions (TB, dengue/malaria, diabetes, hypertension, nutrition, vaccines, respiratory, heart, symptoms, prevention). GPT was removed from the website. If you add OpenAI credits later, the GPT endpoints still exist in the backend.

| | **Gemini 3.8 Flash** | **Gemini 3 Flash Preview** | **Gemini 3.5 Flash-Lite** |
|---|---|---|---|
| Role | Newest full model | Previous generation | Small, fast, cheap |
| Questions answered | 20 / 20 | 20 / 20 | 20 / 20 |
| Claims checked | 100 | 120 | 101 |
| ✅ Supported | 4.0% (4) | 5.8% (7) | **7.9% (8)** |
| ❌ Contradicted (flagged) | 7.0% (7) | **1.7% (2)** | 3.0% (3) |
| ⚠️ Unsupported | 89.0% | 92.5% | 89.1% |
| Avg. response time | 2.9 s | **1.9 s** | 2.2 s |

### What this means, in plain words

1. **All three models answered every question.** No failures, no cut-off answers.
2. **None of them was caught confidently stating something dangerous.** We read every ❌ flagged claim by hand (12 in total). About 2 are real disagreements in the research, e.g. a study reporting that beta2-agonist inhalers can *worsen* asthma in some patients. The rest are still the judge being too strict (e.g. "smoking causes COPD" is true). So **❌ means "a human should look at this"**, not "proven false".
3. **Gemini 3 Flash Preview had the fewest flags (1.7%) and was fastest (1.9 s).** It also wrote the most checkable claims (120).
4. **Flash-Lite had the most confirmed claims (7.9%)**, despite being the smallest model.
5. **Most claims are ⚠️ "unsupported", and that is not because they are wrong.** Every claim found PubMed evidence, but research abstracts rarely restate textbook facts word for word ("TB spreads through the air"), so the general-purpose judge rarely says "confirmed". This is the project's main limitation. The **fine-tuned medical judge** (`models/nli-deberta-v3-small-medverify`, not included in the repo) was built to fix exactly this.

**Bottom line:** the differences between the three models are **small**. On evidence alone, no model clearly hallucinates more than another. The tool's real value shows on individual claims: green ones come with a PubMed citation you can open, and red ones point a doctor to exactly what to double-check.

### Real examples from the run

| Model | Claim | Result | Evidence (PubMed) |
|---|---|---|---|
| 3 Flash Preview | "The intensive phase is a 2-month regimen of isoniazid, rifampicin, ethambutol and pyrazinamide." | ✅ | "Standard management… includes rifampicin, isoniazid, ethambutol and pyrazinamide" (PMID 31641790) |
| 3.8 Flash | "Dengue is caused by a virus, while malaria is caused by the Plasmodium parasite." | ✅ | PMID 38251359 |
| 3.8 Flash | "Typical heart-attack signs include chest pain or discomfort…" | ✅ | "Typical heart attack features include chest pain that feels like pressure or squeezing…" (PMID 38736095) |
| 3.8 Flash | "Quick-relief bronchodilators (beta2-agonists) rapidly relax airway muscle…" | ❌ flagged | "Beta2 agonists increase the severity of asthma through enhanced bronchial hyperresponsiveness…" (PMID 32482150). A real research tension worth a human look |

### How to see it in the website

Open **Model Comparison** in the top menu. You'll see one card per model, bar charts, and a table of all 20 questions. Click **Inspect** on any question to see each model's claims with their evidence and PubMed links. **Run comparison** re-runs everything (about 30 minutes, mostly PubMed searches).

---

## Chapter 4: The API keys, and where they go

All secrets go in **`backend/.env`** (already created for you, and git-ignored so it never gets uploaded). **Never put keys in `frontend/.env`**: anything in the frontend is visible to every website visitor.

| Key | Needed? | What it unlocks | Where to get it |
|---|---|---|---|
| `OPENAI_API_KEY` | One of these two | GPT answers, Hindi translation | platform.openai.com → API keys (account needs credits) |
| `GEMINI_API_KEY` | One of these two | Gemini answers, Hindi translation | aistudio.google.com → Get API key (free tier available) |
| `NCBI_EMAIL` | Recommended | Polite identification to PubMed | Your email |
| `NCBI_API_KEY` | Optional | PubMed limit goes from 3 to 10 requests/second | ncbi.nlm.nih.gov → Account settings → API Key Management |

**What works without any key?** Pasting an English answer and verifying it (`/api/verify`). PubMed needs no key. Generating answers, the benchmark and Hindi translation need at least one AI key.

`frontend/.env` holds only `VITE_API_URL=http://localhost:5000`, which is where the website finds the backend. It's not a secret.

---

## Chapter 5: How to run it

```powershell
# 1) Backend (from the project folder)
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt      # big: includes torch (~1-2 GB)
cd backend
python app.py                                 # http://localhost:5000
```

```powershell
# 2) Frontend (second terminal)
cd frontend
npm install
npm run dev                                   # open the URL it prints
```

```powershell
# 3) Tests (no internet or paid calls needed)
.\.venv\Scripts\python -m pytest -q backend\test_app.py
```

> Note on Python version: `spacy<3.8` in requirements may not install on Python 3.14. You have **Python 3.11** installed too. If the install fails, recreate the venv with `py -3.11 -m venv .venv`.

The first verification is slow because the DeBERTa judge model (~500 MB) downloads from Hugging Face once.

---

## Chapter 6: Honest limitations

- **It's a research or hackathon prototype, not a doctor.** UNSUPPORTED doesn't mean false, only that no evidence was found.
- **The judge is only as good as the search.** If PubMed returns off-topic papers, good claims can come out UNSUPPORTED.
- **Translation can drift.** Hindi idioms and Hinglish may lose meaning, which is why risky claims go to MANUAL_REVIEW.
- **The fine-tuned model isn't in the repo.** Without `models/nli-deberta-v3-small-medverify/`, the public base model `cross-encoder/nli-deberta-v3-small` is used. It's a little less tuned to medicine.

---

### Back to Priya

With MedVerify running, Priya's chatbot answer comes back with a red ❌ on "antibiotics cure viral sore throat", a sentence from a real study explaining why, and a link she can show her doctor. That's the whole point of the project: **don't stop people asking AI, but make sure the AI shows its evidence.**
