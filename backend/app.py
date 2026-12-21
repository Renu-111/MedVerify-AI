"""MedVerify AI backend: claim extraction, PubMed & WHO retrieval, claim verification, LLM generation."""

from __future__ import annotations

import json
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import requests
from flask import Flask, Response, jsonify, request
from flask_cors import CORS

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
for _p in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from dotenv import load_dotenv

    load_dotenv(BACKEND_DIR / ".env", override=False)
    load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:
    pass

from claim_extraction import split_claims
from evaluation.llm_comparison import verify_and_compare_llm_answers
from evidence_retrieval import WHOGuidelineRetriever, best_sentences, keywords, pubmed_search
from evidence_retrieval.pubmed import pubmed_search_for_claim
from llm_providers import LLMError, ProviderManager
from translation import (
    DEFAULT_NLLB_MODEL,
    DEFAULT_WHISPER_MODEL,
    LANG_BY_CODE,
    SUPPORTED_LANGUAGES,
    HindiTranslator,
    OfflineASRError,
    OfflineTranslationError,
    OfflineTranslator,
    TranslationError,
    detect_language_offline,
    is_nllb_cached,
    is_whisper_cached,
    transcribe_audio_offline,
    validate_translation_integrity,
    verify_hindi_medical_query,
    verify_multilingual_answer,
)
from verification import (
    compute_verification_status,
    corrected_answer,
    load_nli,
    plain_language_corrected_answer,
)
from verification import verify_claim as _verify_claim_impl

app = Flask(__name__)
_raw_cors = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
if "*" not in _raw_cors:
    for _dev_origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
        if _dev_origin not in _raw_cors:
            _raw_cors.append(_dev_origin)
CORS(app, resources={r"/api/*": {"origins": _raw_cors or "*"}})

_who_retriever: WHOGuidelineRetriever | None = None
_provider_manager: ProviderManager | None = None
_comparison_lock = threading.Lock()
_comparison_job: dict = {
    "running": False,
    "phase": "idle",
    "completed": 0,
    "total": 0,
    "message": "",
    "error": None,
    "started_at": None,
    "finished_at": None,
}

LLM_QUESTIONS_PATH = PROJECT_ROOT / "datasets" / "llm_comparison" / "medical_questions.json"
LLM_RESPONSES_PATH = PROJECT_ROOT / "datasets" / "llm_comparison" / "raw_responses.jsonl"
LLM_COMPARE_DIR = PROJECT_ROOT / "reports" / "llm_comparison"


def get_who_retriever() -> WHOGuidelineRetriever:
    global _who_retriever
    if _who_retriever is None:
        _who_retriever = WHOGuidelineRetriever()
    return _who_retriever


def get_provider_manager() -> ProviderManager:
    global _provider_manager
    if _provider_manager is None:
        _provider_manager = ProviderManager()
    return _provider_manager


def verify_claim(claim: str, arts: list[dict], who_passages: list[dict] | None = None):
    """Delegate claim verification while honoring module-level `load_nli` overrides."""
    return _verify_claim_impl(claim, arts, who_passages=who_passages, nli_loader=load_nli)


def _run_verification_pipeline(question: str, answer: str) -> tuple[dict | None, tuple[dict, int] | None]:
    claims = split_claims(answer)
    if not claims:
        return None, ({"error": "No verifiable claims found in the answer"}, 422)

    who_retriever = get_who_retriever()
    results = []
    try:
        for c in claims:
            arts = pubmed_search_for_claim(question, c, 5, search_fn=pubmed_search)
            who_passages = who_retriever.search(f"{question} {c}", top_k=2)
            results.append({"claim": c, **verify_claim(c, arts, who_passages=who_passages)})
    except requests.RequestException as e:
        return None, ({"error": f"PubMed unavailable: {e}"}, 502)

    counts = {lbl: sum(r["label"] == lbl for r in results) for lbl in ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED")}
    plain_en = plain_language_corrected_answer(results)
    return {
        "results": results,
        "summary": counts,
        "verification_status": compute_verification_status(results),
        "detected_language": dict(LANG_BY_CODE["en"]),
        "corrected_answer": corrected_answer(results),
        "corrected_answer_en": plain_en,
        "corrected_answer_original_lang": plain_en,
    }, None


def _handle_llm_generate(provider_override: str | None = None):
    d = request.get_json(silent=True) or {}
    question = str(d.get("question", "")).strip()
    provider = (provider_override or str(d.get("provider", ""))).strip().lower()
    if not question:
        return jsonify(error="'question' is required"), 400
    if not provider:
        return jsonify(error="'provider' is required ('openai' or 'gemini')"), 400

    model = d.get("model")
    try:
        temperature = float(d.get("temperature", 0.2))
        # NVIDIA's reasoning models spend tokens on thinking first; 512 can leave no room for the answer.
        max_tokens = int(d.get("max_tokens", 1024 if provider == "nvidia" else 512))
    except (TypeError, ValueError):
        return jsonify(error="'temperature' must be a number and 'max_tokens' an integer"), 400

    try:
        generated = get_provider_manager().generate(
            provider_name=provider,
            question=question,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except LLMError as e:
        return jsonify(error=str(e)), e.status_code

    response_payload = {"question": question, **generated}
    if d.get("verify"):
        ver_result, err = _run_verification_pipeline(question, generated["answer"])
        if err is not None:
            err_body, status_code = err
            return jsonify(err_body), status_code
        response_payload["verification"] = ver_result
    return response_payload


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/extract-claims")
def extract():
    text = (request.get_json(silent=True) or {}).get("answer", "").strip()
    if not text:
        return jsonify(error="'answer' is required"), 400
    return {"claims": split_claims(text)}


@app.get("/api/search-pubmed")
def search():
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify(error="'q' is required"), 400
    try:
        return {"articles": pubmed_search(q, int(request.args.get("n", 5)))}
    except requests.RequestException as e:
        return jsonify(error=f"PubMed unavailable: {e}"), 502


@app.get("/api/search-who")
def search_who():
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify(error="'q' is required"), 400
    passages = get_who_retriever().search(q, top_k=int(request.args.get("n", 5)))
    return {"passages": passages}


@app.get("/api/llm/providers")
def list_llm_providers():
    return {"providers": get_provider_manager().list_providers()}


@app.post("/api/generate")
def generate_llm():
    return _handle_llm_generate()


@app.post("/api/generate/openai")
def generate_openai():
    return _handle_llm_generate(provider_override="openai")


@app.post("/api/generate/gemini")
def generate_gemini():
    return _handle_llm_generate(provider_override="gemini")


def _build_comparison_payload() -> dict:
    questions_data = (
        json.loads(LLM_QUESTIONS_PATH.read_text(encoding="utf-8"))
        if LLM_QUESTIONS_PATH.exists()
        else {"questions": []}
    )
    questions = questions_data.get("questions") or []

    metrics_file = LLM_COMPARE_DIR / "comparison_metrics.json"
    metrics = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else None

    claim_file = LLM_COMPARE_DIR / "claim_verification_results.jsonl"
    by_q_prov: dict[tuple[str, str], dict] = {}
    if claim_file.exists():
        for line in claim_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            by_q_prov[(str(row.get("question_id")), str(row.get("provider")))] = row

    per_question = []
    for q in questions:
        qid = str(q["id"])
        per_question.append(
            {
                "id": qid,
                "category": q.get("category", ""),
                "question": q.get("question", ""),
                "openai": by_q_prov.get((qid, "openai")),
                "gemini": by_q_prov.get((qid, "gemini")),
            }
        )

    with _comparison_lock:
        job_copy = dict(_comparison_job)

    return {
        "providers_config": get_provider_manager().list_providers(),
        "metrics": metrics,
        "per_question": per_question,
        "has_saved_results": bool(metrics and any((r["openai"] or r["gemini"]) for r in per_question)),
        "job": job_copy,
    }


def _execute_comparison_job(providers: list[str], force: bool = False) -> None:
    from scripts.run_llm_benchmark import run_benchmark

    def _set_job(**updates):
        with _comparison_lock:
            _comparison_job.update(updates)

    try:
        _set_job(
            running=True,
            phase="generating",
            completed=0,
            total=len(providers) * 20,
            message="Generating answers from GPT and Gemini...",
            error=None,
            started_at=datetime.now(timezone.utc).isoformat(),
            finished_at=None,
        )
        run_benchmark(
            providers=providers,
            questions_path=LLM_QUESTIONS_PATH,
            out_dir=LLM_RESPONSES_PATH.parent,
            force=force,
            manager=get_provider_manager(),
            progress_cb=lambda done, tot, msg: _set_job(completed=done, total=tot, message=msg),
        )
        _set_job(
            phase="verifying",
            completed=0,
            total=len(providers) * 20,
            message="Verifying claims against PubMed & WHO evidence...",
        )
        verify_and_compare_llm_answers(
            questions_path=LLM_QUESTIONS_PATH,
            responses_path=LLM_RESPONSES_PATH,
            out_dir=LLM_COMPARE_DIR,
            pubmed_fn=pubmed_search,
            who_retriever=get_who_retriever(),
            nli_loader=load_nli,
            progress_cb=lambda done, tot, msg: _set_job(completed=done, total=tot, message=msg),
        )
        _set_job(
            running=False,
            phase="done",
            message="Benchmark generation and verification complete.",
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
    except Exception as exc:
        _set_job(
            running=False,
            phase="error",
            error=str(exc),
            message=f"Comparison run failed: {exc}",
            finished_at=datetime.now(timezone.utc).isoformat(),
        )


@app.get("/api/llm/comparison")
def get_llm_comparison():
    return _build_comparison_payload()


@app.get("/api/llm/comparison/status")
def get_llm_comparison_status():
    with _comparison_lock:
        return {"job": dict(_comparison_job)}


@app.post("/api/llm/comparison/run")
def run_llm_comparison():
    with _comparison_lock:
        if _comparison_job["running"]:
            return jsonify(error="A benchmark comparison job is already running.", job=dict(_comparison_job)), 409

    d = request.get_json(silent=True) or {}
    providers = d.get("providers") or ["openai", "gemini"]
    if not isinstance(providers, list) or not all(p in {"openai", "gemini"} for p in providers):
        return jsonify(error="'providers' must be a list containing 'openai' and/or 'gemini'"), 400
    force = bool(d.get("force", False))
    run_sync = bool(d.get("sync", False))

    if run_sync:
        _execute_comparison_job(providers=providers, force=force)
        return _build_comparison_payload()

    thread = threading.Thread(target=_execute_comparison_job, args=(providers, force), daemon=True)
    thread.start()
    return jsonify(started=True, job=dict(_comparison_job)), 202


@app.get("/api/llm/comparison/report")
def download_llm_comparison_report():
    fmt = request.args.get("format", "md").strip().lower()
    if fmt == "json":
        target = LLM_COMPARE_DIR / "comparison_metrics.json"
        mime, filename = "application/json", "medverify_llm_comparison_metrics.json"
    else:
        target = LLM_COMPARE_DIR / "llm_comparison_report.md"
        mime, filename = "text/markdown", "medverify_llm_comparison_report.md"

    if not target.exists():
        return jsonify(error="Comparison report not generated yet."), 404
    return Response(
        target.read_text(encoding="utf-8"),
        mimetype=mime,
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ---------------------------------------------------------------------------------------------
# Gemini model comparison: several Gemini models answer the same 20 questions; every answer is
# verified by the same pipeline. Used by the website's comparison page (no OpenAI key needed).
# ---------------------------------------------------------------------------------------------
GEMINI_COMPARE_DIR = PROJECT_ROOT / "reports" / "gemini_model_comparison"
GEMINI_DEFAULT_MODELS = ["gemini-flash-latest", "gemini-3-flash-preview", "gemini-flash-lite-latest"]


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def _build_gemini_models_payload() -> dict:
    questions_data = (
        json.loads(LLM_QUESTIONS_PATH.read_text(encoding="utf-8")) if LLM_QUESTIONS_PATH.exists() else {}
    )
    metrics_file = GEMINI_COMPARE_DIR / "comparison_metrics.json"
    metrics = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else None
    models = (metrics or {}).get("models_compared") or GEMINI_DEFAULT_MODELS

    by_q_model = {
        (str(r.get("question_id")), str(r.get("provider"))): r
        for r in _read_jsonl(GEMINI_COMPARE_DIR / "claim_verification_results.jsonl")
    }
    per_question = [
        {
            "id": str(q["id"]),
            "category": q.get("category", ""),
            "question": q.get("question", ""),
            "results": {m: by_q_model.get((str(q["id"]), m)) for m in models},
        }
        for q in questions_data.get("questions") or []
    ]
    gemini_cfg = next((p for p in get_provider_manager().list_providers() if p["provider"] == "gemini"), {})
    with _comparison_lock:
        job_copy = dict(_comparison_job)
    return {
        "models": [
            {
                "key": m,
                "model_version": ", ".join(((metrics or {}).get("providers", {}).get(m) or {}).get("models_observed") or []) or m,
            }
            for m in models
        ],
        "gemini_configured": bool(gemini_cfg.get("configured")),
        "metrics": metrics,
        "per_question": per_question,
        "has_saved_results": bool(metrics and by_q_model),
        "job": job_copy,
    }


def _execute_gemini_models_job(models: list[str], force: bool = False) -> None:
    from scripts.compare_gemini_models import generate as gm_generate
    from scripts.compare_gemini_models import verify as gm_verify

    def _set_job(**updates):
        with _comparison_lock:
            _comparison_job.update(updates)

    progress = lambda done, tot, msg: _set_job(completed=done, total=tot, message=msg)  # noqa: E731
    try:
        _set_job(
            running=True, phase="generating", completed=0, total=len(models) * 20, error=None,
            message=f"Generating answers from {len(models)} Gemini models...",
            started_at=datetime.now(timezone.utc).isoformat(), finished_at=None,
        )
        gm_generate(models, force, progress_cb=progress)
        _set_job(phase="verifying", completed=0, total=len(models) * 20,
                 message="Verifying claims against PubMed & WHO evidence...")
        gm_verify(models, progress_cb=progress, who_retriever=get_who_retriever(),
                  pubmed_fn=pubmed_search, nli_loader=load_nli)
        _set_job(running=False, phase="done", message="Gemini model comparison complete.",
                 finished_at=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        _set_job(running=False, phase="error", error=str(exc), message=f"Comparison run failed: {exc}",
                 finished_at=datetime.now(timezone.utc).isoformat())


@app.get("/api/llm/gemini-models")
def get_gemini_models_comparison():
    return _build_gemini_models_payload()


@app.post("/api/llm/gemini-models/run")
def run_gemini_models_comparison():
    with _comparison_lock:
        if _comparison_job["running"]:
            return jsonify(error="A comparison job is already running.", job=dict(_comparison_job)), 409
    d = request.get_json(silent=True) or {}
    models = d.get("models") or GEMINI_DEFAULT_MODELS
    if not isinstance(models, list) or not all(isinstance(m, str) and m.startswith("gemini") for m in models):
        return jsonify(error="'models' must be a list of Gemini model names"), 400
    problem = get_provider_manager().get_provider("gemini").check_key()
    if problem:
        return jsonify(error=f"{problem} The saved results were not changed; you can still view them all."), 400
    force = bool(d.get("force", False))
    threading.Thread(target=_execute_gemini_models_job, args=(models, force), daemon=True).start()
    return jsonify(started=True, job=dict(_comparison_job)), 202


@app.get("/api/llm/gemini-models/report")
def download_gemini_models_report():
    fmt = request.args.get("format", "md").strip().lower()
    if fmt == "json":
        target, mime, name = GEMINI_COMPARE_DIR / "comparison_metrics.json", "application/json", "medverify_gemini_models_metrics.json"
    else:
        target, mime, name = GEMINI_COMPARE_DIR / "llm_comparison_report.md", "text/markdown", "medverify_gemini_models_report.md"
    if not target.exists():
        return jsonify(error="Comparison report not generated yet."), 404
    return Response(target.read_text(encoding="utf-8"), mimetype=mime,
                    headers={"Content-Disposition": f"attachment; filename={name}"})


# ---------------------------------------------------------------------------------------------
# NVIDIA per-question comparison: pick one question and some NVIDIA-hosted models; each model's
# answer is generated and verified one request at a time. Results accumulate across questions.
# ---------------------------------------------------------------------------------------------
NVIDIA_COMPARE_DIR = PROJECT_ROOT / "reports" / "nvidia_comparison"
# Models that answered a medical test question with this project's free key (Dec 2026), fastest first.
# Only those present in the key's live /models list are offered as "recommended".
NVIDIA_SUGGESTED_MODELS = [
    "nvidia/nemotron-3.5-bolt-e4b",              # ~1 s
    "thinkingmachines/inkling-2-mini",           # ~1.5 s
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",  # ~3 s
    "qwen/qwen4-35b-a3b",                        # ~4 s
    "nvidia/nemotron-3.5-lightning-30b-a3b",     # ~14 s (reasoning)
    "minimaxai/minimax-m3.1-flash",              # ~17 s
    "thinkingmachines/inkling-2-small",          # ~27 s
    "nvidia/nemotron-3-ultra-550b-a55b",         # ~33 s, largest
    "stepfun-ai/step-5-preview",                 # ~66 s
    "moonshotai/kimi-k3.1-pro",                  # was overloaded during testing
]
_NON_CHAT_HINTS = ("starcoder", "pii", "riva-translate", "calibration", "decider", "poolside/", "cosmos-",
                   "embed", "rerank", "reward", "guard", "safety", "parse", "vision", "vila", "clip",
                   "kosmos", "deplot", "paligemma", "neva", "fuyu", "nemoretriever", "detector", "-vl", "asr", "tts")
_nvidia_lock = threading.Lock()
_nvidia_provider = None
_nvidia_models_cache: dict = {}


def get_nvidia_provider():
    global _nvidia_provider
    if _nvidia_provider is None:
        from llm_providers import NvidiaProvider

        _nvidia_provider = NvidiaProvider()
    return _nvidia_provider


def _nvidia_results_path() -> Path:
    return NVIDIA_COMPARE_DIR / "results.jsonl"


def _benchmark_questions() -> list[dict]:
    if not LLM_QUESTIONS_PATH.exists():
        return []
    return json.loads(LLM_QUESTIONS_PATH.read_text(encoding="utf-8")).get("questions") or []


@app.get("/api/nvidia/models")
def nvidia_models():
    prov = get_nvidia_provider()
    if not prov.is_configured():
        return {"configured": False, "available": [], "suggested": NVIDIA_SUGGESTED_MODELS,
                "error": "NVIDIA_API_KEY is not set in backend/.env."}
    refresh = request.args.get("refresh") == "1"
    if refresh or "available" not in _nvidia_models_cache:
        try:
            ids = prov.list_models()
            _nvidia_models_cache["available"] = [i for i in ids if not any(h in i.lower() for h in _NON_CHAT_HINTS)]
            _nvidia_models_cache.pop("error", None)
        except Exception as exc:  # network/auth problems are shown in the UI
            _nvidia_models_cache["available"] = []
            _nvidia_models_cache["error"] = f"Could not list NVIDIA models: {exc}"
    available = _nvidia_models_cache["available"]
    suggested = [m for m in NVIDIA_SUGGESTED_MODELS if m in available] if available else NVIDIA_SUGGESTED_MODELS
    return {"configured": True, "available": available, "suggested": suggested,
            "error": _nvidia_models_cache.get("error")}


@app.post("/api/nvidia/compare")
def nvidia_compare_one():
    """Generate + verify ONE model's answer to ONE question, save it, and return it."""
    d = request.get_json(silent=True) or {}
    model = str(d.get("model") or "").strip()
    if not model:
        return jsonify(error="'model' is required"), 400
    qid = str(d.get("question_id") or "").strip()
    bench = {str(q["id"]): q for q in _benchmark_questions()}
    if qid in bench:
        q = bench[qid]
        question, category = q["question"], q.get("category", "")
    else:
        question = str(d.get("question") or "").strip()
        if not question:
            return jsonify(error="Give a benchmark 'question_id' or a custom 'question'"), 400
        import hashlib

        qid = "CUSTOM-" + hashlib.sha1(question.lower().encode("utf-8")).hexdigest()[:8]
        category = "Custom question"

    from evaluation.llm_comparison import verify_single_answer
    from evidence_retrieval import EvidenceRetriever

    row = {
        "question_id": qid, "category": category, "question": question, "provider": model, "model": model,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    try:
        gen = get_nvidia_provider().generate(question=question, model=model)
        row.update(status="ok", answer=gen["answer"], response_time_ms=gen["response_time_ms"],
                   token_usage=gen.get("token_usage"), model_version=gen.get("model"), error=None)
    except LLMError as e:
        row.update(status="error", answer=None, response_time_ms=None, error=str(e),
                   verification_status="skipped_no_generated_answer", claims=[],
                   summary={"SUPPORTED": 0, "UNSUPPORTED": 0, "CONTRADICTED": 0})
    if row["status"] == "ok":
        try:
            retriever = EvidenceRetriever(pubmed_fn=pubmed_search, who_retriever=get_who_retriever())
            ver = verify_single_answer(question, row["answer"], retriever, nli_loader=load_nli)
            row.update(verification_status="verified", **ver)
        except Exception as e:
            row.update(verification_status="error", claims=[], error=f"Verification failed: {e}",
                       summary={"SUPPORTED": 0, "UNSUPPORTED": 0, "CONTRADICTED": 0})

    with _nvidia_lock:  # keep one row per (question, model): a re-run replaces the old one
        NVIDIA_COMPARE_DIR.mkdir(parents=True, exist_ok=True)
        saved = _read_jsonl(_nvidia_results_path())
        old = next((r for r in saved if (r.get("question_id"), r.get("model")) == (qid, model)), None)
        if row["verification_status"] != "verified" and old and old.get("verification_status") == "verified":
            # A failed re-run (bad key, no quota, offline) must not wipe a good saved result.
            return jsonify(error=f"{row['error']} (The saved result was kept.)"), 502
        rows = [r for r in saved if r is not old]
        rows.append(row)
        _nvidia_results_path().write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return row


@app.get("/api/nvidia/results")
def nvidia_results():
    from evaluation.llm_comparison import compute_provider_stats

    rows = _read_jsonl(_nvidia_results_path())
    models = list(dict.fromkeys(r["model"] for r in rows))
    stats = {
        m: compute_provider_stats([r for r in rows if r["model"] == m],
                                  [r for r in rows if r["model"] == m and r.get("status") == "ok"])
        for m in models
    }
    by_q: dict[str, dict] = {}
    for r in rows:
        by_q.setdefault(r["question_id"], {})[r["model"]] = r
    return {"questions": _benchmark_questions(), "models": models, "stats": stats, "results": by_q,
            "configured": get_nvidia_provider().is_configured()}


@app.delete("/api/nvidia/results")
def nvidia_delete_result():
    """Remove one saved (question, model) result, or all results for a question if no model is given."""
    qid = request.args.get("question_id", "").strip()
    model = request.args.get("model", "").strip()
    if not qid:
        return jsonify(error="'question_id' is required"), 400
    with _nvidia_lock:
        rows = [r for r in _read_jsonl(_nvidia_results_path())
                if not (r.get("question_id") == qid and (not model or r.get("model") == model))]
        if _nvidia_results_path().exists():
            _nvidia_results_path().write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {"deleted": True}


def get_translator():
    return HindiTranslator(provider_manager=get_provider_manager())


_offline_translator: OfflineTranslator | None = None


def get_offline_translator() -> OfflineTranslator:
    global _offline_translator
    if _offline_translator is None:
        _offline_translator = OfflineTranslator()
    return _offline_translator


@app.get("/api/languages")
def list_languages():
    return {
        "languages": list(SUPPORTED_LANGUAGES),
        "offline_models": {
            "translation": {
                "model": os.getenv("OFFLINE_NLLB_MODEL", DEFAULT_NLLB_MODEL),
                "license": "MIT",
                "cached": is_nllb_cached(),
            },
            "asr": {
                "model": os.getenv("OFFLINE_WHISPER_MODEL", DEFAULT_WHISPER_MODEL),
                "license": "MIT",
                "cached": is_whisper_cached(),
            },
        },
    }


@app.post("/api/speech/transcribe")
def speech_transcribe():
    d = request.get_json(silent=True) or {}
    audio_b64 = (d.get("audio_base64") or "").strip()
    language = (d.get("language") or "auto").strip().lower()
    if not audio_b64:
        return jsonify(error="'audio_base64' is required"), 400
    try:
        return transcribe_audio_offline(audio_b64, language=language)
    except OfflineASRError as e:
        return jsonify(error=str(e)), 400


@app.post("/api/verify")
def verify():
    d = request.get_json(silent=True) or {}
    q = (d.get("question") or "").strip()
    ans = (d.get("answer") or "").strip()
    q_audio = d.get("question_audio_base64")
    ans_audio = d.get("answer_audio_base64")
    lang_hint = (d.get("language") or "auto").strip().lower()

    if q_audio or ans_audio:
        return verify_multilingual()

    if not q or not ans:
        return jsonify(error="'question' and 'answer' are required"), 400

    detected = detect_language_offline(ans if len(ans) >= len(q) else q, hint=None if lang_hint == "auto" else lang_hint)
    # A native-language question with an English answer also needs translating before the PubMed search.
    if detected["code"] != "en" or detect_language_offline(q)["code"] != "en":
        try:
            return verify_multilingual_answer(
                question=q,
                answer=ans,
                language=detected["code"],
                translator=get_offline_translator(),
                pubmed_fn=pubmed_search,
                who_retriever=get_who_retriever(),
                nli_loader=load_nli,
            )
        except ValueError as e:
            return jsonify(error=str(e)), 400
        except OfflineTranslationError as e:
            return jsonify(error=str(e)), 503
        except requests.RequestException as e:
            return jsonify(error=f"PubMed unavailable: {e}"), 502

    payload, err = _run_verification_pipeline(q, ans)
    if err is not None:
        err_body, status_code = err
        return jsonify(err_body), status_code
    return payload


@app.post("/api/verify/multilingual")
def verify_multilingual():
    d = request.get_json(silent=True) or {}
    try:
        return verify_multilingual_answer(
            question=(d.get("question") or "").strip(),
            answer=(d.get("answer") or "").strip(),
            question_audio_base64=d.get("question_audio_base64"),
            answer_audio_base64=d.get("answer_audio_base64"),
            language=d.get("language"),
            translator=get_offline_translator(),
            asr_fn=transcribe_audio_offline,
            pubmed_fn=pubmed_search,
            who_retriever=get_who_retriever(),
            nli_loader=load_nli,
        )
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except OfflineASRError as e:
        return jsonify(error=str(e)), 400
    except OfflineTranslationError as e:
        return jsonify(error=str(e)), 503
    except requests.RequestException as e:
        return jsonify(error=f"Upstream evidence request failed: {e}"), 502


@app.post("/api/translate")
def translate_text():
    d = request.get_json(silent=True) or {}
    text = (d.get("text") or "").strip()
    source_lang = (d.get("source_lang") or "auto").strip().lower()
    target_lang = (d.get("target_lang") or "en").strip().lower()
    if not text:
        return jsonify(error="'text' is required"), 400
    if source_lang == "auto":
        source_lang = detect_language_offline(text)["code"]
    try:
        translated = get_offline_translator().translate(text, source_lang=source_lang, target_lang=target_lang)
    except OfflineTranslationError as e:
        return jsonify(error=str(e)), 503
    if source_lang == "hi" and target_lang == "en":
        integrity_ok, issues = validate_translation_integrity(text, translated)
    else:
        integrity_ok, issues = True, []
    return {
        "original_text": text,
        "translated_text": translated,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "integrity_ok": integrity_ok,
        "issues": issues,
        "backend": get_offline_translator().last_backend,
    }


@app.post("/api/hindi/verify")
def verify_hindi():
    d = request.get_json(silent=True) or {}
    question = (d.get("question") or "").strip()
    answer = (d.get("answer") or "").strip() or None
    provider = (d.get("provider") or "").strip().lower() or None
    model = (d.get("model") or "").strip() or None
    if not question:
        return jsonify(error="'question' is required"), 400
    try:
        return verify_hindi_medical_query(
            question_hi=question,
            answer_hi=answer,
            provider_name=provider,
            model=model,
            translator=get_translator(),
            provider_manager=get_provider_manager(),
            pubmed_fn=pubmed_search,
            who_retriever=get_who_retriever(),
            nli_loader=load_nli,
        )
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except TranslationError as e:
        return jsonify(error=str(e)), 503
    except LLMError as e:
        return jsonify(
            error=str(e),
            provider=getattr(e, "provider", provider),
            model=getattr(e, "model", model),
            error_type=getattr(e, "error_type", None),
            error_code=getattr(e, "error_code", None),
            corrective_action=getattr(e, "corrective_action", None),
        ), e.status_code
    except requests.RequestException as e:
        return jsonify(error=f"Upstream evidence request failed: {e}"), 502


@app.errorhandler(500)
def handle_internal_error(err):
    return jsonify(error="Internal server error during verification."), 500


if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", 5000)),
        debug=os.getenv("FLASK_DEBUG", "false").lower() == "true",
        use_reloader=False,
    )
