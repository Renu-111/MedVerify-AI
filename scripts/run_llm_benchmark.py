"""Run the reproducible 20-question medical benchmark for OpenAI GPT and Google Gemini.

Reads `datasets/llm_comparison/medical_questions.json`, sends identical questions
and instructions to each requested provider, preserves verbatim generated answers,
records provider, model, question_id, response_time_ms, timestamp, and token_usage,
skips already-completed `(question_id, provider)` entries to avoid duplicate paid API
calls, and logs API failures cleanly without inventing fallback answers.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from dotenv import load_dotenv

    load_dotenv(BACKEND_DIR / ".env", override=False)
    load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:
    pass

# Import as `llm_providers` (backend/ is on sys.path), exactly like backend/app.py does. Importing it
# as `backend.llm_providers` created a second copy of the error classes, so `except LLMError` missed
# errors raised by the server's provider manager and one provider's billing error crashed the run.
from llm_providers import (  # noqa: E402
    LLMBillingQuotaError,
    LLMConfigurationError,
    LLMError,
    ProviderManager,
    load_backend_env,
)

load_backend_env()

QUESTIONS_PATH = PROJECT_ROOT / "datasets" / "llm_comparison" / "medical_questions.json"
OUT_DIR = PROJECT_ROOT / "datasets" / "llm_comparison"
RAW_RESPONSES_PATH = OUT_DIR / "raw_responses.jsonl"
STATUS_SUMMARY_PATH = OUT_DIR / "benchmark_run_status.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("llm_benchmark")


def load_benchmark(path: Path = QUESTIONS_PATH) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = data.get("questions") or []
    if len(questions) != 20:
        raise ValueError(f"Expected exactly 20 questions in {path}, found {len(questions)}.")
    ids = [q.get("id") for q in questions]
    if len(set(ids)) != 20:
        raise ValueError("Benchmark question IDs must be unique.")
    return data


def load_existing_records(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Load previously saved results keyed by (question_id, provider)."""
    records: dict[tuple[str, str], dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            qid = row.get("question_id")
            prov = row.get("provider")
            if qid and prov:
                records[(str(qid), str(prov))] = row
    return records


def run_benchmark(
    providers: list[str],
    questions_path: Path = QUESTIONS_PATH,
    out_dir: Path = OUT_DIR,
    force: bool = False,
    manager: ProviderManager | None = None,
    progress_cb: Any = None,
    preflight_failures: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute the 20-question benchmark across requested providers without fabricating failed answers."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_responses.jsonl"
    status_path = out_dir / "benchmark_run_status.json"

    benchmark = load_benchmark(questions_path)
    instruction = benchmark["generation_instruction"]
    temperature = float(benchmark.get("temperature", 0.2))
    max_tokens = int(benchmark.get("max_tokens", 512))
    questions = benchmark["questions"]

    pm = manager or ProviderManager()
    existing = {} if force else load_existing_records(raw_path)

    counts = {
        prov: {"ok": 0, "skipped_cached": 0, "error": 0}
        for prov in providers
    }
    ordered_rows: dict[tuple[str, str], dict[str, Any]] = dict(existing)

    total_items = len(providers) * len(questions)
    done_items = 0
    for prov in providers:
        prov_obj = pm.get_provider(prov)
        pf_fail = (preflight_failures or {}).get(prov)
        abort_exc: LLMError | None = (
            LLMError(
                pf_fail.get("error") or "Preflight failed",
                error_type=pf_fail.get("error_type"),
                error_code=pf_fail.get("error_code"),
                corrective_action=pf_fail.get("corrective_action"),
                is_quota_or_billing=True,
            )
            if pf_fail
            else None
        )
        for q in questions:
            qid = q["id"]
            key = (qid, prov)
            prev = existing.get(key)
            if not force and prev and prev.get("status") == "ok" and str(prev.get("answer") or "").strip():
                counts[prov]["skipped_cached"] += 1
                counts[prov]["ok"] += 1
                done_items += 1
                if progress_cb:
                    progress_cb(done_items, total_items, f"Cached {qid} ({prov})")
                continue

            ts = datetime.now(timezone.utc).isoformat()
            if abort_exc is not None:
                row = {
                    "question_id": qid,
                    "category": q["category"],
                    "question": q["question"],
                    "instruction": instruction,
                    "provider": prov,
                    "model": prov_obj.default_model,
                    "status": "error",
                    "answer": None,
                    "response_time_ms": 0.0,
                    "token_usage": None,
                    "timestamp": ts,
                    "error": f"Aborted remaining calls after fatal error: {abort_exc}",
                    "error_type": abort_exc.error_type,
                    "error_code": abort_exc.error_code,
                    "corrective_action": abort_exc.corrective_action,
                }
                counts[prov]["error"] += 1
                ordered_rows[key] = row
                done_items += 1
                if progress_cb:
                    progress_cb(done_items, total_items, f"Skipped {qid} ({prov}) after fatal error")
                continue

            t0 = time.perf_counter()
            try:
                res = pm.generate(
                    provider_name=prov,
                    question=q["question"],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    system_prompt=instruction,
                )
                row = {
                    "question_id": qid,
                    "category": q["category"],
                    "question": q["question"],
                    "instruction": instruction,
                    "provider": res["provider"],
                    "model": res["model"],
                    "status": "ok",
                    "answer": res["answer"],
                    "response_time_ms": res["response_time_ms"],
                    "token_usage": res.get("token_usage"),
                    "timestamp": ts,
                    "error": None,
                }
                counts[prov]["ok"] += 1
                logger.info("OK %s [%s] (%.1f ms)", qid, prov, res["response_time_ms"])
            except LLMError as exc:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                row = {
                    "question_id": qid,
                    "category": q["category"],
                    "question": q["question"],
                    "instruction": instruction,
                    "provider": prov,
                    "model": prov_obj.default_model,
                    "status": "error",
                    "answer": None,
                    "response_time_ms": elapsed_ms,
                    "token_usage": None,
                    "timestamp": ts,
                    "error": str(exc),
                    "error_type": exc.error_type,
                    "error_code": exc.error_code,
                    "corrective_action": exc.corrective_action,
                }
                counts[prov]["error"] += 1
                logger.warning("ERROR %s [%s]: %s", qid, prov, exc)
                if isinstance(exc, (LLMBillingQuotaError, LLMConfigurationError)) or exc.http_status == 404:
                    abort_exc = exc
                    logger.error(
                        "Stopping further %s benchmark requests (type=%s, code=%s). Corrective action: %s",
                        prov,
                        exc.error_type,
                        exc.error_code,
                        exc.corrective_action or "Check provider billing, model availability, and credentials.",
                    )

            ordered_rows[key] = row
            done_items += 1
            if progress_cb:
                progress_cb(done_items, total_items, f"Generated {qid} ({prov})")

    # Persist unified raw_responses.jsonl plus per-provider JSONL views (keeping original answers verbatim)
    with raw_path.open("w", encoding="utf-8") as all_fh:
        for prov in providers:
            prov_file = out_dir / f"{prov}_responses.jsonl"
            with prov_file.open("w", encoding="utf-8") as p_fh:
                for q in questions:
                    row = ordered_rows.get((q["id"], prov))
                    if row is not None:
                        line = json.dumps(row, ensure_ascii=False) + "\n"
                        all_fh.write(line)
                        p_fh.write(line)

    summary = {
        "benchmark_name": benchmark["benchmark_name"],
        "version": benchmark["version"],
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(questions),
        "providers": counts,
        "output_files": {
            "raw_responses": str(raw_path),
            **{prov: str(out_dir / f"{prov}_responses.jsonl") for prov in providers},
        },
    }
    status_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 20-question medical benchmark on GPT and Gemini.")
    parser.add_argument(
        "--providers",
        nargs="+",
        choices=("openai", "gemini"),
        default=["openai", "gemini"],
        help="Providers to execute (default: openai gemini).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if successful cached responses already exist.",
    )
    parser.add_argument(
        "--test-single",
        action="store_true",
        help="Only test one request per configured provider without running all 20 questions.",
    )
    return parser.parse_args()


def check_api_key_configuration(manager: ProviderManager | None = None) -> dict[str, bool]:
    """Safely check boolean API key presence without printing or exposing secret values."""
    load_backend_env()
    pm = manager or ProviderManager()
    status = {
        "openai": pm.get_provider("openai").is_configured(),
        "gemini": pm.get_provider("gemini").is_configured(),
    }
    print(f"OPENAI_API_KEY configured: {status['openai']}")
    print(f"GEMINI_API_KEY configured: {status['gemini']}")
    return status


def test_single_provider_request(
    provider_name: str,
    manager: ProviderManager | None = None,
) -> dict[str, Any]:
    """Run one minimal live request for `provider_name` before launching all 20 benchmark questions."""
    pm = manager or ProviderManager()
    prov_obj = pm.get_provider(provider_name)
    try:
        res = pm.generate(
            provider_name=provider_name,
            question="Reply with the single word OK.",
            temperature=0.0,
            max_tokens=8,
            system_prompt="Reply concisely with OK.",
        )
        return {
            "provider": provider_name,
            "model": res["model"],
            "ok": True,
            "response_time_ms": res["response_time_ms"],
            "error_type": None,
            "error_code": None,
            "error": None,
            "corrective_action": None,
        }
    except LLMError as exc:
        return {
            "provider": provider_name,
            "model": prov_obj.default_model,
            "ok": False,
            "response_time_ms": None,
            "error_type": exc.error_type,
            "error_code": exc.error_code,
            "error": str(exc),
            "corrective_action": exc.corrective_action,
            "fatal": isinstance(exc, (LLMBillingQuotaError, LLMConfigurationError)) or exc.http_status == 404,
        }


def main() -> int:
    args = parse_args()
    status = check_api_key_configuration()
    missing = [p for p in args.providers if not status.get(p)]
    if missing:
        logger.error(
            "Missing required API key configuration for: %s. Set keys in backend/.env before running the benchmark; no API calls were made.",
            ", ".join(missing),
        )
        return 1

    pm = ProviderManager()
    preflight_results: dict[str, dict[str, Any]] = {}
    fatal_failures: dict[str, dict[str, Any]] = {}
    for prov in args.providers:
        pf = test_single_provider_request(prov, manager=pm)
        preflight_results[prov] = pf
        print(
            f"Preflight [{prov} | model={pf['model']}]: ok={pf['ok']} "
            f"error_type={pf['error_type']} error_code={pf['error_code']}"
        )
        if not pf["ok"]:
            logger.error("Preflight failed for %s: %s", prov, pf["error"])
            if pf.get("corrective_action"):
                logger.error("Corrective action (%s): %s", prov, pf["corrective_action"])
            if pf.get("fatal"):
                fatal_failures[prov] = pf

    if args.test_single:
        print(json.dumps({"preflight": preflight_results}, indent=2))
        return 0 if all(r["ok"] for r in preflight_results.values()) else 1

    summary = run_benchmark(
        providers=args.providers,
        force=args.force,
        manager=pm,
        preflight_failures=fatal_failures,
    )
    summary["preflight"] = preflight_results
    print(json.dumps(summary, indent=2))
    return 0 if not fatal_failures else 1


if __name__ == "__main__":
    sys.exit(main())
