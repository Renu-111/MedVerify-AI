"""Benchmark several Gemini models on the same 20 medical questions and verify every answer.

Use this when only a Gemini key is available (e.g. no OpenAI credits). Each model answers the
fixed benchmark, then every answer goes through the exact same MedVerify pipeline (claim
extraction -> PubMed/WHO evidence -> NLI). Results are written to reports/gemini_model_comparison/.

    python scripts/compare_gemini_models.py
    python scripts/compare_gemini_models.py --models gemini-flash-latest gemini-flash-lite-latest
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluation.llm_comparison import verify_and_compare_llm_answers  # noqa: E402
from evidence_retrieval import WHOGuidelineRetriever, pubmed_search  # noqa: E402
from llm_providers import ProviderManager  # noqa: E402
from llm_providers.base import load_backend_env  # noqa: E402
from llm_providers.gemini_provider import GeminiProvider  # noqa: E402
from scripts.run_llm_benchmark import QUESTIONS_PATH, run_benchmark  # noqa: E402
from verification import load_nli  # noqa: E402

DEFAULT_MODELS = ["gemini-flash-latest", "gemini-3-flash-preview", "gemini-flash-lite-latest"]
RAW_DIR = ROOT / "datasets" / "llm_comparison" / "gemini_models"
REPORT_DIR = ROOT / "reports" / "gemini_model_comparison"


def _print_progress(stage: str):
    return lambda done, tot, msg: print(f"[{stage} {done}/{tot}] {msg}", flush=True)


def generate(models: list[str], force: bool, progress_cb=None) -> Path:
    """Run the 20-question benchmark once per model; rows are labelled with the model alias."""
    pm = ProviderManager()
    pm._providers = {m: GeminiProvider(default_model=m) for m in models}
    run_benchmark(
        providers=models,
        questions_path=QUESTIONS_PATH,
        out_dir=RAW_DIR,
        force=force,
        manager=pm,
        progress_cb=progress_cb or _print_progress("generate"),
    )
    # Successful rows carry provider="gemini"; relabel them with the model alias so each model
    # is compared as its own "provider" in the shared verification step.
    merged = RAW_DIR / "raw_responses_by_model.jsonl"
    with merged.open("w", encoding="utf-8") as out:
        for m in models:
            for line in (RAW_DIR / f"{m}_responses.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    row["provider"] = m
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return merged


class ResultsProtectedError(RuntimeError):
    """A new run was less complete than the saved results, so the saved results were kept."""


def _saved_counts(key: str) -> dict[str, int]:
    path = REPORT_DIR / "comparison_metrics.json"
    if not path.exists():
        return {}
    providers = json.loads(path.read_text(encoding="utf-8")).get("providers") or {}
    return {m: int(p.get(key) or 0) for m, p in providers.items()}


def ensure_not_worse(models: list[str], new: dict[str, int], key: str, reason: str = "") -> None:
    """Never let failed answers (bad key, no quota, offline) replace good saved results."""
    saved = _saved_counts(key)
    worse = [f"{m}: {new.get(m, 0)} instead of {saved[m]}" for m in models if new.get(m, 0) < saved.get(m, 0)]
    if worse or not any(new.get(m, 0) for m in models):
        detail = "; ".join(worse) or "no answers"
        raise ResultsProtectedError(
            f"This run was incomplete ({detail}), so your saved results were kept unchanged."
            + (f" Reason: {reason}" if reason else "")
        )


def _check_generated(models: list[str]) -> None:
    rows = [
        json.loads(l)
        for l in (RAW_DIR / "raw_responses_by_model.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    ok = {m: sum(r["provider"] == m and r.get("status") == "ok" for r in rows) for m in models}
    reason = next((str(r["error"]) for r in rows if r.get("status") != "ok" and r.get("error")), "")
    ensure_not_worse(models, ok, "questions_answered_ok", reason[:200])


def render_report(metrics: dict, models: list[str]) -> str:
    prov = metrics["providers"]
    cols = [m for m in models if m in prov]

    def row(label: str, key: str, fmt=str) -> str:
        return f"| {label} | " + " | ".join(fmt(prov[m].get(key)) for m in cols) + " |"

    pct = lambda v: f"{v:.1f}%" if isinstance(v, (int, float)) else "-"  # noqa: E731
    ms = lambda v: f"{v / 1000:.1f} s" if isinstance(v, (int, float)) else "-"  # noqa: E731
    names = [", ".join(prov[m]["models_observed"]) or m for m in cols]
    lines = [
        "# Gemini Model Comparison (MedVerify AI)",
        "",
        f"Evaluated: {metrics['evaluated_at']}  ",
        f"Verifier (NLI): `{metrics['nli_model_resolved']}`  ",
        "Evidence: live PubMed (NCBI E-utilities) + local WHO guideline passages",
        "",
        "| Metric | " + " | ".join(f"`{m}`<br>({n})" for m, n in zip(cols, names)) + " |",
        "|---|" + "---|" * len(cols),
        row("Questions answered", "questions_answered_ok"),
        row("Failed answers", "questions_failed"),
        row("Claims extracted", "total_claims"),
        row("✅ Supported", "supported_pct", pct),
        row("❌ Contradicted", "contradicted_pct", pct),
        row("⚠️ Unsupported", "unsupported_pct", pct),
        row("Avg. response time", "avg_response_time_ms", ms),
        "",
        "**How to read this:** *Supported* = a retrieved PubMed/WHO sentence entails the claim. "
        "*Contradicted* = a retrieved sentence conflicts with it (needs a human look: the NLI model "
        "can mistake a related-but-different finding for a contradiction). *Unsupported* = no retrieved "
        "sentence clearly confirmed or refuted it; this is **not** the same as false.",
        "",
    ]
    return "\n".join(lines)


def verify(models: list[str], progress_cb=None, who_retriever=None, pubmed_fn=pubmed_search, nli_loader=load_nli) -> dict:
    """Verify saved answers of `models`; replace the report files only if the run is complete."""
    _check_generated(models)
    staging = RAW_DIR / "staging"
    calls = {"all": 0, "failed": 0}

    def counted_pubmed(*args, **kwargs):
        calls["all"] += 1
        try:
            return pubmed_fn(*args, **kwargs)
        except Exception:
            calls["failed"] += 1
            raise

    metrics = verify_and_compare_llm_answers(
        questions_path=QUESTIONS_PATH,
        responses_path=RAW_DIR / "raw_responses_by_model.jsonl",
        out_dir=staging,
        pubmed_fn=counted_pubmed,
        who_retriever=who_retriever or WHOGuidelineRetriever(),
        nli_loader=nli_loader,
        progress_cb=progress_cb or _print_progress("verify"),
    )
    # The shared report renders a fixed OpenAI-vs-Gemini table; drop those empty placeholders
    # and write a table with one column per Gemini model instead.
    metrics["providers"] = {k: v for k, v in metrics["providers"].items() if k in models}
    ensure_not_worse(
        models,
        {m: metrics["providers"].get(m, {}).get("questions_verified", 0) for m in models},
        "questions_verified",
        "evidence lookup failed for some answers",
    )
    # The pipeline tolerates PubMed errors by calling claims "unsupported"; many of them would skew the scores.
    if _saved_counts("questions_verified") and calls["failed"] > 0.05 * calls["all"]:
        raise ResultsProtectedError(
            f"PubMed failed for {calls['failed']} of {calls['all']} searches, so your saved results were kept unchanged."
        )
    metrics["models_compared"] = models
    metrics["evaluated_at"] = datetime.now(timezone.utc).isoformat()
    metrics.pop("output_files", None)  # would point at the temporary staging folder
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(staging / "claim_verification_results.jsonl", REPORT_DIR / "claim_verification_results.jsonl")
    (REPORT_DIR / "comparison_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (REPORT_DIR / "llm_comparison_report.md").write_text(render_report(metrics, models), encoding="utf-8")
    return metrics


def rejudge(models: list[str]) -> dict:
    """Re-run only the NLI decision on the evidence already saved for every claim (no new PubMed calls)."""
    from evaluation.llm_comparison import compute_provider_stats
    from verification.verifier import judge_ranked_evidence

    nli = load_nli()
    claims_path = REPORT_DIR / "claim_verification_results.jsonl"
    records = [json.loads(l) for l in claims_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for rec in records:
        for c in rec.get("claims") or []:
            ev = c.get("evidence") or []
            if not ev or c.get("method") != "nli":
                continue
            top = [(e.get("similarity", 0.0), e["sentence"], e) for e in ev]
            c.update(judge_ranked_evidence(c["claim"], top, nli))
        labels = [c["label"] for c in rec.get("claims") or []]
        rec["summary"] = {k: labels.count(k) for k in ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED")}
    claims_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")

    raw = [json.loads(l) for l in (RAW_DIR / "raw_responses_by_model.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    metrics = json.loads((REPORT_DIR / "comparison_metrics.json").read_text(encoding="utf-8"))
    metrics["providers"] = {
        m: compute_provider_stats([r for r in raw if r["provider"] == m], [r for r in records if r["provider"] == m])
        for m in models
    }
    metrics["models_compared"] = models
    metrics["evaluated_at"] = datetime.now(timezone.utc).isoformat()
    (REPORT_DIR / "comparison_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (REPORT_DIR / "llm_comparison_report.md").write_text(render_report(metrics, models), encoding="utf-8")
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--force", action="store_true", help="Regenerate answers even if cached.")
    ap.add_argument("--skip-generate", action="store_true", help="Only re-verify saved answers.")
    ap.add_argument("--rejudge", action="store_true", help="Only re-run the NLI decision on saved evidence.")
    args = ap.parse_args()

    load_backend_env()
    if args.rejudge:
        rejudge(args.models)
        print((REPORT_DIR / "llm_comparison_report.md").read_text(encoding="utf-8"))
        return 0
    try:
        if not args.skip_generate:
            problem = GeminiProvider().check_key()
            if problem:
                print(f"{problem} Saved results were not changed.")
                return 1
            generate(args.models, args.force)
        verify(args.models)
    except ResultsProtectedError as exc:
        print(exc)
        return 1
    print((REPORT_DIR / "llm_comparison_report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
