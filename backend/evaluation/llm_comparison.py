"""Shared evidence-verification and comparison pipeline for GPT vs. Gemini answers.

Uses the exact same MedVerify verification pipeline (`split_claims`,
`EvidenceRetriever` over PubMed + WHO guidelines, MiniLM semantic ranking, and
the fine-tuned DeBERTa NLI verifier) identically for every provider.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

if __package__ and __package__.startswith("backend."):
    from ..claim_extraction import split_claims
    from ..evidence_retrieval import EvidenceRetriever, WHOGuidelineRetriever, pubmed_search
    from ..verification import corrected_answer, load_nli, verify_claim
    from ..verification.nli import resolve_nli_model_path
else:
    from claim_extraction import split_claims
    from evidence_retrieval import EvidenceRetriever, WHOGuidelineRetriever, pubmed_search
    from verification import corrected_answer, load_nli, verify_claim
    from verification.nli import resolve_nli_model_path

logger = logging.getLogger(__name__)


def load_benchmark_responses(raw_responses_path: Path) -> list[dict[str, Any]]:
    """Load saved LLM benchmark answers from JSONL without inventing missing entries."""
    if not raw_responses_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with raw_responses_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def verify_single_answer(
    question: str,
    answer: str,
    retriever: EvidenceRetriever,
    nli_loader: Callable[[], Any] = load_nli,
) -> dict[str, Any]:
    """Run one generated medical answer through the shared MedVerify pipeline."""
    claims = split_claims(answer)
    if not claims and answer.strip():
        claims = [answer.strip()]

    claim_results: list[dict[str, Any]] = []
    for claim in claims:
        ev = retriever.retrieve(question=question, claim=claim, pubmed_n=5, who_k=2)
        ver = verify_claim(
            claim,
            ev["pubmed_articles"],
            who_passages=ev["who_passages"],
            nli_loader=nli_loader,
        )
        claim_results.append({"claim": claim, **ver})

    counts = {
        lbl: sum(1 for r in claim_results if r["label"] == lbl)
        for lbl in ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED")
    }
    return {
        "claims": claim_results,
        "summary": counts,
        "corrected_answer": corrected_answer(claim_results) if claim_results else "",
    }


def compute_provider_stats(
    provider_rows: list[dict[str, Any]],
    verified_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-provider generation and claim-verification metrics."""
    ok_rows = [r for r in provider_rows if r.get("status") == "ok" and str(r.get("answer") or "").strip()]
    failed_rows = [r for r in provider_rows if r not in ok_rows]

    rt_values = [
        float(r["response_time_ms"])
        for r in ok_rows
        if r.get("response_time_ms") is not None
    ]
    avg_rt = round(sum(rt_values) / len(rt_values), 2) if rt_values else None

    total_claims = 0
    supported = 0
    contradicted = 0
    unsupported = 0
    verified_ok_count = 0
    verify_errors = 0

    for vr in verified_rows:
        if vr.get("verification_status") != "verified":
            verify_errors += 1
            continue
        verified_ok_count += 1
        summary = vr.get("summary") or {}
        s = int(summary.get("SUPPORTED", 0))
        c = int(summary.get("CONTRADICTED", 0))
        u = int(summary.get("UNSUPPORTED", 0))
        supported += s
        contradicted += c
        unsupported += u
        total_claims += s + c + u

    def pct(part: int) -> float:
        return round((part / total_claims) * 100.0, 2) if total_claims else 0.0

    models_used = sorted({str(r.get("model")) for r in ok_rows if r.get("model")})
    return {
        "models_observed": models_used,
        "questions_total": len(provider_rows),
        "questions_answered_ok": len(ok_rows),
        "questions_failed": len(failed_rows),
        "questions_verified": verified_ok_count,
        "verification_errors": verify_errors,
        "total_claims": total_claims,
        "supported_claims": supported,
        "contradicted_claims": contradicted,
        "unsupported_claims": unsupported,
        "supported_pct": pct(supported),
        "contradicted_pct": pct(contradicted),
        "unsupported_pct": pct(unsupported),
        "avg_response_time_ms": avg_rt,
    }


def render_comparison_markdown(metrics: dict[str, Any]) -> str:
    lines = [
        "# MedVerify AI — Shared Evidence Verification Comparison (GPT vs. Gemini)",
        "",
        f"Generated: `{metrics['evaluated_at']}`",
        "",
        "## 1. Shared Verification Pipeline Configuration",
        f"- **Benchmark Questions File**: `{metrics['questions_file']}` (`{metrics['benchmark_question_count']}` questions)",
        f"- **Responses Input File**: `{metrics['responses_file']}`",
        "- **Claim Extraction**: Shared `backend.claim_extraction.split_claims` (non-destructive medical normalizer + sentence segmentation)",
        "- **Evidence Sources**: Shared `EvidenceRetriever` (live PubMed ESearch/EFetch + local WHO guidelines index)",
        "- **Semantic Retrieval**: `sentence-transformers/all-MiniLM-L6-v2` (with TF-IDF fallback if unavailable)",
        f"- **NLI Verifier**: `{metrics['nli_model_resolved']}`",
        "",
        "> [!IMPORTANT]",
        "> **Evidence-Support Rate != Clinical Accuracy**: The percentages below measure how often extracted claims are supported, contradicted, or left unsupported by retrieved PubMed abstracts and WHO guideline excerpts. High evidence support does not replace clinician review or establish individualized medical accuracy.",
        "",
        "## 2. Per-Provider Verification Comparison",
        "",
        "| Metric | OpenAI (`openai`) | Google Gemini (`gemini`) |",
        "| :--- | ---: | ---: |",
    ]

    oa = metrics["providers"].get("openai", {})
    gm = metrics["providers"].get("gemini", {})
    table_rows = [
        ("Models Observed", ", ".join(oa.get("models_observed", [])) or "N/A", ", ".join(gm.get("models_observed", [])) or "N/A"),
        ("Questions in Input", oa.get("questions_total", 0), gm.get("questions_total", 0)),
        ("Questions Successfully Answered", oa.get("questions_answered_ok", 0), gm.get("questions_answered_ok", 0)),
        ("Questions Failed (API / Missing Key)", oa.get("questions_failed", 0), gm.get("questions_failed", 0)),
        ("Answers Verified", oa.get("questions_verified", 0), gm.get("questions_verified", 0)),
        ("Total Extracted Claims", oa.get("total_claims", 0), gm.get("total_claims", 0)),
        ("Supported Claims", oa.get("supported_claims", 0), gm.get("supported_claims", 0)),
        ("Contradicted Claims", oa.get("contradicted_claims", 0), gm.get("contradicted_claims", 0)),
        ("Unsupported / Neutral Claims", oa.get("unsupported_claims", 0), gm.get("unsupported_claims", 0)),
        ("Supported Claim %", f"{oa.get('supported_pct', 0.0):.2f}%", f"{gm.get('supported_pct', 0.0):.2f}%"),
        ("Contradicted Claim %", f"{oa.get('contradicted_pct', 0.0):.2f}%", f"{gm.get('contradicted_pct', 0.0):.2f}%"),
        ("Unsupported Claim %", f"{oa.get('unsupported_pct', 0.0):.2f}%", f"{gm.get('unsupported_pct', 0.0):.2f}%"),
        (
            "Average Response Time (ms)",
            f"{oa['avg_response_time_ms']:.2f}" if oa.get("avg_response_time_ms") is not None else "N/A",
            f"{gm['avg_response_time_ms']:.2f}" if gm.get("avg_response_time_ms") is not None else "N/A",
        ),
    ]
    for label, v_oa, v_gm in table_rows:
        lines.append(f"| {label} | {v_oa} | {v_gm} |")

    if metrics.get("status_note"):
        lines.extend(["", "## 3. Execution Status Note", f"- {metrics['status_note']}"])

    lines.extend([
        "",
        "## 4. Saved Output Files",
        f"- Claim-level results JSONL: `{metrics['output_files']['claim_results']}`",
        f"- Comparison metrics JSON: `{metrics['output_files']['comparison_metrics']}`",
        f"- Comparison report Markdown: `{metrics['output_files']['comparison_report']}`",
    ])
    return "\n".join(lines)


def verify_and_compare_llm_answers(
    questions_path: Path,
    responses_path: Path,
    out_dir: Path,
    pubmed_fn: Callable[[str, int], list[dict[str, Any]]] = pubmed_search,
    who_retriever: WHOGuidelineRetriever | None = None,
    nli_loader: Callable[[], Any] = load_nli,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Verify saved GPT and Gemini answers using the exact same shared pipeline."""
    out_dir.mkdir(parents=True, exist_ok=True)
    claim_results_path = out_dir / "claim_verification_results.jsonl"
    metrics_path = out_dir / "comparison_metrics.json"
    report_path = out_dir / "llm_comparison_report.md"

    questions_data = json.loads(questions_path.read_text(encoding="utf-8"))
    benchmark_questions = questions_data.get("questions") or []
    raw_rows = load_benchmark_responses(responses_path)

    retriever = EvidenceRetriever(
        pubmed_fn=pubmed_fn,
        who_retriever=who_retriever or WHOGuidelineRetriever(),
    )

    by_provider_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_provider_verified: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_verified_records: list[dict[str, Any]] = []

    total_rows = len(raw_rows)
    for idx, row in enumerate(raw_rows, start=1):
        prov = str(row.get("provider") or "").lower()
        if not prov:
            continue
        by_provider_raw[prov].append(row)

        if row.get("status") != "ok" or not str(row.get("answer") or "").strip():
            rec = {
                "question_id": row.get("question_id"),
                "category": row.get("category"),
                "question": row.get("question"),
                "provider": prov,
                "model": row.get("model"),
                "generation_status": row.get("status") or "missing",
                "verification_status": "skipped_no_generated_answer",
                "response_time_ms": row.get("response_time_ms"),
                "claims": [],
                "summary": {"SUPPORTED": 0, "UNSUPPORTED": 0, "CONTRADICTED": 0},
                "error": row.get("error"),
            }
            by_provider_verified[prov].append(rec)
            all_verified_records.append(rec)
            if progress_cb:
                progress_cb(idx, total_rows, f"Skipped {row.get('question_id')} ({prov})")
            continue

        try:
            ver = verify_single_answer(
                question=str(row.get("question") or ""),
                answer=str(row.get("answer") or ""),
                retriever=retriever,
                nli_loader=nli_loader,
            )
            rec = {
                "question_id": row.get("question_id"),
                "category": row.get("category"),
                "question": row.get("question"),
                "provider": prov,
                "model": row.get("model"),
                "generation_status": "ok",
                "verification_status": "verified",
                "response_time_ms": row.get("response_time_ms"),
                "answer": row.get("answer"),
                **ver,
            }
        except Exception as exc:
            logger.warning("Verification failed for %s [%s]: %s", row.get("question_id"), prov, exc)
            rec = {
                "question_id": row.get("question_id"),
                "category": row.get("category"),
                "question": row.get("question"),
                "provider": prov,
                "model": row.get("model"),
                "generation_status": "ok",
                "verification_status": "error",
                "response_time_ms": row.get("response_time_ms"),
                "claims": [],
                "summary": {"SUPPORTED": 0, "UNSUPPORTED": 0, "CONTRADICTED": 0},
                "error": str(exc),
            }

        by_provider_verified[prov].append(rec)
        all_verified_records.append(rec)
        if progress_cb:
            progress_cb(idx, total_rows, f"Verified {row.get('question_id')} ({prov})")

    with claim_results_path.open("w", encoding="utf-8") as fh:
        for rec in all_verified_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    providers_list = sorted(set(["openai", "gemini"]) | set(by_provider_raw.keys()))
    provider_metrics = {
        prov: compute_provider_stats(by_provider_raw.get(prov, []), by_provider_verified.get(prov, []))
        for prov in providers_list
    }

    status_note = ""
    if not raw_rows:
        status_note = (
            f"No saved benchmark answers were found at `{responses_path}`. "
            "Configure `OPENAI_API_KEY` and `GEMINI_API_KEY` in `backend/.env` and run "
            "`python scripts/run_llm_benchmark.py` before re-running `python scripts/compare_llm_answers.py`."
        )

    metrics = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "questions_file": str(questions_path),
        "responses_file": str(responses_path),
        "benchmark_question_count": len(benchmark_questions),
        "nli_model_resolved": resolve_nli_model_path(),
        "providers": provider_metrics,
        "status_note": status_note,
        "output_files": {
            "claim_results": str(claim_results_path),
            "comparison_metrics": str(metrics_path),
            "comparison_report": str(report_path),
        },
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path.write_text(render_comparison_markdown(metrics), encoding="utf-8")
    return metrics
