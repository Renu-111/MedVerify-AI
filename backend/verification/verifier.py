
"""Claim-level verification against PubMed and WHO medical evidence."""

from __future__ import annotations

import re
from typing import Any, Callable

from .nli import load_nli
from .similarity import rank_evidence_passages


def verify_claim(
    claim: str,
    arts: list[dict[str, Any]],
    who_passages: list[dict[str, Any]] | None = None,
    nli_loader: Callable[[], Any] = load_nli,
) -> dict[str, Any]:
    """Verify a claim using retrieved PubMed and WHO evidence."""

    who_passages = who_passages or []

    pubmed_available = bool(arts)
    who_available = bool(who_passages)

    source_status = {
        "pubmed_available": pubmed_available,
        "who_available": who_available,
    }

    top = rank_evidence_passages(
        claim,
        arts,
        who_passages=who_passages,
        top=3,
    )

    if not top or top[0][0] < 0.15:
        return {
            "label": "UNSUPPORTED",
            "confidence": 0.0,
            "evidence": [],
            "method": "retrieval",
            "source_status": source_status,
            "message": "No sufficiently relevant medical evidence was retrieved.",
        }

    nli = nli_loader()

    if not nli:
        return {
            "label": "UNSUPPORTED",
            "confidence": 0.0,
            "evidence": [],
            "method": "nli_unavailable",
            "source_status": source_status,
            "message": "Verification model unavailable. Manual review required.",
        }

    best = {
        "entailment": 0.0,
        "contradiction": 0.0,
        "neutral": 0.0,
    }

    for _, sentence, _meta in top:
        predictions = nli([
            {"text": sentence, "text_pair": claim}
        ])

        for item in predictions[0]:
            label = item["label"].lower()

            if label in best:
                best[label] = max(best[label], float(item["score"]))

    if (
        best["contradiction"] >= 0.6
        and best["contradiction"] >= best["entailment"]
    ):
        label = "CONTRADICTED"
        confidence = best["contradiction"]

    elif best["entailment"] >= 0.55:
        label = "SUPPORTED"
        confidence = best["entailment"]

    else:
        label = "UNSUPPORTED"
        confidence = max(
            best["neutral"],
            1 - max(best["entailment"], best["contradiction"]),
        )

    evidence = []

    for score, sentence, meta in top:
        source = meta.get("source") or (
            "WHO"
            if str(meta.get("id", "")).startswith("WHO")
            else "PubMed"
        )

        evidence_id = meta.get("pmid") or meta.get("id") or "WHO"

        evidence.append({
            "sentence": sentence,
            "source": source,
            "pmid": evidence_id,
            "title": meta.get("title", ""),
            "url": meta.get("url", ""),
            "year": meta.get("year", ""),
            "similarity": round(float(score), 3),
        })

    actual_sources = sorted({
        item["source"] for item in evidence
    })

    return {
        "label": label,
        "confidence": round(float(confidence), 2),
        "evidence": evidence,
        "method": "nli",
        "scores": {
            key: round(value, 4)
            for key, value in best.items()
        },
        "source_status": source_status,
        "evidence_sources_used": actual_sources,
    }


def corrected_answer(results: list[dict[str, Any]]) -> str:
    """Construct an evidence-grounded corrected answer."""

    parts = []

    for result in results:
        evidence = result.get("evidence", [])
        citation = ""

        if evidence:
            first = evidence[0]

            if first.get("source") == "WHO":
                citation = f" [{first.get('pmid', 'WHO')}]"
            else:
                citation = f" [PMID {first.get('pmid', '')}]"

        if result.get("label") == "SUPPORTED":
            parts.append(result.get("claim", "") + citation)

        elif result.get("label") == "CONTRADICTED" and evidence:
            parts.append(
                f"Correction: evidence suggests otherwise — "
                f"\"{evidence[0]['sentence']}\"{citation}"
            )

    note = ""

    if any(r.get("label") == "UNSUPPORTED" for r in results):
        note = "Some statements could not be verified."

    return (
        " ".join(parts)
        + " "
        + note
        + " This is not medical advice; consult a clinician."
    ).strip()
