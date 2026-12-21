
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

    return {**judge_ranked_evidence(claim, top, nli), "source_status": source_status}


# A contradiction only counts when the passage is on-topic and the conflict is real. NLI models
# often answer "contradiction" for unrelated or merely different sentences; the previous logic took
# the max contradiction score over *any* of the top passages (e.g. a heart-attack claim was
# "contradicted" by a sentence about childhood migraines), which flagged ~1 in 6 true claims.
CONTRA_MIN_SIMILARITY = 0.4
_ABSOLUTE_NEGATIONS = {"no", "not", "never", "none", "cannot", "without", "neither", "nor"}


def _nli_scores(nli: Any, premise: str, hypothesis: str) -> dict[str, float]:
    scores = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
    for item in nli([{"text": premise, "text_pair": hypothesis}])[0]:
        label = item["label"].lower()
        if label in scores:
            scores[label] = float(item["score"])
    return scores


def _claim_only_negation(claim: str, evidence: str) -> bool:
    words = lambda t: set(re.findall(r"[a-z]+", t.lower()))  # noqa: E731
    return bool((words(claim) & _ABSOLUTE_NEGATIONS) - words(evidence))


def judge_ranked_evidence(claim: str, top: list, nli: Any) -> dict[str, Any]:
    """Decide SUPPORTED / CONTRADICTED / UNSUPPORTED from ranked (similarity, sentence, meta) passages.

    Each passage is judged on its own. SUPPORTED needs one passage that entails the claim.
    CONTRADICTED needs an on-topic passage whose contradiction also holds in the reverse direction
    (claim -> evidence), or a strong contradiction where the claim makes an absolute negative
    statement ("never", "not") the evidence does not share.
    """
    best_entail = (0.0, None, None)  # (score, index, scores)
    best_contra = (0.0, None, None)
    neutral_max = 0.0
    for idx, (sim, sentence, _meta) in enumerate(top):
        fwd = _nli_scores(nli, sentence, claim)
        neutral_max = max(neutral_max, fwd["neutral"])
        if fwd["entailment"] > best_entail[0]:
            best_entail = (fwd["entailment"], idx, fwd)
        if fwd["contradiction"] >= 0.6 and float(sim) >= CONTRA_MIN_SIMILARITY:
            rev = _nli_scores(nli, claim, sentence)
            confirmed = rev["contradiction"] >= 0.5 or (
                fwd["contradiction"] >= 0.9 and _claim_only_negation(claim, sentence)
            )
            if confirmed and fwd["contradiction"] > best_contra[0]:
                best_contra = (fwd["contradiction"], idx, fwd)

    if best_contra[1] is not None and best_contra[0] >= best_entail[0]:
        label, (confidence, decisive, scores) = "CONTRADICTED", best_contra
    elif best_entail[0] >= 0.55:
        label, (confidence, decisive, scores) = "SUPPORTED", best_entail
    else:
        label, decisive = "UNSUPPORTED", None
        scores = best_entail[2] or {"entailment": 0.0, "contradiction": 0.0, "neutral": neutral_max}
        confidence = max(neutral_max, 1 - max(best_entail[0], best_contra[0]))

    # Put the passage that decided the label first: corrected_answer() quotes evidence[0].
    order = list(range(len(top)))
    if decisive is not None:
        order.remove(decisive)
        order.insert(0, decisive)

    evidence = []
    for i in order:
        score, sentence, meta = top[i]
        source = meta.get("source") or ("WHO" if str(meta.get("id", "")).startswith("WHO") else "PubMed")
        evidence.append({
            "sentence": sentence,
            "source": source,
            "pmid": meta.get("pmid") or meta.get("id") or "WHO",
            "title": meta.get("title", ""),
            "url": meta.get("url", ""),
            "year": meta.get("year", ""),
            "similarity": round(float(score), 3),
        })

    return {
        "label": label,
        "confidence": round(float(confidence), 2),
        "evidence": evidence,
        "method": "nli",
        "scores": {k: round(v, 4) for k, v in scores.items()},
        "evidence_sources_used": sorted({e["source"] for e in evidence}),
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


_PLAIN_MEDICAL_TERMS: tuple[tuple[str, str], ...] = (
    ("first-line pharmacological therapy", "main starting medicine"),
    ("first-line medication", "main starting medicine"),
    ("first-line therapy", "main starting treatment"),
    ("blood glucose", "blood sugar"),
    ("glycemic", "blood sugar"),
    ("hypertension", "high blood pressure"),
    ("hypotension", "low blood pressure"),
    ("hypoglycemia", "low blood sugar"),
    ("hyperglycemia", "high blood sugar"),
    ("contraindicated", "not safe to use"),
    ("myocardial infarction", "heart attack"),
    ("cerebrovascular accident", "stroke"),
    ("antipyretic", "fever-reducing medicine"),
    ("analgesic", "pain-relief medicine"),
    ("pharmacological", "medicine-based"),
    ("dyspnea", "shortness of breath"),
    ("edema", "swelling"),
)


def simplify_medical_text(text: str) -> str:
    """Replace common clinical jargon with everyday language for patient-friendly output."""
    out = (text or "").strip()
    for term, plain in _PLAIN_MEDICAL_TERMS:
        # Whole words only (optional plural), so "hypoglycemic" or "angioedema" are never half-replaced.
        def _swap(m: re.Match[str], plain: str = plain) -> str:
            word = plain + (m.group(1) or "")
            return word[0].upper() + word[1:] if m.group(0)[0].isupper() else word

        plural = "(s?)" if plain.endswith("medicine") else "()"
        out = re.sub(rf"(?<![\w-]){re.escape(term)}{plural}(?![\w-])", _swap, out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()


def compute_verification_status(results: list[dict[str, Any]]) -> str:
    """Compute overall 5-tier verification status: Supported, Partially supported, Misleading, Unsupported, Insufficient evidence."""
    if not results:
        return "Insufficient evidence"
    labels = [r.get("label") for r in results]
    has_any_evidence = any(bool(r.get("evidence")) for r in results)
    if not has_any_evidence:
        return "Insufficient evidence"
    if any(lbl == "CONTRADICTED" for lbl in labels):
        return "Misleading"
    if all(lbl == "SUPPORTED" for lbl in labels):
        return "Supported"
    if any(lbl == "SUPPORTED" for lbl in labels):
        return "Partially supported"
    return "Unsupported"


def plain_language_corrected_answer(results: list[dict[str, Any]]) -> str:
    """Build a short, everyday-language corrected answer grounded strictly in verified evidence."""
    if not results:
        return (
            "We could not find any clear medical statements to check. "
            "Please talk to a doctor for reliable advice."
        )

    sentences: list[str] = []
    supported_count = 0
    contradicted_count = 0
    unsupported_count = 0

    for res in results:
        lbl = res.get("label")
        evidence = res.get("evidence") or []
        if lbl == "SUPPORTED":
            supported_count += 1
            sentences.append(simplify_medical_text(res.get("claim", "")))
        elif lbl == "CONTRADICTED":
            contradicted_count += 1
            if evidence:
                ev_sent = simplify_medical_text(evidence[0].get("sentence", ""))
                sentences.append(f"Be careful: medical studies do not support part of this answer. Instead, evidence shows: {ev_sent}")
            else:
                sentences.append("Be careful: medical evidence disagrees with one of the statements in this answer.")
        else:
            unsupported_count += 1

    if supported_count == 0 and contradicted_count == 0:
        sentences.append(
            "We could not find enough trusted medical studies or WHO guidance to confirm whether this answer is right or wrong."
        )
    elif unsupported_count > 0:
        sentences.append(
            "Some other parts of the answer could not be confirmed because enough trusted medical evidence was not found."
        )

    sentences.append(
        "This is general health information, not personal medical advice. Always talk to a doctor before changing any treatment."
    )
    return " ".join(s.strip() for s in sentences if s and s.strip())
