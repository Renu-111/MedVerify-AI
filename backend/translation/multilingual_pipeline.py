"""End-to-end offline multilingual medical answer verification pipeline.

Implements Steps 1-9:
1. Accept text or voice (WAV base64) in any supported language.
2. Automatically detect original language (preserving it throughout).
3. Convert voice notes to text via local Whisper ASR when audio is supplied.
4. Translate question & chatbot answer to English via offline NLLB-200.
5. Run existing MedVerify-AI claim extraction, PubMed + WHO retrieval, and DeBERTa NLI.
6. Generate a Simple English, patient-friendly corrected answer grounded in evidence.
7. Translate the corrected answer back into the user's original detected language.
8. Return BOTH English and original-language corrected answers + claim-level analysis.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Callable

if __package__ and __package__.startswith("backend."):
    from ..claim_extraction import split_claims
    from ..evidence_retrieval import EvidenceRetriever, WHOGuidelineRetriever, pubmed_search
    from ..verification import (
        compute_verification_status,
        load_nli,
        plain_language_corrected_answer,
        verify_claim,
    )
else:
    from claim_extraction import split_claims
    from evidence_retrieval import EvidenceRetriever, WHOGuidelineRetriever, pubmed_search
    from verification import (
        compute_verification_status,
        load_nli,
        plain_language_corrected_answer,
        verify_claim,
    )

from .hindi_pipeline import extract_english_negations, extract_hindi_negations, extract_numbers
from .offline_multilingual import (
    _SENTENCE_SPLIT_RE,
    LANG_BY_CODE,
    OfflineASRError,
    OfflineTranslationError,
    OfflineTranslator,
    detect_language,
    transcribe_audio_offline,
)


def _split_multilingual_sentences(text: str) -> list[str]:
    """Segment Indic or Latin text into sentence units while keeping original wording intact."""
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split((text or "").strip()) if p.strip()]
    return parts or ([text.strip()] if text and text.strip() else [])


_NUMBER_WORDS = {
    w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten".split())
}


def _translation_issues(source: str, translated: str, lang_code: str) -> list[str]:
    """Catch translations that changed a number/dosage, or (Hindi) dropped or added a negation."""
    issues: list[str] = []
    ascii_src = "".join(str(unicodedata.digit(ch)) if ch.isdigit() else ch for ch in source)
    found = set(extract_numbers(translated))
    found |= {_NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", translated.lower()) if w in _NUMBER_WORDS}
    missing = [n for n in extract_numbers(ascii_src) if n not in found]
    if missing:
        issues.append(f"number(s) {', '.join(missing)} missing after translation")
    if lang_code == "hi":
        src_neg, dst_neg = extract_hindi_negations(source), extract_english_negations(translated)
        if src_neg and not dst_neg:
            issues.append("a negation such as 'not' was lost in translation")
        elif dst_neg and not src_neg:
            issues.append("a negation such as 'not' was added in translation")
    return issues


def verify_multilingual_answer(
    *,
    question: str = "",
    answer: str = "",
    question_audio_base64: str | None = None,
    answer_audio_base64: str | None = None,
    language: str | None = None,
    translator: OfflineTranslator | None = None,
    asr_fn: Callable[[str, str | None], dict[str, Any]] = transcribe_audio_offline,
    pubmed_fn: Callable[[str, int], list[dict[str, Any]]] = pubmed_search,
    who_retriever: WHOGuidelineRetriever | None = None,
    nli_loader: Callable[[], Any] = load_nli,
) -> dict[str, Any]:
    """Execute the complete offline multilingual verification workflow."""
    lang_hint = None if not language or language.strip().lower() in {"", "auto"} else language.strip().lower()
    if lang_hint and lang_hint not in LANG_BY_CODE:
        raise ValueError(f"Unsupported language '{lang_hint}'.")

    orig_q = (question or "").strip()
    orig_ans = (answer or "").strip()
    asr_used = False

    # Step 1 & 3: Optional voice transcription via local Whisper ASR
    if question_audio_base64 and not orig_q:
        q_asr = asr_fn(question_audio_base64, lang_hint)
        orig_q = q_asr["transcript"]
        asr_used = True
        if not lang_hint:
            lang_hint = q_asr["detected_language"]["code"]

    if answer_audio_base64 and not orig_ans:
        ans_asr = asr_fn(answer_audio_base64, lang_hint)
        orig_ans = ans_asr["transcript"]
        asr_used = True
        if not lang_hint:
            lang_hint = ans_asr["detected_language"]["code"]

    if not orig_q or not orig_ans:
        raise ValueError("Both 'question' and 'answer' (as text or voice recording) are required.")

    # Step 2: Detect and preserve original language
    detected = detect_language(orig_ans if len(orig_ans) >= len(orig_q) else orig_q, hint=lang_hint)
    lang_code = detected["code"]

    tr = translator or OfflineTranslator()

    # Step 4: Translate question & answer to English for the existing MedVerify-AI verifier.
    # Each piece is translated only if it is not already English (mixed-language input is common).
    trans_backend = "none (English input)"

    def to_english(text: str) -> tuple[str, str]:
        nonlocal trans_backend
        if detect_language(text)["code"] == "en":
            return text, "en"
        src = detect_language(text, hint=lang_code)["code"]
        out = tr.translate(text, source_lang=src, target_lang="en")
        trans_backend = tr.last_backend
        return out, src

    q_en, _ = to_english(orig_q)

    # Step 5: Split claims sentence by sentence so every English claim keeps its own original sentence.
    ans_parts: list[str] = []
    claims: list[tuple[str, str, list[str]]] = []  # (English claim, original sentence, translation issues)
    if lang_code == "en" and detect_language(orig_ans)["code"] == "en":
        ans_parts.append(orig_ans)
        claims = [(c, c, []) for c in split_claims(orig_ans)]
    else:
        for sentence in _split_multilingual_sentences(orig_ans):
            sentence_en, src = to_english(sentence)
            ans_parts.append(sentence_en)
            issues = _translation_issues(sentence, sentence_en, src) if src != "en" else []
            claims.extend((c, sentence, issues) for c in split_claims(sentence_en))
    ans_en = " ".join(ans_parts)
    if not claims and ans_en:
        claims = [(ans_en, orig_ans, [])]

    retriever = EvidenceRetriever(
        pubmed_fn=pubmed_fn,
        who_retriever=who_retriever or WHOGuidelineRetriever(),
    )

    results: list[dict[str, Any]] = []
    for claim_en, orig_claim, issues in claims:
        if issues:
            # A wrong dosage or a lost "not" would give a confidently wrong verdict, so do not judge it.
            results.append(
                {
                    "claim": claim_en,
                    "original_claim": orig_claim,
                    "translated_claim_en": claim_en,
                    "label": "UNSUPPORTED",
                    "confidence": 0.0,
                    "method": "translation_integrity_check",
                    "manual_review_required": True,
                    "message": f"Not checked: the translation may have changed the meaning ({'; '.join(issues)}). "
                    "Please have a person review this claim.",
                    "evidence": [],
                }
            )
            continue
        ev = retriever.retrieve(question=q_en, claim=claim_en, pubmed_n=5, who_k=2)
        ver = verify_claim(
            claim_en,
            ev["pubmed_articles"],
            who_passages=ev["who_passages"],
            nli_loader=nli_loader,
        )
        results.append(
            {
                "claim": claim_en,
                "original_claim": orig_claim,
                "translated_claim_en": claim_en,
                **ver,
            }
        )

    counts = {
        lbl: sum(1 for r in results if r["label"] == lbl)
        for lbl in ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED")
    }
    verification_status = compute_verification_status(results)

    # Step 7: Plain-language corrected answer in Simple English
    corrected_en = plain_language_corrected_answer(results)

    # Step 8 & 9: Translate Simple English corrected answer back to user's original language
    if lang_code == "en":
        corrected_orig = corrected_en
    else:
        try:
            corrected_orig = tr.translate(corrected_en, source_lang="en", target_lang=lang_code)
        except OfflineTranslationError:
            corrected_orig = ""  # keep the finished verification; the page then shows only the English answer

    return {
        "detected_language": detected,
        "original_question": orig_q,
        "original_answer": orig_ans,
        "translated_question_en": q_en,
        "translated_answer_en": ans_en,
        "translation_backend": trans_backend,
        "asr_used": asr_used,
        "verification_status": verification_status,
        "summary": counts,
        "results": results,
        "corrected_answer": corrected_en,
        "corrected_answer_en": corrected_en,
        "corrected_answer_original_lang": corrected_orig,
    }
