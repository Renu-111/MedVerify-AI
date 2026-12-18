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

from .offline_multilingual import (
    LANG_BY_CODE,
    OfflineASRError,
    OfflineTranslationError,
    OfflineTranslator,
    detect_language,
    transcribe_audio_offline,
)


def _split_multilingual_sentences(text: str) -> list[str]:
    """Segment Indic or Latin text into sentence units while keeping original wording intact."""
    parts = [p.strip() for p in re.split(r"(?<=[।॥.!?؟])\s+|\n+", (text or "").strip()) if p.strip()]
    return parts or ([text.strip()] if text and text.strip() else [])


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

    # Step 4: Translate question & answer to English for the existing MedVerify-AI verifier
    if lang_code == "en":
        q_en = orig_q
        ans_en = orig_ans
        orig_sentences = _split_multilingual_sentences(orig_ans)
        trans_backend = "none (English input)"
    else:
        q_en = tr.translate(orig_q, source_lang=lang_code, target_lang="en")
        orig_sentences = _split_multilingual_sentences(orig_ans)
        if len(orig_sentences) > 1:
            translated_claims_en = [tr.translate(s, source_lang=lang_code, target_lang="en") for s in orig_sentences]
            ans_en = " ".join(translated_claims_en)
        else:
            ans_en = tr.translate(orig_ans, source_lang=lang_code, target_lang="en")
            translated_claims_en = split_claims(ans_en) or [ans_en]
        trans_backend = tr.last_backend

    # Step 5 & 6: Existing MedVerify-AI claim extraction, PubMed + WHO retrieval, and DeBERTa NLI
    claims_en = split_claims(ans_en) or ([ans_en] if ans_en else [])
    retriever = EvidenceRetriever(
        pubmed_fn=pubmed_fn,
        who_retriever=who_retriever or WHOGuidelineRetriever(),
    )

    results: list[dict[str, Any]] = []
    for idx, claim_en in enumerate(claims_en):
        ev = retriever.retrieve(question=q_en, claim=claim_en, pubmed_n=5, who_k=2)
        ver = verify_claim(
            claim_en,
            ev["pubmed_articles"],
            who_passages=ev["who_passages"],
            nli_loader=nli_loader,
        )
        orig_claim = (
            orig_sentences[idx]
            if idx < len(orig_sentences)
            else (orig_ans if lang_code != "en" else claim_en)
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
        corrected_orig = tr.translate(corrected_en, source_lang="en", target_lang=lang_code)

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
