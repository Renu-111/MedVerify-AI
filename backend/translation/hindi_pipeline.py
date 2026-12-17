"""Hindi medical question translation, claim extraction, integrity validation, and verification.

Preserves original Hindi text, negation cues, dosages, units, and medical terms.
Reuses MedVerify AI's existing PubMed, WHO, MiniLM, and fine-tuned DeBERTa verifier
without modifying or retraining the English NLI checkpoint.
"""

from __future__ import annotations

import os
import re
import unicodedata
from typing import Any, Callable

import requests

if __package__ and __package__.startswith("backend."):
    from ..evidence_retrieval import EvidenceRetriever, WHOGuidelineRetriever, pubmed_search
    from ..llm_providers import LLMError, ProviderManager
    from ..verification import load_nli, verify_claim
else:
    from evidence_retrieval import EvidenceRetriever, WHOGuidelineRetriever, pubmed_search
    from llm_providers import LLMError, ProviderManager
    from verification import load_nli, verify_claim

HINDI_LABEL_MAP: dict[str, str] = {
    "SUPPORTED": "समर्थित (Supported)",
    "CONTRADICTED": "विरोधाभासी (Contradicted)",
    "UNSUPPORTED": "अपर्याप्त साक्ष्य (Insufficient evidence)",
    "MANUAL_REVIEW": "मैनुअल समीक्षा आवश्यक (Manual review required)",
}

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")

HINDI_NEGATION_MARKERS: tuple[str, ...] = (
    "नहीं",
    "कभी नहीं",
    "बिना",
    "रहित",
    "मना",
    "निषेध",
    "अनुपस्थित",
    "अप्रभावी",
    "न",
    "मत",
)

ENGLISH_NEGATION_MARKERS: tuple[str, ...] = (
    "no",
    "not",
    "never",
    "without",
    "neither",
    "nor",
    "none",
    "nothing",
    "absent",
    "absence",
    "avoid",
    "contraindicated",
    "ineffective",
    "cannot",
    "can't",
    "won't",
    "don't",
    "doesn't",
    "didn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "lack",
    "lacks",
)

TRANSLATION_SYSTEM_PROMPT = (
    "You are a precise medical translator. Translate the given Hindi medical text into clear, "
    "literal English. Strictly preserve all negations (e.g., not, no, never, without, avoid), "
    "numbers, dosages, units (mg, mL, mmHg, °C, %), and medical terminology. "
    "Do not add explanations, opinions, or extra facts. Output ONLY the English translation."
)

HINDI_ANSWER_SYSTEM_PROMPT = (
    "आप एक चिकित्सा जानकारी सहायक हैं। दिए गए चिकित्सकीय प्रश्न का उत्तर स्पष्ट, तथ्यात्मक हिंदी में "
    "3 से 5 वाक्यों में दें ताकि प्रत्येक दावे की जांच चिकित्सा साक्ष्यों से की जा सके। "
    "संख्याओं, खुराक (dosages), इकाइयों और नकारात्मक शब्दों (जैसे नहीं, बिना, कभी नहीं) को स्पष्ट रखें। "
    "व्यक्तिगत निदान या नुस्खा न दें।"
)


class TranslationError(Exception):
    """Raised when translation fails or no translation backend is available."""


def detect_language(text: str) -> str:
    """Return 'hi' if text contains Devanagari script, else 'en'."""
    if _DEVANAGARI_RE.search(text or ""):
        return "hi"
    return "en"


def normalize_hindi_text(text: object) -> str:
    """Apply non-destructive Unicode NFC normalization while preserving Hindi text, numbers, and units."""
    if text is None or not isinstance(text, str):
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = re.sub(r"[ \t\r\f\v]+", " ", cleaned)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned)
    return cleaned.strip()


def split_hindi_claims(text: str) -> list[str]:
    """Segment Hindi medical prose into individual claims using poorna viram (।) and punctuation."""
    norm = normalize_hindi_text(text)
    if not norm:
        return []

    raw_sents = re.split(r"(?<=[।॥.!?])\s+|\n+", norm)
    claims: list[str] = []
    for sent in raw_sents:
        cleaned = re.sub(r"^(?:[\-\*\u2022]+\s+|\d+[\.\)]\s+)", "", sent).strip()
        if len(cleaned.split()) >= 3:
            claims.append(cleaned)
    return claims


def extract_numbers(text: str) -> list[str]:
    """Extract normalized numeric tokens (converting Devanagari ०-९ digits to ASCII 0-9)."""
    ascii_text = (text or "").translate(_DEVANAGARI_DIGITS)
    return _NUMBER_RE.findall(ascii_text)


def extract_hindi_negations(text: str) -> list[str]:
    """Detect Hindi negation markers using Devanagari word-boundary matching."""
    norm = normalize_hindi_text(text)
    if not norm:
        return []
    found: list[str] = []
    for marker in HINDI_NEGATION_MARKERS:
        # Match standalone token (bounded by whitespace, punctuation, or string edges)
        pattern = rf"(?:^|[\s,।॥.!?\"'()])({re.escape(marker)})(?:$|[\s,।॥.!?\"'()])"
        if re.search(pattern, norm):
            found.append(marker)
    return found


def extract_english_negations(text: str) -> list[str]:
    """Detect English negation markers in translated text."""
    if not text:
        return []
    found: list[str] = []
    lower = text.lower()
    for marker in ENGLISH_NEGATION_MARKERS:
        if re.search(rf"\b{re.escape(marker)}\b", lower):
            found.append(marker)
    return found


def validate_translation_integrity(source_hi: str, translated_en: str) -> tuple[bool, list[str]]:
    """Verify that translation did not drop negations, numbers/dosages, or introduce unexpected polarity flips."""
    issues: list[str] = []
    if not translated_en or not translated_en.strip():
        return False, ["Empty translation output."]

    src_nums = extract_numbers(source_hi)
    dst_nums = extract_numbers(translated_en)
    missing_nums = [n for n in src_nums if n not in dst_nums]
    if missing_nums:
        issues.append(f"Numeric/dosage value(s) missing after translation: {missing_nums}")

    src_negs = extract_hindi_negations(source_hi)
    dst_negs = extract_english_negations(translated_en)
    if src_negs and not dst_negs:
        issues.append(f"Negation cue(s) {src_negs} from Hindi claim were lost in English translation.")
    elif not src_negs and dst_negs:
        issues.append(f"Unexpected negation cue(s) {dst_negs} introduced during translation.")

    return len(issues) == 0, issues


DEFAULT_LOCAL_HI_EN_MODEL = "Helsinki-NLP/opus-mt-hi-en"
_LOCAL_TRANSLATOR_CACHE: dict[str, tuple[Any, Any]] = {}


def _prepare_hindi_for_local_translation(text: str) -> str:
    """Normalize Unicode NFC and Devanagari digits (०-९ -> 0-9) for local translation."""
    return normalize_hindi_text(text).translate(_DEVANAGARI_DIGITS)


def load_local_hi_en_translator(model_name: str | None = None) -> tuple[Any, Any]:
    """Lazily load and cache the local Hugging Face Hindi-to-English Seq2Seq translator."""
    resolved = (model_name or os.getenv("LOCAL_TRANSLATION_MODEL", "")).strip() or DEFAULT_LOCAL_HI_EN_MODEL
    if resolved in _LOCAL_TRANSLATOR_CACHE:
        return _LOCAL_TRANSLATOR_CACHE[resolved]
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise TranslationError(f"transformers is required for local translation: {exc}") from exc

    try:
        try:
            tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(resolved, local_files_only=True)
        except OSError:
            tokenizer = AutoTokenizer.from_pretrained(resolved)
            model = AutoModelForSeq2SeqLM.from_pretrained(resolved)
    except Exception as exc:
        raise TranslationError(f"Failed to load local translation model '{resolved}': {exc}") from exc

    _LOCAL_TRANSLATOR_CACHE[resolved] = (tokenizer, model)
    return tokenizer, model


class HindiTranslator:
    """Translate Hindi medical questions and claims into English without requiring paid API credits."""

    def __init__(
        self,
        provider_manager: ProviderManager | None = None,
        translate_fn: Callable[[str, str, str], str] | None = None,
        timeout: float = 20.0,
        local_model_name: str | None = None,
    ) -> None:
        self.provider_manager = provider_manager or ProviderManager()
        self.translate_fn = translate_fn
        self.timeout = timeout
        self.local_model_name = local_model_name
        self.last_backend: str | None = None

    def _translate_local(self, text: str, source_lang: str, target_lang: str) -> str:
        if source_lang != "hi" or target_lang != "en":
            raise TranslationError(f"Local translator supports hi->en only (got {source_lang}->{target_lang}).")
        prepared = _prepare_hindi_for_local_translation(text)
        tokenizer, model = load_local_hi_en_translator(self.local_model_name)
        try:
            inputs = tokenizer(prepared, return_tensors="pt", truncation=True, max_length=256)
            outputs = model.generate(**inputs, max_new_tokens=160)
            translated = str(tokenizer.decode(outputs[0], skip_special_tokens=True) or "").strip()
        except Exception as exc:
            raise TranslationError(f"Local translation inference failed: {exc}") from exc
        if not translated:
            raise TranslationError("Local translation model returned empty output.")
        resolved_model = self.local_model_name or os.getenv("LOCAL_TRANSLATION_MODEL", "").strip() or DEFAULT_LOCAL_HI_EN_MODEL
        self.last_backend = f"local:{resolved_model}"
        return translated

    def _translate_libre(self, text: str, source_lang: str, target_lang: str) -> str:
        libre_url = os.getenv("LIBRETRANSLATE_URL", "").strip()
        if not libre_url:
            raise TranslationError("LIBRETRANSLATE_URL is not configured.")
        try:
            resp = requests.post(
                libre_url,
                json={"q": text, "source": source_lang, "target": target_lang, "format": "text"},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            translated = str((resp.json() or {}).get("translatedText") or "").strip()
        except Exception as exc:
            raise TranslationError(f"LibreTranslate request failed: {exc}") from exc
        if not translated:
            raise TranslationError("LibreTranslate returned an empty translation.")
        self.last_backend = "libretranslate"
        return translated

    def _translate_llm(self, llm_name: str, text: str, source_lang: str, target_lang: str) -> str:
        prov = self.provider_manager.get_provider(llm_name)
        if not prov.is_configured():
            raise TranslationError(f"TRANSLATION_PROVIDER='{llm_name}' is selected but its API key is not configured.")
        try:
            res = self.provider_manager.generate(
                provider_name=llm_name,
                question=f"Translate from {source_lang} to {target_lang}:\n{text}",
                temperature=0.0,
                max_tokens=400,
                system_prompt=TRANSLATION_SYSTEM_PROMPT,
            )
            translated = str(res["answer"] or "").strip()
        except LLMError as exc:
            raise TranslationError(f"LLM translation failed ({llm_name}): {exc}") from exc
        if not translated:
            raise TranslationError(f"LLM translation ({llm_name}) returned empty output.")
        self.last_backend = llm_name
        return translated

    def translate(self, text: str, source_lang: str = "hi", target_lang: str = "en") -> str:
        """Translate `text` from `source_lang` to `target_lang` preserving medical meaning."""
        clean = normalize_hindi_text(text)
        if not clean:
            raise TranslationError("Cannot translate empty text.")

        if self.translate_fn is not None:
            out = str(self.translate_fn(clean, source_lang, target_lang) or "").strip()
            if not out:
                raise TranslationError("Translation function returned empty output.")
            self.last_backend = "custom"
            return out

        preferred = os.getenv("TRANSLATION_PROVIDER", "auto").strip().lower()
        errors: list[str] = []

        if preferred in {"openai", "gemini", "nvidia"}:
            try:
                return self._translate_llm(preferred, clean, source_lang, target_lang)
            except TranslationError as exc:
                errors.append(str(exc))
                # Fall back to non-paid local / LibreTranslate when LLM fails (e.g. HTTP 429 quota)
                for fn in (self._translate_local, self._translate_libre):
                    try:
                        return fn(clean, source_lang, target_lang)
                    except TranslationError as fb_exc:
                        errors.append(str(fb_exc))
                raise TranslationError(" | ".join(errors))

        if preferred == "libretranslate":
            try:
                return self._translate_libre(clean, source_lang, target_lang)
            except TranslationError as exc:
                errors.append(str(exc))
                try:
                    return self._translate_local(clean, source_lang, target_lang)
                except TranslationError as fb_exc:
                    errors.append(str(fb_exc))
                raise TranslationError(" | ".join(errors))

        # Default ('auto' or 'local'): prefer local Hindi-to-English model (zero paid API credits)
        try:
            return self._translate_local(clean, source_lang, target_lang)
        except TranslationError as exc:
            errors.append(str(exc))

        if preferred == "auto":
            if os.getenv("LIBRETRANSLATE_URL", "").strip():
                try:
                    return self._translate_libre(clean, source_lang, target_lang)
                except TranslationError as exc:
                    errors.append(str(exc))
            for cand in ("nvidia", "openai", "gemini"):
                if self.provider_manager.get_provider(cand).is_configured():
                    try:
                        return self._translate_llm(cand, clean, source_lang, target_lang)
                    except TranslationError as exc:
                        errors.append(str(exc))

        raise TranslationError(
            " | ".join(errors)
            if errors
            else "No translation backend is available."
        )


def verify_hindi_medical_query(
    question_hi: str,
    answer_hi: str | None = None,
    provider_name: str | None = None,
    model: str | None = None,
    translator: HindiTranslator | None = None,
    provider_manager: ProviderManager | None = None,
    pubmed_fn: Callable[[str, int], list[dict[str, Any]]] = pubmed_search,
    who_retriever: WHOGuidelineRetriever | None = None,
    nli_loader: Callable[[], Any] = load_nli,
) -> dict[str, Any]:
    """Execute the end-to-end Hindi question translation, generation, and claim verification flow."""
    orig_q_hi = normalize_hindi_text(question_hi)
    if not orig_q_hi:
        raise ValueError("'question' is required.")

    pm = provider_manager or ProviderManager()
    tr = translator or HindiTranslator(provider_manager=pm)
    who_ret = who_retriever or WHOGuidelineRetriever()
    retriever = EvidenceRetriever(pubmed_fn=pubmed_fn, who_retriever=who_ret)

    # 1. Translate Hindi question -> English for PubMed / WHO retrieval
    if detect_language(orig_q_hi) == "hi":
        question_en = tr.translate(orig_q_hi, source_lang="hi", target_lang="en")
        q_ok, q_issues = validate_translation_integrity(orig_q_hi, question_en)
    else:
        question_en = orig_q_hi
        q_ok, q_issues = True, []

    # 2. Generate Hindi answer if caller did not provide one
    generation_meta: dict[str, Any] = {
        "provider": None,
        "model": None,
        "response_time_ms": None,
        "generated": False,
    }
    if answer_hi is not None and answer_hi.strip():
        orig_ans_hi = normalize_hindi_text(answer_hi)
    else:
        selected_prov = (provider_name or "").strip().lower()
        if not selected_prov:
            for cand in ("nvidia", "gemini", "openai"):
                if pm.get_provider(cand).is_configured():
                    selected_prov = cand
                    break
        if not selected_prov:
            selected_prov = "openai"
        gen = pm.generate(
            provider_name=selected_prov,
            question=orig_q_hi,
            model=model,
            temperature=0.2,
            max_tokens=512,
            system_prompt=HINDI_ANSWER_SYSTEM_PROMPT,
        )
        orig_ans_hi = normalize_hindi_text(gen["answer"])
        generation_meta = {
            "provider": gen["provider"],
            "model": gen["model"],
            "response_time_ms": gen["response_time_ms"],
            "generated": True,
        }

    # 3. Extract original Hindi claims
    claims_hi = split_hindi_claims(orig_ans_hi)
    if not claims_hi and orig_ans_hi:
        claims_hi = [orig_ans_hi]

    # 4. Translate and verify each claim through the existing English DeBERTa verifier
    claim_results: list[dict[str, Any]] = []
    for claim_hi in claims_hi:
        try:
            claim_en = tr.translate(claim_hi, source_lang="hi", target_lang="en") if detect_language(claim_hi) == "hi" else claim_hi
        except TranslationError as exc:
            claim_results.append(
                {
                    "original_claim_hi": claim_hi,
                    "translated_claim_en": None,
                    "label": "MANUAL_REVIEW",
                    "hindi_label": HINDI_LABEL_MAP["MANUAL_REVIEW"],
                    "confidence": 0.0,
                    "method": "translation_error",
                    "manual_review_required": True,
                    "review_reason": str(exc),
                    "flag_reason": f"अनुवाद विफल होने के कारण मैनुअल समीक्षा आवश्यक है। ({exc})",
                    "evidence": [],
                }
            )
            continue

        intact, issues = validate_translation_integrity(claim_hi, claim_en)
        if not intact:
            reason_str = "; ".join(issues)
            claim_results.append(
                {
                    "original_claim_hi": claim_hi,
                    "translated_claim_en": claim_en,
                    "label": "MANUAL_REVIEW",
                    "hindi_label": HINDI_LABEL_MAP["MANUAL_REVIEW"],
                    "confidence": 0.0,
                    "method": "translation_integrity_check",
                    "manual_review_required": True,
                    "review_reason": reason_str,
                    "flag_reason": f"अनुवाद में संख्या या नकारात्मक अर्थ बदलने की आशंका के कारण मैनुअल समीक्षा आवश्यक है। ({reason_str})",
                    "evidence": [],
                }
            )
            continue

        # Retrieve live English evidence from PubMed & WHO and run existing DeBERTa verifier
        ev = retriever.retrieve(question=question_en, claim=claim_en, pubmed_n=5, who_k=2)
        ver = verify_claim(
            claim_en,
            ev["pubmed_articles"],
            who_passages=ev["who_passages"],
            nli_loader=nli_loader,
        )
        # Never mark as CONTRADICTED when no evidence exists
        label = ver["label"]
        if not ver.get("evidence") and label == "CONTRADICTED":
            label = "UNSUPPORTED"

        if label == "CONTRADICTED":
            flag_reason = (
                "प्राप्त PubMed/WHO चिकित्सा साक्ष्य इस दावे के विपरीत हैं (Contradicted by retrieved evidence)।"
            )
        elif label == "UNSUPPORTED" and not ver.get("evidence"):
            flag_reason = (
                "इस दावे के लिए कोई प्रासंगिक PubMed या WHO साक्ष्य नहीं मिला, इसलिए इसे प्रमाणित नहीं किया जा सका "
                "(No relevant PubMed or WHO evidence found)."
            )
        elif label == "UNSUPPORTED":
            flag_reason = (
                "प्राप्त PubMed/WHO साक्ष्य इस दावे की पुष्टि या खंडन करने के लिए अपर्याप्त हैं "
                "(Retrieved evidence is neutral/insufficient to verify this claim)."
            )
        else:
            flag_reason = (
                "प्राप्त PubMed/WHO चिकित्सा साक्ष्य इस दावे का समर्थन करते हैं (Supported by retrieved evidence)."
            )

        claim_results.append(
            {
                "original_claim_hi": claim_hi,
                "translated_claim_en": claim_en,
                "label": label,
                "hindi_label": HINDI_LABEL_MAP.get(label, label),
                "confidence": ver["confidence"],
                "method": ver["method"],
                **({"scores": ver["scores"]} if "scores" in ver else {}),
                "manual_review_required": False,
                "review_reason": None,
                "flag_reason": flag_reason,
                "evidence": ver["evidence"],
            }
        )

    summary = {
        lbl: sum(1 for r in claim_results if r["label"] == lbl)
        for lbl in ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "MANUAL_REVIEW")
    }
    hindi_summary = {HINDI_LABEL_MAP[k]: v for k, v in summary.items()}

    return {
        "language": "hi",
        "original_question_hi": orig_q_hi,
        "translated_question_en": question_en,
        "translation_backend": tr.last_backend,
        "question_translation_warnings": [] if q_ok else q_issues,
        "answer_hi": orig_ans_hi,
        **generation_meta,
        "claims": claim_results,
        "summary": summary,
        "hindi_summary": hindi_summary,
    }
