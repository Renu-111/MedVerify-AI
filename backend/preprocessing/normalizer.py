"""Non-destructive medical text normalization and sentence segmentation.

Preserves:
- Negation cues (no, not, never, without, absent, negative, contractions, etc.)
- Stop words and clinical syntax (no stop-word removal on claims/evidence)
- Original casing and medical acronyms (e.g., PCD, HIV, EGFR, PT/PTT, HbA1c)
- Numerical values, dosages, units, ratios, and scientific notation
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Iterable

NEGATION_CUES: tuple[str, ...] = (
    "no",
    "not",
    "never",
    "neither",
    "nor",
    "none",
    "nothing",
    "nowhere",
    "without",
    "lack",
    "lacks",
    "lacking",
    "absent",
    "absence",
    "negative",
    "denies",
    "denied",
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
    "hasn't",
    "haven't",
    "hadn't",
)

_NEGATION_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in NEGATION_CUES) + r")\b",
    flags=re.IGNORECASE,
)

# Match common HTML tags only so mathematical comparisons like "p < 0.05" or "< 5 mg/dL" are preserved.
_HTML_TAG_RE = re.compile(
    r"</?(?:p|br|div|span|b|strong|i|em|u|sup|sub|ul|ol|li|a|h[1-6]|table|tr|td|th)\b[^>]*>",
    flags=re.IGNORECASE,
)
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{2,}")

# Numeric values with optional medical units, temperatures, percentages, or ratios
_NUMERIC_UNIT_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?(?:/\d+(?:[.,]\d+)?)?\s*(?:°[CF]|mg/dL|mg/kg|mg|mcg|ug|µg|g|kg|mL|L|mmHg|mm3|mm\^3|mmol/L|IU|%|years?|months?|weeks?|days?|hours?|min)?",
    flags=re.IGNORECASE,
)

_CHAR_MAP = str.maketrans(
    {
        "\u00a0": " ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
)

_nlp_sent = None


def _get_sentencizer():
    global _nlp_sent
    if _nlp_sent is None:
        try:
            import spacy

            try:
                _nlp_sent = spacy.load("en_core_web_sm")
            except Exception:
                nlp = spacy.blank("en")
                nlp.add_pipe("sentencizer")
                _nlp_sent = nlp
        except Exception:
            _nlp_sent = False
    return _nlp_sent


def normalize_medical_text(text: object, deduplicate_lines: bool = False) -> str:
    """Apply safe, non-destructive normalization to medical text.

    - Converts non-string / None safely to ""
    - Decodes HTML entities and removes benign HTML markup tags (preserving `<` math)
    - Normalizes Unicode via NFC and maps curly quotes / dashes / NBSP cleanly
    - Collapses redundant spaces while preserving casing, negation, stop words,
      numbers, dosages, units, and scientific symbols (e.g. ΔΨm, °C)
    """
    if text is None or not isinstance(text, str):
        return ""

    cleaned = html.unescape(text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = cleaned.translate(_CHAR_MAP)

    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.splitlines()]
    lines = [line for line in lines if line]
    if deduplicate_lines and lines:
        lines = list(dict.fromkeys(lines))

    normalized = "\n".join(lines)
    normalized = _MULTI_NEWLINE_RE.sub("\n", normalized).strip()
    return normalized


def normalize_text_list(items: Iterable[object], deduplicate: bool = True) -> list[str]:
    """Normalize a sequence of passages safely, skipping empty/malformed entries."""
    out: list[str] = []
    for item in items or []:
        if not isinstance(item, str):
            continue
        norm = normalize_medical_text(item)
        if norm:
            out.append(norm)
    return list(dict.fromkeys(out)) if deduplicate else out


def segment_sentences(text: str, min_words: int = 3) -> list[str]:
    """Segment normalized medical text into sentences/claims without stop-word removal."""
    norm = normalize_medical_text(text)
    if not norm:
        return []

    nlp = _get_sentencizer()
    if nlp:
        raw_sents = [sent.text for sent in nlp(norm).sents]
    else:
        raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+", norm)

    out: list[str] = []
    for sent in raw_sents:
        # Strip list-item prefixes (e.g. "1. ", "2) ", "- ", "* ") without stripping clinical numbers like "100 patients".
        cleaned = re.sub(r"^(?:[\-\*\u2022]+\s+|\d+[\.\)]\s+)", "", sent).strip()
        if len(cleaned.split()) >= min_words:
            out.append(cleaned)
    return out


def extract_negation_cues(text: str) -> list[str]:
    """Return distinct negation words detected in text (in order of appearance)."""
    if not text:
        return []
    matches = [m.group(0).lower() for m in _NEGATION_PATTERN.finditer(text)]
    return list(dict.fromkeys(matches))


def extract_numeric_unit_tokens(text: str) -> list[str]:
    """Return numeric/dosage/unit tokens detected in text for preservation auditing."""
    if not text:
        return []
    return [m.group(0).strip() for m in _NUMERIC_UNIT_RE.finditer(text) if m.group(0).strip()]
