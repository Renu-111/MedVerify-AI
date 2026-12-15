"""Hindi medical question processing, translation, and claim-verification workflow."""

from .hindi_pipeline import (
    HINDI_LABEL_MAP,
    HindiTranslator,
    TranslationError,
    detect_language,
    extract_hindi_negations,
    extract_numbers,
    load_local_hi_en_translator,
    split_hindi_claims,
    validate_translation_integrity,
    verify_hindi_medical_query,
)

__all__ = [
    "HINDI_LABEL_MAP",
    "HindiTranslator",
    "TranslationError",
    "detect_language",
    "extract_hindi_negations",
    "extract_numbers",
    "load_local_hi_en_translator",
    "split_hindi_claims",
    "validate_translation_integrity",
    "verify_hindi_medical_query",
]
