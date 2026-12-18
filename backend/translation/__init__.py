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
from .multilingual_pipeline import verify_multilingual_answer
from .offline_multilingual import (
    DEFAULT_NLLB_MODEL,
    DEFAULT_WHISPER_MODEL,
    LANG_BY_CODE,
    SUPPORTED_LANGUAGES,
    OfflineASRError,
    OfflineTranslationError,
    OfflineTranslator,
    detect_language as detect_language_offline,
    is_nllb_cached,
    is_whisper_cached,
    transcribe_audio_offline,
)

__all__ = [
    "DEFAULT_NLLB_MODEL",
    "DEFAULT_WHISPER_MODEL",
    "HINDI_LABEL_MAP",
    "HindiTranslator",
    "LANG_BY_CODE",
    "OfflineASRError",
    "OfflineTranslationError",
    "OfflineTranslator",
    "SUPPORTED_LANGUAGES",
    "TranslationError",
    "detect_language",
    "detect_language_offline",
    "extract_hindi_negations",
    "extract_numbers",
    "is_nllb_cached",
    "is_whisper_cached",
    "load_local_hi_en_translator",
    "split_hindi_claims",
    "transcribe_audio_offline",
    "validate_translation_integrity",
    "verify_hindi_medical_query",
    "verify_multilingual_answer",
]
