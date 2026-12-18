"""Request validation and controller orchestration for BHASHINI Translator APIs."""

from __future__ import annotations

import base64
from typing import Any, Callable

from .bhashini_service import (
    KNOWN_LANGUAGE_CODES,
    BhashiniError,
    BhashiniService,
    run_async,
)
from .hindi_pipeline import validate_translation_integrity

MAX_TEXT_CHARS = 5000
MAX_AUDIO_BASE64_CHARS = 12_000_000  # ~9 MB binary audio


def _clean_lang(value: Any, field: str) -> str:
    code = str(value or "").strip().lower()
    if not code:
        raise ValueError(f"'{field}' is required.")
    if len(code) > 10 or not code.replace("-", "").isalpha():
        raise ValueError(f"Invalid language code for '{field}'.")
    if KNOWN_LANGUAGE_CODES and code not in KNOWN_LANGUAGE_CODES:
        raise ValueError(f"Unsupported language code '{code}' for '{field}'.")
    return code


def _clean_audio_base64(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        raise ValueError("'audio_base64' is required.")
    if "," in raw and raw.lower().startswith("data:"):
        raw = raw.split(",", 1)[1].strip()
    if len(raw) > MAX_AUDIO_BASE64_CHARS:
        raise ValueError("Audio payload exceeds maximum allowed size.")
    try:
        decoded = base64.b64decode(raw, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 audio payload.") from exc
    if not decoded:
        raise ValueError("Audio recording is empty.")
    return raw


def handle_get_languages(
    service: BhashiniService,
    *,
    refresh: bool = False,
) -> tuple[dict[str, Any], int]:
    try:
        data = run_async(service.get_supported_languages(refresh=refresh))
        return data, 200
    except BhashiniError as exc:
        return {"error": str(exc), "configured": service.is_configured()}, exc.status_code

def handle_translate_text(
    payload: dict[str, Any],
    service: BhashiniService,
) -> tuple[dict[str, Any], int]:
    try:
        text = str(payload.get("text") or "").strip()
        if not text:
            raise ValueError("'text' is required.")
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError(f"'text' exceeds {MAX_TEXT_CHARS} characters.")
        source_lang = _clean_lang(payload.get("source_lang") or "hi", "source_lang")
        target_lang = _clean_lang(payload.get("target_lang") or "en", "target_lang")
        if source_lang == target_lang:
            raise ValueError("'source_lang' and 'target_lang' must be different.")

        res = run_async(service.translate_text(text, source_lang, target_lang))
        if source_lang == "hi" and target_lang == "en":
            integrity_ok, issues = validate_translation_integrity(text, res["translated_text"])
        else:
            integrity_ok, issues = True, []
        return {**res, "integrity_ok": integrity_ok, "issues": issues}, 200
    except ValueError as exc:
        return {"error": str(exc)}, 400
    except BhashiniError as exc:
        return {"error": str(exc)}, exc.status_code


def handle_asr(
    payload: dict[str, Any],
    service: BhashiniService,
) -> tuple[dict[str, Any], int]:
    try:
        audio_b64 = _clean_audio_base64(payload.get("audio_base64"))
        source_lang = _clean_lang(payload.get("source_lang") or "hi", "source_lang")
        audio_format = str(payload.get("audio_format") or "wav").strip().lower()
        if audio_format not in {"wav", "flac", "mp3", "ogg", "webm"}:
            raise ValueError("Unsupported 'audio_format'.")
        sampling_rate = int(payload.get("sampling_rate") or 16000)
        res = run_async(
            service.speech_to_text(
                audio_b64,
                source_lang=source_lang,
                audio_format=audio_format,
                sampling_rate=sampling_rate,
            )
        )
        return res, 200
    except ValueError as exc:
        return {"error": str(exc)}, 400
    except BhashiniError as exc:
        return {"error": str(exc)}, exc.status_code


def handle_tts(
    payload: dict[str, Any],
    service: BhashiniService,
) -> tuple[dict[str, Any], int]:
    try:
        text = str(payload.get("text") or "").strip()
        if not text:
            raise ValueError("'text' is required.")
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError(f"'text' exceeds {MAX_TEXT_CHARS} characters.")
        language = _clean_lang(payload.get("language") or "hi", "language")
        gender = str(payload.get("gender") or "female").strip().lower()
        if gender not in {"female", "male"}:
            raise ValueError("'gender' must be 'female' or 'male'.")
        sampling_rate = int(payload.get("sampling_rate") or 16000)
        res = run_async(
            service.text_to_speech(
                text,
                language=language,
                gender=gender,
                sampling_rate=sampling_rate,
            )
        )
        return res, 200
    except ValueError as exc:
        return {"error": str(exc)}, 400
    except BhashiniError as exc:
        return {"error": str(exc)}, exc.status_code


def handle_speech_translate(
    payload: dict[str, Any],
    service: BhashiniService,
) -> tuple[dict[str, Any], int]:
    try:
        audio_b64 = _clean_audio_base64(payload.get("audio_base64"))
        source_lang = _clean_lang(payload.get("source_lang") or "hi", "source_lang")
        target_lang = _clean_lang(payload.get("target_lang") or "en", "target_lang")
        if source_lang == target_lang:
            raise ValueError("'source_lang' and 'target_lang' must be different.")
        include_tts = bool(payload.get("include_tts", False))
        gender = str(payload.get("gender") or "female").strip().lower()
        if gender not in {"female", "male"}:
            raise ValueError("'gender' must be 'female' or 'male'.")
        audio_format = str(payload.get("audio_format") or "wav").strip().lower()
        if audio_format not in {"wav", "flac", "mp3", "ogg", "webm"}:
            raise ValueError("Unsupported 'audio_format'.")
        sampling_rate = int(payload.get("sampling_rate") or 16000)

        res = run_async(
            service.speech_translate(
                audio_b64,
                source_lang=source_lang,
                target_lang=target_lang,
                include_tts=include_tts,
                gender=gender,
                audio_format=audio_format,
                sampling_rate=sampling_rate,
            )
        )
        return res, 200
    except ValueError as exc:
        return {"error": str(exc)}, 400
    except BhashiniError as exc:
        return {"error": str(exc)}, exc.status_code
