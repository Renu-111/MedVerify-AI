"""Offline multilingual language detection, NLLB-200 translation, and Whisper ASR.

Designed for CPU-only, 8 GB RAM environments:
- Single bidirectional translation model: `facebook/nllb-200-distilled-600M` (MIT)
  with dynamic INT8 quantization on CPU (~900 MB RAM, no external toolkits).
- Speech recognition: `openai/whisper-base` (MIT) decoding 16 kHz WAV directly
  via stdlib `wave` + `numpy` (no `ffmpeg` binary required).
- Language detection: deterministic Unicode script + lexical disambiguation (<1 ms).
"""

from __future__ import annotations

import base64
import io
import os
import re
import unicodedata
import wave
from typing import Any

import numpy as np

DEFAULT_NLLB_MODEL = "facebook/nllb-200-distilled-600M"
DEFAULT_WHISPER_MODEL = "openai/whisper-base"

SUPPORTED_LANGUAGES: tuple[dict[str, str], ...] = (
    {"code": "en", "name": "English", "native_name": "English", "nllb": "eng_Latn", "bcp47": "en-IN"},
    {"code": "hi", "name": "Hindi", "native_name": "हिन्दी", "nllb": "hin_Deva", "bcp47": "hi-IN"},
    {"code": "mr", "name": "Marathi", "native_name": "मराठी", "nllb": "mar_Deva", "bcp47": "mr-IN"},
    {"code": "kn", "name": "Kannada", "native_name": "ಕನ್ನಡ", "nllb": "kan_Knda", "bcp47": "kn-IN"},
    {"code": "ta", "name": "Tamil", "native_name": "தமிழ்", "nllb": "tam_Taml", "bcp47": "ta-IN"},
    {"code": "te", "name": "Telugu", "native_name": "తెలుగు", "nllb": "tel_Telu", "bcp47": "te-IN"},
    {"code": "ml", "name": "Malayalam", "native_name": "മലയാളം", "nllb": "mal_Mlym", "bcp47": "ml-IN"},
    {"code": "bn", "name": "Bengali", "native_name": "বাংলা", "nllb": "ben_Beng", "bcp47": "bn-IN"},
    {"code": "gu", "name": "Gujarati", "native_name": "ગુજરાતી", "nllb": "guj_Gujr", "bcp47": "gu-IN"},
    {"code": "pa", "name": "Punjabi", "native_name": "ਪੰਜਾਬੀ", "nllb": "pan_Guru", "bcp47": "pa-IN"},
    {"code": "or", "name": "Odia", "native_name": "ଓଡ଼ିଆ", "nllb": "ory_Orya", "bcp47": "or-IN"},
    {"code": "as", "name": "Assamese", "native_name": "অসমীয়া", "nllb": "asm_Beng", "bcp47": "as-IN"},
    {"code": "ur", "name": "Urdu", "native_name": "اردو", "nllb": "urd_Arab", "bcp47": "ur-IN"},
)
LANG_BY_CODE: dict[str, dict[str, str]] = {item["code"]: item for item in SUPPORTED_LANGUAGES}

_SCRIPT_RANGES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("kn", re.compile(r"[\u0C80-\u0CFF]")),
    ("ta", re.compile(r"[\u0B80-\u0BFF]")),
    ("te", re.compile(r"[\u0C00-\u0C7F]")),
    ("ml", re.compile(r"[\u0D00-\u0D7F]")),
    ("gu", re.compile(r"[\u0A80-\u0AFF]")),
    ("pa", re.compile(r"[\u0A00-\u0A7F]")),
    ("or", re.compile(r"[\u0B00-\u0B7F]")),
    ("ur", re.compile(r"[\u0600-\u06FF]")),
    ("bn_as", re.compile(r"[\u0980-\u09FF]")),
    ("hi_mr", re.compile(r"[\u0900-\u097F]")),
)

_MARATHI_MARKERS = ("आहे", "आहेत", "नाही", "तुम्ही", "माझ्या", "मध्ये", "करणे", "असते", "होते", "औषध", "उपचारात", "हे", "किंवा")
_HINDI_MARKERS = ("है", "हैं", "नहीं", "में", "के", "लिए", "होता", "होती", "दवा", "इलाज", "और", "यह", "क्या")
_ASSAMESE_CHARS = re.compile(r"[ৰৱ]")
_ASSAMESE_MARKERS = ("নহয়", "কৰিব", "পৰা", "আৰু", "হৈছে", "দৰব")
_BENGALI_MARKERS = ("এবং", "করে", "থেকে", "জন্য", "ওষুধ", "চিকিৎসা", "হয়")

# Languages written in the same script: a user's choice may pick between these, but never override the script.
_SCRIPT_GROUPS = ({"hi", "mr"}, {"bn", "as"})
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[।॥.!?؟۔])\s+|\n+")

_NLLB_CACHE: dict[str, tuple[Any, Any]] = {}
_WHISPER_CACHE: dict[str, tuple[Any, Any]] = {}


class OfflineTranslationError(Exception):
    """Raised when offline translation or language detection fails."""


class OfflineASRError(Exception):
    """Raised when offline speech recognition fails."""


def detect_language(text: str, hint: str | None = None) -> dict[str, str]:
    """Detect the primary language from Unicode script and disambiguate Devanagari/Bengali-Assamese."""
    hint_code = (hint or "").strip().lower()
    code = _detect_code(text)
    if hint_code in LANG_BY_CODE:
        same_script = any({hint_code, code} <= group for group in _SCRIPT_GROUPS)
        if code == "en" or same_script:
            code = hint_code
    return dict(LANG_BY_CODE[code])


def _detect_code(text: str) -> str:
    norm = unicodedata.normalize("NFC", text or "").strip()
    if not norm:
        return "en"

    counts: dict[str, int] = {}
    for key, pat in _SCRIPT_RANGES:
        hits = len(pat.findall(norm))
        if hits:
            counts[key] = hits

    if not counts:
        return "en"

    top_script = max(counts, key=counts.get)
    # Mostly-English text that merely quotes a native word, e.g. "Metformin (मेटफॉर्मिन) is ...", is English.
    latin = len(re.findall(r"[A-Za-z]", norm))
    if latin > 2 * counts[top_script]:
        words = set(re.findall(r"[\u0900-\u09FF]+", norm))
        if not words & {*_HINDI_MARKERS, *_MARATHI_MARKERS, *_BENGALI_MARKERS, *_ASSAMESE_MARKERS}:
            return "en"
    if top_script == "hi_mr":
        if "ळ" in norm or "ऱ" in norm:
            return "mr"
        tokens = set(re.findall(r"[\u0900-\u097F]+", norm))
        mr_score = sum(1 for w in _MARATHI_MARKERS if w in tokens)
        hi_score = sum(1 for w in _HINDI_MARKERS if w in tokens)
        code = "mr" if mr_score > hi_score else "hi"
        return code

    if top_script == "bn_as":
        if _ASSAMESE_CHARS.search(norm):
            return "as"
        tokens = set(re.findall(r"[\u0980-\u09FF]+", norm))
        as_score = sum(1 for w in _ASSAMESE_MARKERS if w in tokens)
        bn_score = sum(1 for w in _BENGALI_MARKERS if w in tokens)
        code = "as" if as_score > bn_score else "bn"
        return code

    return top_script


def _load_nllb(model_name: str | None = None) -> tuple[Any, Any]:
    resolved = (model_name or os.getenv("OFFLINE_NLLB_MODEL", "")).strip() or DEFAULT_NLLB_MODEL
    if resolved in _NLLB_CACHE:
        return _NLLB_CACHE[resolved]
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise OfflineTranslationError(f"transformers/torch required for offline translation: {exc}") from exc

    try:
        # Never download (~2.5 GB) inside a web request; scripts/download_offline_models.py does that once.
        tok = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
        mod = AutoModelForSeq2SeqLM.from_pretrained(resolved, local_files_only=True)
        mod = torch.ao.quantization.quantize_dynamic(mod, {torch.nn.Linear}, dtype=torch.qint8)
        mod.eval()
    except Exception as exc:
        if not _weights_cached(resolved):
            raise OfflineTranslationError(f"The offline translation model '{resolved}' is not downloaded yet.") from exc
        raise OfflineTranslationError(f"Failed to load offline translation model '{resolved}': {exc}") from exc

    _NLLB_CACHE[resolved] = (tok, mod)
    return tok, mod


def _weights_cached(model_name: str) -> bool:
    """True only when the model weights (not just the small config file) are available locally."""
    if os.path.isdir(model_name):
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    names = ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json", "pytorch_model.bin.index.json")
    return any(isinstance(try_to_load_from_cache(model_name, n), str) for n in names)


def is_nllb_cached(model_name: str | None = None) -> bool:
    resolved = (model_name or os.getenv("OFFLINE_NLLB_MODEL", "")).strip() or DEFAULT_NLLB_MODEL
    if resolved in _NLLB_CACHE:
        return True
    return _weights_cached(resolved)


def is_whisper_cached(model_name: str | None = None) -> bool:
    resolved = (model_name or os.getenv("OFFLINE_WHISPER_MODEL", "")).strip() or DEFAULT_WHISPER_MODEL
    if resolved in _WHISPER_CACHE:
        return True
    return _weights_cached(resolved)


class OfflineTranslator:
    """Offline bidirectional translator using quantized NLLB-200-distilled-600M."""

    def __init__(self, model_name: str | None = None, translate_fn: Any = None) -> None:
        self.model_name = model_name or os.getenv("OFFLINE_NLLB_MODEL", "").strip() or DEFAULT_NLLB_MODEL
        self.translate_fn = translate_fn
        self.last_backend: str = f"offline:{self.model_name}"

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        clean = unicodedata.normalize("NFC", text or "").strip()
        if not clean:
            return ""
        src = source_lang.strip().lower()
        tgt = target_lang.strip().lower()
        if src == tgt:
            return clean
        if src not in LANG_BY_CODE:
            raise OfflineTranslationError(f"Unsupported source language '{src}'.")
        if tgt not in LANG_BY_CODE:
            raise OfflineTranslationError(f"Unsupported target language '{tgt}'.")

        if self.translate_fn is not None:
            out = str(self.translate_fn(clean, src, tgt) or "").strip()
            if not out:
                raise OfflineTranslationError("Translation backend returned empty text.")
            self.last_backend = "custom"
            return out

        import torch

        try:
            tok, mod = _load_nllb(self.model_name)
        except OfflineTranslationError as nllb_exc:
            if src == "hi" and tgt == "en":
                from .hindi_pipeline import DEFAULT_LOCAL_HI_EN_MODEL, HindiTranslator, TranslationError

                hi_model = os.getenv("LOCAL_TRANSLATION_MODEL", "").strip() or DEFAULT_LOCAL_HI_EN_MODEL
                try:
                    if not _weights_cached(hi_model):
                        raise TranslationError(f"'{hi_model}' is not downloaded.")
                    hi_tr = HindiTranslator()
                    out = hi_tr._translate_local(clean, "hi", "en")
                    self.last_backend = hi_tr.last_backend or "offline:Helsinki-NLP/opus-mt-hi-en"
                    return out
                except TranslationError:
                    pass
            raise OfflineTranslationError(
                f"{nllb_exc} Run `python scripts/download_offline_models.py` once to cache {self.model_name} for offline multilingual translation."
            ) from nllb_exc
        src_nllb = LANG_BY_CODE[src]["nllb"]
        tgt_nllb = LANG_BY_CODE[tgt]["nllb"]

        # Split long multi-sentence text to stay well within NLLB's 512 token context on CPU
        parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(clean) if p.strip()]
        if not parts:
            parts = [clean]

        translated_parts: list[str] = []
        tok.src_lang = src_nllb
        tgt_id = tok.convert_tokens_to_ids(tgt_nllb)
        for part in parts:
            inputs = tok(part, return_tensors="pt", truncation=True, max_length=256)
            with torch.no_grad():
                out_ids = mod.generate(**inputs, forced_bos_token_id=tgt_id, max_new_tokens=192)
            decoded = str(tok.batch_decode(out_ids, skip_special_tokens=True)[0] or "").strip()
            if decoded:
                translated_parts.append(decoded)

        result = " ".join(translated_parts).strip()
        if not result:
            raise OfflineTranslationError("Offline translation model returned empty output.")
        self.last_backend = f"offline:{self.model_name}"
        return result


def _decode_wav_base64_16k(audio_base64: str) -> tuple[np.ndarray, int]:
    """Decode base64 PCM WAV bytes into float32 mono array without needing ffmpeg."""
    raw = (audio_base64 or "").strip()
    if "," in raw and raw.lower().startswith("data:"):
        raw = raw.split(",", 1)[1].strip()
    try:
        wav_bytes = base64.b64decode(raw, validate=True)
    except Exception as exc:
        raise OfflineASRError("Invalid base64 audio payload.") from exc

    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            frames = wf.readframes(n_frames)
    except Exception as exc:
        raise OfflineASRError(f"Audio must be PCM WAV format: {exc}") from exc

    if sampwidth != 2:
        raise OfflineASRError(f"Unsupported WAV sample width ({sampwidth * 8}-bit); expected 16-bit PCM WAV.")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)
    if framerate != 16000 and len(audio) > 0:
        x_old = np.linspace(0.0, 1.0, len(audio))
        new_len = max(1, int(round(len(audio) * (16000.0 / framerate))))
        x_new = np.linspace(0.0, 1.0, new_len)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
        framerate = 16000
    return audio, framerate


def _load_whisper(model_name: str | None = None) -> tuple[Any, Any]:
    resolved = (model_name or os.getenv("OFFLINE_WHISPER_MODEL", "")).strip() or DEFAULT_WHISPER_MODEL
    if resolved in _WHISPER_CACHE:
        return _WHISPER_CACHE[resolved]
    try:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    except ImportError as exc:
        raise OfflineASRError(f"transformers required for offline ASR: {exc}") from exc

    try:
        proc = AutoProcessor.from_pretrained(resolved, local_files_only=True)
        mod = AutoModelForSpeechSeq2Seq.from_pretrained(resolved, local_files_only=True)
        mod.eval()
    except Exception as exc:
        if not _weights_cached(resolved):
            raise OfflineASRError(
                f"The offline speech model '{resolved}' is not downloaded yet. "
                "Run `python scripts/download_offline_models.py` once, then try again."
            ) from exc
        raise OfflineASRError(f"Failed to load offline Whisper ASR model '{resolved}': {exc}") from exc

    _WHISPER_CACHE[resolved] = (proc, mod)
    return proc, mod


def _split_audio(audio: np.ndarray, sr: int, max_seconds: int = 30, search_seconds: int = 8) -> list[np.ndarray]:
    """Split long audio into windows of at most `max_seconds`, cutting at the quietest moment so no word is split."""
    window, search, frame = max_seconds * sr, search_seconds * sr, sr // 5
    chunks: list[np.ndarray] = []
    start = 0
    while len(audio) - start > window:
        lo = start + window - search
        tail = audio[lo : start + window]
        hop = frame // 4
        energy = [float(np.mean(tail[i : i + frame] ** 2)) for i in range(0, len(tail) - frame + 1, hop)]
        cut = lo + int(np.argmin(energy)) * hop + frame // 2
        chunks.append(audio[start:cut])
        start = cut
    chunks.append(audio[start:])
    return chunks


def transcribe_audio_offline(
    audio_base64: str,
    language: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Transcribe 16 kHz WAV audio locally using Whisper without ffmpeg or external APIs."""
    import torch

    audio, sr = _decode_wav_base64_16k(audio_base64)
    if len(audio) == 0:
        raise OfflineASRError("Recorded audio is empty.")

    hint = (language or "").strip().lower()
    if hint in {"", "auto"}:
        hint_lang = None
    elif hint in LANG_BY_CODE:
        hint_lang = hint
    else:
        raise OfflineASRError(f"Unsupported ASR language '{hint}'.")

    if hint_lang == "or":
        raise OfflineASRError("Voice input is not available for Odia (Whisper does not support it). Please type instead.")

    proc, mod = _load_whisper(model_name)
    gen_kwargs: dict[str, Any] = {"max_new_tokens": 224}
    if hint_lang:
        gen_kwargs["language"] = LANG_BY_CODE[hint_lang]["name"].lower()
        gen_kwargs["task"] = "transcribe"

    # Whisper only hears 30 s at a time, so longer recordings are transcribed window by window.
    pieces: list[str] = []
    try:
        for chunk in _split_audio(audio, sr):
            inputs = proc(chunk, sampling_rate=sr, return_tensors="pt")
            with torch.no_grad():
                pred_ids = mod.generate(inputs.input_features, **gen_kwargs)
            pieces.append(str(proc.batch_decode(pred_ids, skip_special_tokens=True)[0] or "").strip())
    except Exception as exc:
        raise OfflineASRError(f"Speech recognition failed: {exc}") from exc
    transcript = " ".join(p for p in pieces if p)
    if not transcript:
        raise OfflineASRError("No speech was recognized in the audio recording.")

    detected = detect_language(transcript, hint=hint_lang)
    return {
        "transcript": transcript,
        "detected_language": detected,
        "model": model_name or os.getenv("OFFLINE_WHISPER_MODEL", "").strip() or DEFAULT_WHISPER_MODEL,
    }
