"""Official India BHASHINI (ULCA + Dhruva) async service layer.

Implements the two-stage BHASHINI pipeline protocol:
1. Pipeline Config: POST https://meity-auth.ulcacontrib.org/ulca/apis/v0/model/getModelsPipeline
   Headers: `userID`, `ulcaApiKey`, `Content-Type: application/json`
2. Pipeline Compute: POST <callbackUrl> (default https://dhruva-api.bhashini.gov.in/services/inference/pipeline)
   Headers: `<inferenceApiKey.name>: <inferenceApiKey.value>`, `Content-Type: application/json`

Never fabricates translations, transcripts, or audio when credentials are missing or upstream fails.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

import httpx

DEFAULT_BHASHINI_PIPELINE_ID = "64392f96daac500b55c543cd"
DEFAULT_BHASHINI_CONFIG_URL = "https://meity-auth.ulcacontrib.org/ulca/apis/v0/model/getModelsPipeline"
DEFAULT_BHASHINI_INFERENCE_URL = "https://dhruva-api.bhashini.gov.in/services/inference/pipeline"

# Official ISO-639 / BHASHINI language codes requested for MedVerify-AI Translator
BHASHINI_LANGUAGE_CATALOG: tuple[dict[str, str], ...] = (
    {"code": "en", "name": "English", "native_name": "English"},
    {"code": "hi", "name": "Hindi", "native_name": "हिन्दी"},
    {"code": "mr", "name": "Marathi", "native_name": "मराठी"},
    {"code": "kn", "name": "Kannada", "native_name": "ಕನ್ನಡ"},
    {"code": "ta", "name": "Tamil", "native_name": "தமிழ்"},
    {"code": "te", "name": "Telugu", "native_name": "తెలుగు"},
    {"code": "ml", "name": "Malayalam", "native_name": "മലയാളം"},
    {"code": "bn", "name": "Bengali", "native_name": "বাংলা"},
    {"code": "gu", "name": "Gujarati", "native_name": "ગુજરાતી"},
    {"code": "pa", "name": "Punjabi", "native_name": "ਪੰਜਾਬੀ"},
    {"code": "or", "name": "Odia", "native_name": "ଓଡ଼ିଆ"},
    {"code": "as", "name": "Assamese", "native_name": "অসমীয়া"},
    {"code": "ur", "name": "Urdu", "native_name": "اردو"},
)
KNOWN_LANGUAGE_CODES: set[str] = {item["code"] for item in BHASHINI_LANGUAGE_CATALOG}


class BhashiniError(Exception):
    """Base error raised by the BHASHINI service layer."""

    status_code = 502

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code


class BhashiniConfigError(BhashiniError):
    status_code = 503


class BhashiniAuthError(BhashiniError):
    status_code = 401


class BhashiniRateLimitError(BhashiniError):
    status_code = 429


class BhashiniUnsupportedError(BhashiniError):
    status_code = 400


class BhashiniUpstreamError(BhashiniError):
    status_code = 502


def _env_str(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(1.0, float(raw))
    except ValueError:
        return default


class BhashiniService:
    """Async client for BHASHINI pipeline configuration, NMT, ASR, TTS, and speech translation."""

    def __init__(
        self,
        user_id: str | None = None,
        api_key: str | None = None,
        pipeline_id: str | None = None,
        config_url: str | None = None,
        inference_url: str | None = None,
        timeout: float | None = None,
        cache_ttl_seconds: float = 900.0,
    ) -> None:
        self._explicit_user_id = user_id
        self._explicit_api_key = api_key
        self.pipeline_id = pipeline_id or _env_str("BHASHINI_PIPELINE_ID", DEFAULT_BHASHINI_PIPELINE_ID)
        self.config_url = (config_url or _env_str("BHASHINI_PIPELINE_CONFIG_URL", DEFAULT_BHASHINI_CONFIG_URL)).rstrip("/")
        self.inference_url = (inference_url or _env_str("BHASHINI_INFERENCE_URL", DEFAULT_BHASHINI_INFERENCE_URL)).rstrip("/")
        self.timeout = timeout if timeout is not None else _env_float("BHASHINI_TIMEOUT_SECONDS", 25.0)
        self.cache_ttl_seconds = cache_ttl_seconds
        self._config_cache: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
        self._languages_cache: tuple[float, dict[str, Any]] | None = None

    @property
    def user_id(self) -> str:
        return self._explicit_user_id.strip() if self._explicit_user_id is not None else _env_str("BHASHINI_USER_ID")

    @property
    def api_key(self) -> str:
        return self._explicit_api_key.strip() if self._explicit_api_key is not None else _env_str("BHASHINI_API_KEY")

    def is_configured(self) -> bool:
        return bool(self.user_id and self.api_key)

    def _require_credentials(self) -> None:
        if not self.is_configured():
            raise BhashiniConfigError(
                "BHASHINI credentials are not configured. Set BHASHINI_USER_ID and BHASHINI_API_KEY in backend/.env."
            )

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "userID": self.user_id,
            "ulcaApiKey": self.api_key,
        }

    async def _post_json(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        stage: str,
    ) -> dict[str, Any]:
        try:
            resp = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise BhashiniUpstreamError(f"BHASHINI {stage} request timed out after {self.timeout}s.", status_code=504) from exc
        except httpx.RequestError as exc:
            raise BhashiniUpstreamError(f"BHASHINI {stage} network error: {exc.__class__.__name__}") from exc

        if resp.status_code in (401, 403):
            raise BhashiniAuthError(
                f"BHASHINI {stage} authentication failed (HTTP {resp.status_code}). Check BHASHINI_USER_ID and BHASHINI_API_KEY."
            )
        if resp.status_code == 429:
            raise BhashiniRateLimitError(f"BHASHINI {stage} rate limit exceeded (HTTP 429). Please retry shortly.")
        if resp.status_code >= 500:
            raise BhashiniUpstreamError(f"BHASHINI {stage} server error (HTTP {resp.status_code}).", status_code=502)
        if resp.status_code >= 400:
            detail = self._safe_error_detail(resp)
            if resp.status_code in (400, 404, 422):
                raise BhashiniUnsupportedError(f"BHASHINI {stage} rejected request (HTTP {resp.status_code}): {detail}")
            raise BhashiniUpstreamError(f"BHASHINI {stage} failed (HTTP {resp.status_code}): {detail}")

        try:
            data = resp.json()
        except ValueError as exc:
            raise BhashiniUpstreamError(f"BHASHINI {stage} returned invalid JSON.") from exc
        if not isinstance(data, dict):
            raise BhashiniUpstreamError(f"BHASHINI {stage} returned unexpected response shape.")
        return data

    @staticmethod
    def _safe_error_detail(resp: httpx.Response) -> str:
        try:
            body = resp.json()
            if isinstance(body, dict):
                for key in ("message", "detail", "error", "status"):
                    val = body.get(key)
                    if isinstance(val, dict) and val.get("message"):
                        return str(val["message"])[:220]
                    if val:
                        return str(val)[:220]
        except ValueError:
            pass
        return (resp.text or "unknown error").strip()[:220]

    async def get_pipeline_config(
        self,
        pipeline_tasks: list[dict[str, Any]],
        *,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Call BHASHINI `getModelsPipeline` to fetch `serviceId`s, `callbackUrl`, and `inferenceApiKey`."""
        self._require_credentials()
        cache_key = (
            self.pipeline_id,
            tuple(
                (
                    t.get("taskType"),
                    (t.get("config") or {}).get("language", {}).get("sourceLanguage"),
                    (t.get("config") or {}).get("language", {}).get("targetLanguage"),
                )
                for t in pipeline_tasks
            ),
        )
        now = time.monotonic()
        if use_cache and cache_key in self._config_cache:
            expires_at, cached = self._config_cache[cache_key]
            if now < expires_at:
                return cached

        payload = {
            "pipelineTasks": pipeline_tasks,
            "pipelineRequestConfig": {"pipelineId": self.pipeline_id},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            data = await self._post_json(client, self.config_url, self._auth_headers(), payload, "pipeline config")

        if not data.get("pipelineResponseConfig"):
            raise BhashiniUnsupportedError(
                "Requested BHASHINI task or language combination is not supported by this pipeline."
            )

        self._config_cache[cache_key] = (now + self.cache_ttl_seconds, data)
        return data

    def _extract_service_map(
        self,
        config_data: dict[str, Any],
        requested_tasks: list[dict[str, Any]],
    ) -> tuple[str, dict[str, str], list[dict[str, Any]]]:
        endpoint_info = config_data.get("pipelineInferenceAPIEndPoint") or {}
        callback_url = str(endpoint_info.get("callbackUrl") or self.inference_url).strip()
        key_obj = endpoint_info.get("inferenceApiKey") or {}
        key_name = str(key_obj.get("name") or "Authorization").strip()
        key_value = str(key_obj.get("value") or _env_str("BHASHINI_INFERENCE_API_KEY")).strip()
        if not key_value:
            raise BhashiniAuthError("BHASHINI pipeline config did not return an inferenceApiKey.")

        compute_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            key_name: key_value,
        }

        service_ids: dict[str, str] = {}
        for task_cfg in config_data.get("pipelineResponseConfig") or []:
            t_type = str(task_cfg.get("taskType") or "").strip()
            configs = task_cfg.get("config") or []
            if t_type and configs and isinstance(configs[0], dict):
                sid = str(configs[0].get("serviceId") or "").strip()
                if sid:
                    service_ids[t_type] = sid

        enriched_tasks: list[dict[str, Any]] = []
        for req in requested_tasks:
            t_type = str(req.get("taskType") or "")
            sid = service_ids.get(t_type)
            if not sid:
                raise BhashiniUnsupportedError(
                    f"BHASHINI pipeline returned no serviceId for '{t_type}' with the requested language(s)."
                )
            cfg = dict(req.get("config") or {})
            cfg["serviceId"] = sid
            enriched_tasks.append({"taskType": t_type, "config": cfg})

        return callback_url, compute_headers, enriched_tasks

    async def get_supported_languages(self, refresh: bool = False) -> dict[str, Any]:
        """Discover verified supported languages & pairs from BHASHINI when configured."""
        if not self.is_configured():
            return {
                "configured": False,
                "verified_via_api": False,
                "pipeline_id": self.pipeline_id,
                "languages": list(BHASHINI_LANGUAGE_CATALOG),
                "translation_pairs": [],
                "asr_languages": [],
                "tts_languages": [],
                "status_message": "BHASHINI_USER_ID and BHASHINI_API_KEY are not configured in backend/.env.",
            }

        now = time.monotonic()
        if not refresh and self._languages_cache and now < self._languages_cache[0]:
            return self._languages_cache[1]

        # Query BHASHINI pipeline discovery with a broad multi-task config probe
        payload = {
            "pipelineTasks": [
                {"taskType": "translation"},
                {"taskType": "asr"},
                {"taskType": "tts"},
            ],
            "pipelineRequestConfig": {"pipelineId": self.pipeline_id},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            data = await self._post_json(client, self.config_url, self._auth_headers(), payload, "language discovery")

        translation_pairs: list[dict[str, str]] = []
        asr_langs: set[str] = set()
        tts_langs: set[str] = set()
        discovered_codes: set[str] = set()

        for block in data.get("languages") or []:
            src = str(block.get("sourceLanguage") or "").strip()
            if src:
                discovered_codes.add(src)
            for tgt in block.get("targetLanguageList") or []:
                tgt_s = str(tgt).strip()
                if src and tgt_s:
                    discovered_codes.add(tgt_s)
                    translation_pairs.append({"source": src, "target": tgt_s})

        for task_cfg in data.get("pipelineResponseConfig") or []:
            t_type = str(task_cfg.get("taskType") or "").strip()
            for item in task_cfg.get("config") or []:
                lang = item.get("language") or {}
                src = str(lang.get("sourceLanguage") or "").strip()
                tgt = str(lang.get("targetLanguage") or "").strip()
                if t_type == "translation" and src and tgt:
                    discovered_codes.update((src, tgt))
                    pair = {"source": src, "target": tgt}
                    if pair not in translation_pairs:
                        translation_pairs.append(pair)
                elif t_type == "asr" and src:
                    discovered_codes.add(src)
                    asr_langs.add(src)
                elif t_type == "tts" and src:
                    discovered_codes.add(src)
                    tts_langs.add(src)

        by_code = {item["code"]: dict(item) for item in BHASHINI_LANGUAGE_CATALOG}
        languages = []
        for code in sorted(discovered_codes, key=lambda c: (c not in by_code, c)):
            entry = by_code.get(code, {"code": code, "name": code.upper(), "native_name": code.upper()})
            entry["asr_supported"] = code in asr_langs
            entry["tts_supported"] = code in tts_langs
            languages.append(entry)

        result = {
            "configured": True,
            "verified_via_api": True,
            "pipeline_id": self.pipeline_id,
            "languages": languages or list(BHASHINI_LANGUAGE_CATALOG),
            "translation_pairs": translation_pairs,
            "asr_languages": sorted(asr_langs),
            "tts_languages": sorted(tts_langs),
            "status_message": "Connected to BHASHINI pipeline.",
        }
        self._languages_cache = (now + self.cache_ttl_seconds, result)
        return result

    async def translate_text(self, text: str, source_lang: str, target_lang: str) -> dict[str, Any]:
        """Translate text via BHASHINI NMT pipeline."""
        req_tasks = [
            {
                "taskType": "translation",
                "config": {"language": {"sourceLanguage": source_lang, "targetLanguage": target_lang}},
            }
        ]
        cfg = await self.get_pipeline_config(req_tasks)
        callback_url, headers, compute_tasks = self._extract_service_map(cfg, req_tasks)
        compute_payload = {
            "pipelineTasks": compute_tasks,
            "inputData": {"input": [{"source": text}]},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp_data = await self._post_json(client, callback_url, headers, compute_payload, "translation inference")

        translated = self._extract_text_output(resp_data, "translation", field="target")
        return {
            "provider": "bhashini",
            "source_language": source_lang,
            "target_language": target_lang,
            "original_text": text,
            "translated_text": translated,
            "service_id": compute_tasks[0]["config"]["serviceId"],
        }

    async def speech_to_text(
        self,
        audio_base64: str,
        source_lang: str,
        audio_format: str = "wav",
        sampling_rate: int = 16000,
    ) -> dict[str, Any]:
        """Recognize speech via BHASHINI ASR pipeline."""
        req_tasks = [
            {
                "taskType": "asr",
                "config": {
                    "language": {"sourceLanguage": source_lang},
                    "audioFormat": audio_format,
                    "samplingRate": sampling_rate,
                },
            }
        ]
        cfg = await self.get_pipeline_config(req_tasks)
        callback_url, headers, compute_tasks = self._extract_service_map(cfg, req_tasks)
        compute_payload = {
            "pipelineTasks": compute_tasks,
            "inputData": {"audio": [{"audioContent": audio_base64}]},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp_data = await self._post_json(client, callback_url, headers, compute_payload, "ASR inference")

        transcript = self._extract_text_output(resp_data, "asr", field="source")
        return {
            "provider": "bhashini",
            "source_language": source_lang,
            "transcript": transcript,
            "service_id": compute_tasks[0]["config"]["serviceId"],
        }

    async def text_to_speech(
        self,
        text: str,
        language: str,
        gender: str = "female",
        sampling_rate: int = 16000,
    ) -> dict[str, Any]:
        """Synthesize speech audio via BHASHINI TTS pipeline."""
        req_tasks = [
            {
                "taskType": "tts",
                "config": {
                    "language": {"sourceLanguage": language},
                    "gender": gender,
                    "samplingRate": sampling_rate,
                },
            }
        ]
        cfg = await self.get_pipeline_config(req_tasks)
        callback_url, headers, compute_tasks = self._extract_service_map(cfg, req_tasks)
        compute_payload = {
            "pipelineTasks": compute_tasks,
            "inputData": {"input": [{"source": text}]},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp_data = await self._post_json(client, callback_url, headers, compute_payload, "TTS inference")

        audio_b64 = self._extract_audio_output(resp_data)
        return {
            "provider": "bhashini",
            "language": language,
            "gender": gender,
            "audio_base64": audio_b64,
            "audio_format": "wav",
            "sampling_rate": sampling_rate,
            "service_id": compute_tasks[0]["config"]["serviceId"],
        }

    async def speech_translate(
        self,
        audio_base64: str,
        source_lang: str,
        target_lang: str,
        *,
        include_tts: bool = False,
        gender: str = "female",
        audio_format: str = "wav",
        sampling_rate: int = 16000,
    ) -> dict[str, Any]:
        """Run BHASHINI ASR + Translation (+ optional TTS) pipeline."""
        req_tasks: list[dict[str, Any]] = [
            {
                "taskType": "asr",
                "config": {
                    "language": {"sourceLanguage": source_lang},
                    "audioFormat": audio_format,
                    "samplingRate": sampling_rate,
                },
            },
            {
                "taskType": "translation",
                "config": {"language": {"sourceLanguage": source_lang, "targetLanguage": target_lang}},
            },
        ]
        if include_tts:
            req_tasks.append(
                {
                    "taskType": "tts",
                    "config": {
                        "language": {"sourceLanguage": target_lang},
                        "gender": gender,
                        "samplingRate": sampling_rate,
                    },
                }
            )

        cfg = await self.get_pipeline_config(req_tasks)
        callback_url, headers, compute_tasks = self._extract_service_map(cfg, req_tasks)
        compute_payload = {
            "pipelineTasks": compute_tasks,
            "inputData": {"audio": [{"audioContent": audio_base64}]},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp_data = await self._post_json(client, callback_url, headers, compute_payload, "speech translation")

        transcript = self._extract_text_output(resp_data, "asr", field="source")
        translated = self._extract_text_output(resp_data, "translation", field="target")
        out: dict[str, Any] = {
            "provider": "bhashini",
            "source_language": source_lang,
            "target_language": target_lang,
            "transcript": transcript,
            "translated_text": translated,
            "service_ids": {t["taskType"]: t["config"]["serviceId"] for t in compute_tasks},
        }
        if include_tts:
            out["audio_base64"] = self._extract_audio_output(resp_data)
            out["audio_format"] = "wav"
        return out

    @staticmethod
    def _extract_text_output(resp_data: dict[str, Any], task_type: str, field: str) -> str:
        for item in resp_data.get("pipelineResponse") or []:
            if item.get("taskType") == task_type:
                outputs = item.get("output") or []
                if outputs and isinstance(outputs[0], dict):
                    val = str(outputs[0].get(field) or "").strip()
                    if val:
                        return val
        raise BhashiniUpstreamError(f"BHASHINI returned no '{field}' output for '{task_type}'.")

    @staticmethod
    def _extract_audio_output(resp_data: dict[str, Any]) -> str:
        for item in resp_data.get("pipelineResponse") or []:
            if item.get("taskType") == "tts":
                audios = item.get("audio") or []
                if audios and isinstance(audios[0], dict):
                    val = str(audios[0].get("audioContent") or "").strip()
                    if val:
                        return val
        raise BhashiniUpstreamError("BHASHINI TTS returned no audioContent.")


def run_async(coro: Any) -> Any:
    """Execute an async BHASHINI service coroutine cleanly from synchronous Flask routes."""
    return asyncio.run(coro)
