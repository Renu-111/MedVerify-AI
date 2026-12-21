"""Google Gemini provider service."""

from __future__ import annotations

import os
import time
from typing import Any

import requests

from .base import (
    DEFAULT_SYSTEM_PROMPT,
    LLMConfigurationError,
    LLMError,
    LLMProviderError,
    env_float,
    env_int,
    post_json_with_retries,
)

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"


class GeminiProvider:
    """Generate medical answers via the Google Gemini Generative Language API."""

    name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        default_model: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self._explicit_api_key = api_key
        self.default_model = default_model or os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
        self.base_url = (base_url or os.getenv("GEMINI_BASE_URL", "").strip() or DEFAULT_GEMINI_BASE_URL).rstrip("/")
        self.timeout = timeout if timeout is not None else env_float("LLM_TIMEOUT_SECONDS", 30.0)
        self.max_retries = max_retries if max_retries is not None else env_int("LLM_MAX_RETRIES", 2)

    @property
    def api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key.strip()
        return os.getenv("GEMINI_API_KEY", "").strip()

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def check_key(self) -> str | None:
        """Return a readable problem with the API key, or None if Google accepts it (uses no quota)."""
        if not self.api_key:
            return "GEMINI_API_KEY is not set in backend/.env."
        try:
            resp = requests.get(
                f"{self.base_url}/models", params={"pageSize": 1}, headers={"x-goog-api-key": self.api_key}, timeout=15
            )
        except requests.RequestException:
            return "Could not reach Google to check the Gemini API key. Check your internet connection."
        if resp.status_code in (400, 401, 403):
            return "The GEMINI_API_KEY in backend/.env is not valid."
        return None

    def generate(
        self,
        question: str,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> dict[str, Any]:
        """Generate an answer for `question` using Google Gemini."""
        key = self.api_key
        if not key:
            raise LLMConfigurationError("GEMINI_API_KEY is not configured in the backend environment.")

        selected_model = (model or "").strip() or self.default_model
        url = f"{self.base_url}/models/{selected_model}:generateContent"
        headers = {
            "x-goog-api-key": key,
            "Content-Type": "application/json",
        }
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": question}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        # Newer Gemini models "think" before answering, and thinking tokens count against
        # maxOutputTokens, which truncated answers mid-sentence. Default budget 0 = no thinking.
        # Set GEMINI_THINKING_BUDGET to a number to allow some, or to "off" to omit the setting.
        thinking_budget = os.getenv("GEMINI_THINKING_BUDGET", "0").strip().lower()
        if thinking_budget not in {"", "off", "none"}:
            payload["generationConfig"]["thinkingConfig"] = {"thinkingBudget": int(thinking_budget)}

        t0 = time.perf_counter()
        try:
            data = post_json_with_retries(
                url=url,
                headers=headers,
                payload=payload,
                provider_label="Gemini",
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
        except LLMError as exc:
            # Some models (e.g. flash-lite) reject thinkingConfig with HTTP 400: retry once without it.
            if exc.http_status != 400 or "thinkingConfig" not in payload["generationConfig"]:
                raise
            del payload["generationConfig"]["thinkingConfig"]
            data = post_json_with_retries(
                url=url,
                headers=headers,
                payload=payload,
                provider_label="Gemini",
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        candidates = data.get("candidates") or []
        if not candidates or not isinstance(candidates[0], dict):
            raise LLMProviderError("Gemini returned no candidate responses.")
        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []
        text_chunks = [str(part.get("text") or "") for part in parts if isinstance(part, dict)]
        answer = "".join(text_chunks).strip()
        if not answer:
            raise LLMProviderError("Gemini returned an empty answer.")

        usage_raw = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else None
        token_usage = (
            {
                "prompt_tokens": usage_raw.get("promptTokenCount"),
                "completion_tokens": usage_raw.get("candidatesTokenCount"),
                "total_tokens": usage_raw.get("totalTokenCount"),
            }
            if usage_raw
            else None
        )

        return {
            "provider": self.name,
            "model": str(data.get("modelVersion") or selected_model),
            "response_time_ms": elapsed_ms,
            "token_usage": token_usage,
            "answer": answer,
        }
