"""OpenAI GPT provider service."""

from __future__ import annotations

import os
import time
from typing import Any

from .base import (
    DEFAULT_SYSTEM_PROMPT,
    LLMConfigurationError,
    LLMProviderError,
    env_float,
    env_int,
    post_json_with_retries,
)

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


class OpenAIProvider:
    """Generate medical answers via the OpenAI Chat Completions API."""

    name = "openai"
    label = "OpenAI"  # used in error messages; subclasses (e.g. NVIDIA) override it

    def __init__(
        self,
        api_key: str | None = None,
        default_model: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self._explicit_api_key = api_key
        self.default_model = default_model or os.getenv("OPENAI_MODEL", "").strip() or DEFAULT_OPENAI_MODEL
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "").strip() or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        self.timeout = timeout if timeout is not None else env_float("LLM_TIMEOUT_SECONDS", 30.0)
        self.max_retries = max_retries if max_retries is not None else env_int("LLM_MAX_RETRIES", 2)

    @property
    def api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key.strip()
        return os.getenv("OPENAI_API_KEY", "").strip()

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def generate(
        self,
        question: str,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> dict[str, Any]:
        """Generate an answer for `question` using OpenAI GPT."""
        key = self.api_key
        if not key:
            raise LLMConfigurationError("OPENAI_API_KEY is not configured in the backend environment.")

        selected_model = (model or "").strip() or self.default_model
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": selected_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        t0 = time.perf_counter()
        data = post_json_with_retries(
            url=url,
            headers=headers,
            payload=payload,
            provider_label=self.label,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise LLMProviderError(f"{self.label} returned no completion choices.")
        message = choices[0].get("message") or {}
        answer = str(message.get("content") or "").strip()
        if not answer:
            raise LLMProviderError(f"{self.label} returned an empty answer.")

        usage_raw = data.get("usage") if isinstance(data.get("usage"), dict) else None
        token_usage = (
            {
                "prompt_tokens": usage_raw.get("prompt_tokens"),
                "completion_tokens": usage_raw.get("completion_tokens"),
                "total_tokens": usage_raw.get("total_tokens"),
            }
            if usage_raw
            else None
        )

        return {
            "provider": self.name,
            "model": str(data.get("model") or selected_model),
            "response_time_ms": elapsed_ms,
            "token_usage": token_usage,
            "answer": answer,
        }
