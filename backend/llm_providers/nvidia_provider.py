"""NVIDIA API Catalog provider (build.nvidia.com): many open LLMs behind one OpenAI-compatible API."""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Any

import requests

from pathlib import Path

from .base import DEFAULT_SYSTEM_PROMPT, LLMConfigurationError, env_float
from .openai_provider import OpenAIProvider

_BACKEND_ENV = Path(__file__).resolve().parents[1] / ".env"
DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NVIDIA_MODEL = "meta/llama-3.3-70b-instruct"

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


class _RateLimiter:
    """Space out calls so a free key (40 requests/minute) is never exceeded."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self, min_interval: float) -> None:
        with self._lock:
            delay = self._last + min_interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._last = time.monotonic()


_limiter = _RateLimiter()


class NvidiaProvider(OpenAIProvider):
    """Generate answers with any chat model from the NVIDIA API Catalog."""

    name = "nvidia"
    label = "NVIDIA"

    def __init__(self, api_key: str | None = None, default_model: str | None = None, **kwargs: Any) -> None:
        super().__init__(
            api_key=api_key,
            default_model=default_model or os.getenv("NVIDIA_MODEL", "").strip() or DEFAULT_NVIDIA_MODEL,
            base_url=kwargs.pop("base_url", None) or os.getenv("NVIDIA_BASE_URL", "").strip() or DEFAULT_NVIDIA_BASE_URL,
            **kwargs,
        )
        # Large open models can take longer than the 30 s default to answer.
        if "timeout" not in kwargs:
            self.timeout = max(self.timeout, env_float("NVIDIA_TIMEOUT_SECONDS", 90.0))

    @property
    def api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key.strip()
        key = os.getenv("NVIDIA_API_KEY", "").strip()
        if not key:
            # Pick up a key pasted into backend/.env while the server is running (no restart needed).
            # Read the file directly: load_dotenv(override=False) would keep the empty value that was
            # loaded at startup from the blank "NVIDIA_API_KEY=" line.
            try:
                from dotenv import dotenv_values

                key = str(dotenv_values(_BACKEND_ENV).get("NVIDIA_API_KEY") or "").strip()
            except ImportError:
                key = ""
            if key:
                os.environ["NVIDIA_API_KEY"] = key
        return key

    def generate(
        self,
        question: str,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise LLMConfigurationError("NVIDIA_API_KEY is not configured in backend/.env.")
        # 60 s / 40 requests = 1.5 s; a little extra margin by default.
        _limiter.wait(env_float("NVIDIA_MIN_INTERVAL_SECONDS", 1.6))
        result = super().generate(
            question=question, model=model, temperature=temperature,
            max_tokens=max_tokens, system_prompt=system_prompt,
        )
        # Reasoning models (e.g. DeepSeek-R1) put their chain of thought in <think> tags; keep only the answer.
        result["answer"] = _THINK_RE.sub("", result["answer"]).strip() or result["answer"]
        result["provider"] = self.name
        return result

    def list_models(self) -> list[str]:
        """Model IDs this key can call (NVIDIA's OpenAI-compatible /models endpoint)."""
        if not self.api_key:
            raise LLMConfigurationError("NVIDIA_API_KEY is not configured in backend/.env.")
        _limiter.wait(env_float("NVIDIA_MIN_INTERVAL_SECONDS", 1.6))
        resp = requests.get(
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=30,
        )
        resp.raise_for_status()
        return sorted(m["id"] for m in resp.json().get("data", []) if m.get("id"))
