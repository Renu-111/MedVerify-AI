"""Provider registry and unified dispatch for MedVerify AI LLM providers."""

from __future__ import annotations

from typing import Any

from .base import load_backend_env
from .gemini_provider import GeminiProvider
from .nvidia_provider import NvidiaProvider
from .openai_provider import OpenAIProvider


class ProviderManager:
    """Manage and invoke configured LLM providers (`openai`, `gemini`)."""

    def __init__(
        self,
        openai_provider: OpenAIProvider | None = None,
        gemini_provider: GeminiProvider | None = None,
    ) -> None:
        load_backend_env()
        self._providers: dict[str, Any] = {
            "openai": openai_provider or OpenAIProvider(),
            "gemini": gemini_provider or GeminiProvider(),
            "nvidia": NvidiaProvider(),
        }

    def list_providers(self) -> list[dict[str, Any]]:
        """Return safe metadata for all registered providers (never exposing API keys)."""
        return [
            {
                "provider": name,
                "default_model": prov.default_model,
                "configured": prov.is_configured(),
            }
            for name, prov in self._providers.items()
        ]

    def get_provider(self, provider_name: str):
        key = (provider_name or "").strip().lower()
        if key not in self._providers:
            supported = ", ".join(sorted(self._providers))
            raise ValueError(f"Unsupported LLM provider '{provider_name}'. Supported providers: {supported}.")
        return self._providers[key]

    def generate(
        self,
        provider_name: str,
        question: str,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Generate an answer using the requested provider and record metadata."""
        clean_q = (question or "").strip()
        if not clean_q:
            raise ValueError("'question' is required.")
        provider = self.get_provider(provider_name)
        kwargs: dict[str, Any] = {
            "question": clean_q,
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if system_prompt is not None:
            kwargs["system_prompt"] = system_prompt
        return provider.generate(**kwargs)
