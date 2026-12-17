"""Modular LLM provider integrations for MedVerify AI (OpenAI GPT and Google Gemini)."""

from .base import (
    DEFAULT_SYSTEM_PROMPT,
    LLMBillingQuotaError,
    LLMConfigurationError,
    LLMError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    load_backend_env,
)
from .gemini_provider import GeminiProvider
from .nvidia_provider import NvidiaProvider
from .openai_provider import OpenAIProvider
from .provider_manager import ProviderManager

load_backend_env()

__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "GeminiProvider",
    "LLMBillingQuotaError",
    "LLMConfigurationError",
    "LLMError",
    "LLMProviderError",
    "LLMRateLimitError",
    "LLMTimeoutError",
    "NvidiaProvider",
    "OpenAIProvider",
    "ProviderManager",
    "load_backend_env",
]
