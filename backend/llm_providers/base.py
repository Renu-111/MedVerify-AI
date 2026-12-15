"""Shared base classes, exceptions, and retryable HTTP client for LLM providers."""

from __future__ import annotations

import os
import random
import time
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import requests

_ENV_LOADED = False


def load_backend_env(force: bool = False) -> bool:
    """Load `backend/.env` (and root `.env`) reliably regardless of current working directory."""
    global _ENV_LOADED
    if _ENV_LOADED and not force:
        return False
    _ENV_LOADED = True
    try:
        from dotenv import load_dotenv
    except ImportError:
        return False

    backend_dir = Path(__file__).resolve().parents[1]
    project_root = backend_dir.parent
    loaded = False
    for env_path in (backend_dir / ".env", project_root / ".env"):
        if env_path.is_file():
            loaded = bool(load_dotenv(env_path, override=False)) or loaded
    return loaded


load_backend_env()

DEFAULT_SYSTEM_PROMPT = (
    "You are a medical information assistant. Answer the user's medical question "
    "clearly and concisely in factual prose so individual medical claims can be verified."
)


class LLMError(Exception):
    """Base exception for LLM provider errors."""

    status_code = 502

    def __init__(
        self,
        message: str = "",
        *,
        error_type: str | None = None,
        error_code: str | None = None,
        corrective_action: str | None = None,
        is_quota_or_billing: bool = False,
        http_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.error_code = error_code
        self.corrective_action = corrective_action
        self.is_quota_or_billing = is_quota_or_billing
        self.http_status = http_status


class LLMConfigurationError(LLMError):
    """Raised when required provider credentials or configuration are missing."""

    status_code = 503


class LLMRateLimitError(LLMError):
    """Raised when an upstream LLM provider rate-limits requests."""

    status_code = 429


class LLMBillingQuotaError(LLMRateLimitError):
    """Raised on non-retryable billing, credit, or spend-limit exhaustion (HTTP 429)."""

    status_code = 429


class LLMTimeoutError(LLMError):
    """Raised when an upstream LLM provider times out."""

    status_code = 504


class LLMProviderError(LLMError):
    """Raised when an upstream LLM provider returns an error or invalid response."""

    status_code = 502


QUOTA_OR_BILLING_MARKERS: dict[str, str] = {
    "insufficient_quota": "Check OpenAI billing plan and add prepaid credits at https://platform.openai.com/settings/organization/billing/.",
    "credit_balance_exhausted": "Your OpenAI credit balance is exhausted. Add credits at https://platform.openai.com/settings/organization/billing/.",
    "organization_spend_limit_exceeded": "Increase the organization monthly spend limit at https://platform.openai.com/settings/organization/limits.",
    "project_spend_limit_exceeded": "Increase the project spend limit in OpenAI Project Settings -> Limits.",
}


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _parse_retry_after(raw_value: str) -> float | None:
    val = (raw_value or "").strip()
    if not val:
        return None
    try:
        return max(0.0, min(float(val), 60.0))
    except ValueError:
        try:
            dt = parsedate_to_datetime(val)
            return max(0.0, min(dt.timestamp() - time.time(), 60.0))
        except Exception:
            return None


def _extract_error_info(resp: requests.Response) -> tuple[str | None, str | None, str]:
    """Safely extract (error_type, error_code, message) from an HTTP error response."""
    err_type: str | None = None
    err_code: str | None = None
    message = (resp.text or "unknown error").strip()[:200]
    try:
        err_json = resp.json()
        if isinstance(err_json, dict):
            err_obj = err_json.get("error")
            if isinstance(err_obj, dict):
                raw_type = err_obj.get("type") or err_obj.get("status")
                raw_code = err_obj.get("code")
                err_type = str(raw_type).strip() if raw_type is not None else None
                err_code = str(raw_code).strip() if raw_code is not None else None
                if err_obj.get("message"):
                    message = str(err_obj["message"]).strip()[:240]
            elif err_obj:
                message = str(err_obj).strip()[:240]
    except ValueError:
        pass
    return err_type, err_code, message


def _detect_billing_or_quota(
    error_type: str | None,
    error_code: str | None,
    message: str,
) -> tuple[str | None, str | None]:
    """Identify non-retryable billing/quota 429 conditions and return (marker, corrective_action)."""
    for candidate in (error_code, error_type):
        key = (candidate or "").strip().lower()
        if key in QUOTA_OR_BILLING_MARKERS:
            return key, QUOTA_OR_BILLING_MARKERS[key]
    low_msg = (message or "").lower()
    for marker, action in QUOTA_OR_BILLING_MARKERS.items():
        if marker in low_msg:
            return marker, action
    if "no credits remaining" in low_msg or "exceeded your current quota" in low_msg:
        return "insufficient_quota", QUOTA_OR_BILLING_MARKERS["insufficient_quota"]
    return None, None


def post_json_with_retries(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    provider_label: str,
    timeout: float,
    max_retries: int,
) -> dict[str, Any]:
    """POST JSON to an LLM REST endpoint with timeout, rate-limit, and billing/quota handling.

    Distinguishes transient `rate_limit_exceeded` (retried with Retry-After / exponential backoff + jitter)
    from non-retryable billing/quota errors (`insufficient_quota`, `credit_balance_exhausted`,
    `organization_spend_limit_exceeded`, `project_spend_limit_exceeded`).
    Never fabricates fallback answers on failure; raises typed `LLMError` subclasses.
    """
    attempts = max(1, max_retries + 1)
    for attempt in range(1, attempts + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.Timeout as exc:
            if attempt < attempts:
                time.sleep(min(2.0 * attempt, 5.0))
                continue
            raise LLMTimeoutError(f"{provider_label} request timed out after {timeout}s.") from exc
        except requests.RequestException as exc:
            if attempt < attempts:
                time.sleep(min(1.5 * attempt, 4.0))
                continue
            raise LLMProviderError(f"{provider_label} network error: {exc.__class__.__name__}") from exc

        if resp.status_code == 429:
            err_type, err_code, detail = _extract_error_info(resp)
            billing_marker, action = _detect_billing_or_quota(err_type, err_code, detail)
            if billing_marker:
                raise LLMBillingQuotaError(
                    f"{provider_label} billing/quota error (HTTP 429, type={err_type or 'unknown'}, "
                    f"code={err_code or billing_marker}): {detail} Corrective action: {action}",
                    error_type=err_type or billing_marker,
                    error_code=err_code or billing_marker,
                    corrective_action=action,
                    is_quota_or_billing=True,
                    http_status=429,
                )

            retry_after = _parse_retry_after(resp.headers.get("Retry-After", ""))
            backoff = min(2.0 * (2 ** (attempt - 1)), 30.0) + random.uniform(0.0, 1.0)
            delay = retry_after if retry_after is not None else backoff
            if attempt < attempts:
                time.sleep(delay)
                continue
            raise LLMRateLimitError(
                f"{provider_label} API rate limit exceeded (HTTP 429, type={err_type or 'rate_limit_exceeded'}, "
                f"code={err_code or 'rate_limit_exceeded'}): {detail}",
                error_type=err_type or "rate_limit_exceeded",
                error_code=err_code or "rate_limit_exceeded",
                corrective_action="Wait briefly and retry sequentially with lower request rate.",
                is_quota_or_billing=False,
                http_status=429,
            )

        if resp.status_code in (401, 403):
            err_type, err_code, detail = _extract_error_info(resp)
            raise LLMConfigurationError(
                f"{provider_label} API authentication failed (HTTP {resp.status_code}): {detail}",
                error_type=err_type or "authentication_error",
                error_code=err_code or str(resp.status_code),
                corrective_action=f"Verify {provider_label} API key permissions in backend/.env.",
                http_status=resp.status_code,
            )

        if resp.status_code >= 500:
            if attempt < attempts:
                time.sleep(min(2.0 * attempt, 5.0))
                continue
            raise LLMProviderError(
                f"{provider_label} server error (HTTP {resp.status_code}).",
                http_status=resp.status_code,
            )

        if resp.status_code >= 400:
            err_type, err_code, detail = _extract_error_info(resp)
            raise LLMProviderError(
                f"{provider_label} request rejected (HTTP {resp.status_code}): {detail}",
                error_type=err_type,
                error_code=err_code,
                http_status=resp.status_code,
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMProviderError(f"{provider_label} returned non-JSON response.") from exc

        if not isinstance(data, dict):
            raise LLMProviderError(f"{provider_label} returned unexpected payload format.")
        return data

    raise LLMProviderError(f"{provider_label} failed after {attempts} attempts.")


def _safe_error_detail(resp: requests.Response) -> str:
    return _extract_error_info(resp)[2]
