"""Google Gemini API client wrapper for cache-miss response generation."""

from __future__ import annotations

import logging
import random
import time
from typing import Any

import httpx

from app.models.cache import GeminiResult
from app.services.exceptions import GeminiServiceError

logger = logging.getLogger(__name__)

_PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "changeme", "replace_me"}
_RETRYABLE_CATEGORIES = {"rate_limit", "timeout", "network", "upstream_unavailable"}


class GeminiService:
    """Generates LLM responses via the official Google GenAI SDK with retries."""

    def __init__(
        self,
        api_key: str | None,
        default_model: str = "gemini-3.5-flash-lite",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
        client: Any | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.default_model = default_model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self._client = client

    def is_configured(self) -> bool:
        """Return True if a non-placeholder Gemini API key or injected client exists."""
        if self._client is not None:
            return True
        return self._api_key.lower() not in _PLACEHOLDER_KEYS

    def _sanitize(self, text: str) -> str:
        if self._api_key and self._api_key in text:
            return text.replace(self._api_key, "[REDACTED]")
        return text

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.is_configured():
            raise GeminiServiceError(
                "Gemini API key is not configured. Set GEMINI_API_KEY in the environment.",
                category="configuration",
                http_status=503,
            )
        try:
            from google import genai
            from google.genai import types

            timeout_ms = max(1000, int(self.timeout_seconds * 1000))
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
            return self._client
        except Exception as exc:
            raise GeminiServiceError(
                f"Failed to initialize Gemini client: {self._sanitize(str(exc))}",
                category="configuration",
                http_status=503,
            ) from exc

    def _classify_exception(self, exc: Exception) -> tuple[str, int, str]:
        """Classify SDK, HTTP, and network errors into clear categories."""
        raw_msg = self._sanitize(str(exc))
        lower_msg = raw_msg.lower()

        if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
            return "timeout", 504, f"Gemini API request timed out: {raw_msg}"
        if isinstance(exc, (ConnectionError, httpx.TransportError)):
            return "network", 502, f"Network error contacting Gemini API: {raw_msg}"

        code = getattr(exc, "code", None)
        status_str = str(getattr(exc, "status", "") or "").upper()
        api_msg = self._sanitize(str(getattr(exc, "message", None) or raw_msg))

        if (
            code in (401, 403)
            or status_str in {"UNAUTHENTICATED", "PERMISSION_DENIED"}
            or ("api key not valid" in lower_msg or "invalid api key" in lower_msg)
        ):
            return "authentication", 502, f"Gemini authentication error: {api_msg}"

        if (
            code == 429
            or status_str == "RESOURCE_EXHAUSTED"
            or "rate limit" in lower_msg
            or ("quota" in lower_msg)
        ):
            return "rate_limit", 429, f"Gemini rate limit or quota exceeded: {api_msg}"

        if (
            code == 404
            or status_str == "NOT_FOUND"
            or ("model" in lower_msg and "not found" in lower_msg)
        ):
            return "model_unavailable", 502, f"Requested Gemini model unavailable: {api_msg}"

        if code == 504 or status_str == "DEADLINE_EXCEEDED":
            return "timeout", 504, f"Gemini upstream deadline exceeded: {api_msg}"

        if isinstance(code, int) and code >= 500:
            http_status = 503 if code == 503 else 502
            return (
                "upstream_unavailable",
                http_status,
                (
                    f"Gemini upstream service is temporarily unavailable ({code}). "
                    f"{api_msg} Please retry shortly."
                ),
            )

        return "api_error", 502, f"Gemini API request failed: {api_msg}"

    def generate(
        self,
        prompt: str,
        model: str | None = None,
        context: dict[str, str] | None = None,
    ) -> GeminiResult:
        """Call Gemini to generate a response for a cache-miss query."""
        target_model = model or self.default_model
        client = self._get_client()

        from google.genai import types

        config = None
        if context:
            context_lines = ", ".join(f"{k}={v}" for k, v in sorted(context.items()))
            config = types.GenerateContentConfig(
                system_instruction=f"Use the following request context: {context_lines}"
            )

        last_error: GeminiServiceError | None = None
        attempts = 1 + self.max_retries

        for attempt in range(attempts):
            try:
                response = client.models.generate_content(
                    model=target_model,
                    contents=prompt,
                    config=config,
                )
                break
            except GeminiServiceError:
                raise
            except Exception as exc:
                category, http_status, message = self._classify_exception(exc)
                last_error = GeminiServiceError(
                    message,
                    category=category,
                    http_status=http_status,
                )
                should_retry = category in _RETRYABLE_CATEGORIES and attempt < attempts - 1
                logger.warning(
                    "Gemini call attempt %d/%d failed [%s] for model '%s': %s",
                    attempt + 1,
                    attempts,
                    category,
                    target_model,
                    message,
                )
                if should_retry:
                    if self.retry_backoff_seconds > 0:
                        delay = self.retry_backoff_seconds * (2**attempt) + random.uniform(
                            0.0, 0.25
                        )
                        time.sleep(delay)
                    continue
                raise last_error from exc
        else:
            assert last_error is not None
            raise last_error

        text = getattr(response, "text", None)
        if not text or not isinstance(text, str) or not text.strip():
            raise GeminiServiceError(
                "Gemini API returned an empty response.",
                category="api_error",
                http_status=502,
            )

        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
        completion_tokens = getattr(usage, "candidates_token_count", None) if usage else None
        total_tokens = getattr(usage, "total_token_count", None) if usage else None

        return GeminiResult(
            text=text.strip(),
            model_id=target_model,
            prompt_tokens=int(prompt_tokens) if isinstance(prompt_tokens, int) else None,
            completion_tokens=(
                int(completion_tokens) if isinstance(completion_tokens, int) else None
            ),
            total_tokens=int(total_tokens) if isinstance(total_tokens, int) else None,
        )
