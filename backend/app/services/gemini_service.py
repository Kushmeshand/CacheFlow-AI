"""Google Gemini API client wrapper for cache-miss response generation."""

from __future__ import annotations

import logging
from typing import Any

from app.models.cache import GeminiResult
from app.services.exceptions import GeminiServiceError

logger = logging.getLogger(__name__)

_PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "changeme", "replace_me"}


class GeminiService:
    """Generates LLM responses via the official Google GenAI SDK."""

    def __init__(
        self,
        api_key: str | None,
        default_model: str = "gemini-3.5-flash-lite",
        timeout_seconds: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.default_model = default_model
        self.timeout_seconds = timeout_seconds
        self._client = client

    def is_configured(self) -> bool:
        """Return True if a non-placeholder Gemini API key or injected client exists."""
        if self._client is not None:
            return True
        return self._api_key.lower() not in _PLACEHOLDER_KEYS

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.is_configured():
            raise GeminiServiceError(
                "Gemini API key is not configured. Set GEMINI_API_KEY in the environment."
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
            raise GeminiServiceError(f"Failed to initialize Gemini client: {exc}") from exc

    def generate(
        self,
        prompt: str,
        model: str | None = None,
        context: dict[str, str] | None = None,
    ) -> GeminiResult:
        """Call Gemini to generate a response for a cache-miss query."""
        target_model = model or self.default_model
        client = self._get_client()

        try:
            from google.genai import types

            config = None
            if context:
                context_lines = ", ".join(f"{k}={v}" for k, v in sorted(context.items()))
                config = types.GenerateContentConfig(
                    system_instruction=f"Use the following request context: {context_lines}"
                )

            response = client.models.generate_content(
                model=target_model,
                contents=prompt,
                config=config,
            )
        except GeminiServiceError:
            raise
        except Exception as exc:
            logger.exception("Gemini API call failed for model '%s'.", target_model)
            raise GeminiServiceError(f"Gemini API request failed: {exc}") from exc

        text = getattr(response, "text", None)
        if not text or not isinstance(text, str) or not text.strip():
            raise GeminiServiceError("Gemini API returned an empty response.")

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
