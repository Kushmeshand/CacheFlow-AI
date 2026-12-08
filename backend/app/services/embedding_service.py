"""Hosted embedding provider abstraction (Google Gemini Embeddings API)."""

from __future__ import annotations

import logging
import random
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx
import numpy as np

from app.config import Settings
from app.services.exceptions import EmbeddingServiceError

logger = logging.getLogger(__name__)

_PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "changeme", "replace_me"}
_RETRYABLE_CATEGORIES = {"rate_limit", "timeout", "network", "upstream_unavailable"}


def normalize_l2(vector: np.ndarray | list[float], expected_dimension: int) -> np.ndarray:
    """Validate dimensionality and L2-normalize a vector for FAISS IndexFlatIP."""
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 1 or arr.shape[0] != expected_dimension:
        raise EmbeddingServiceError(
            f"Embedding vector dimension mismatch: expected {expected_dimension}, "
            f"got shape {arr.shape}.",
            category="dimension_mismatch",
            http_status=502,
        )
    if not np.all(np.isfinite(arr)):
        raise EmbeddingServiceError(
            "Embedding provider returned non-finite vector values.",
            category="invalid_embedding",
            http_status=502,
        )
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        raise EmbeddingServiceError(
            "Embedding provider returned a zero-norm vector.",
            category="invalid_embedding",
            http_status=502,
        )
    normalized = arr / norm
    return np.ascontiguousarray(normalized, dtype=np.float32)


class BaseEmbeddingProvider(ABC):
    """Abstract interface for semantic embedding providers."""

    provider_name: str
    model_name: str
    dimension: int

    @abstractmethod
    def warmup(self) -> None:
        """Validate configuration or warm provider client without heavy local loads."""

    @abstractmethod
    def encode(self, text: str) -> np.ndarray:
        """Encode text into a 1-D L2-normalized float32 vector of size `dimension`."""


class GeminiEmbeddingProvider(BaseEmbeddingProvider):
    """Generates L2-normalized embeddings via Google Gemini Embeddings API."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str | None,
        model_name: str = "gemini-embedding-001",
        dimension: int = 768,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.5,
        client: Any | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.model_name = model_name.strip()
        self.dimension = int(dimension)
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self._client = client

    def is_configured(self) -> bool:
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
            raise EmbeddingServiceError(
                "Gemini API key is not configured for embeddings. "
                "Set GEMINI_API_KEY in the environment.",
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
            raise EmbeddingServiceError(
                f"Failed to initialize Gemini embedding client: {self._sanitize(str(exc))}",
                category="configuration",
                http_status=503,
            ) from exc

    def _classify_exception(self, exc: Exception) -> tuple[str, int, str]:
        raw_msg = self._sanitize(str(exc))
        lower_msg = raw_msg.lower()

        if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
            return "timeout", 504, f"Gemini embedding request timed out: {raw_msg}"
        if isinstance(exc, (ConnectionError, httpx.TransportError)):
            return "network", 502, f"Network error contacting Gemini Embeddings API: {raw_msg}"

        code = getattr(exc, "code", None)
        status_str = str(getattr(exc, "status", "") or "").upper()
        api_msg = self._sanitize(str(getattr(exc, "message", None) or raw_msg))

        if (
            code in (401, 403)
            or status_str in {"UNAUTHENTICATED", "PERMISSION_DENIED"}
            or ("api key not valid" in lower_msg or "invalid api key" in lower_msg)
        ):
            return "authentication", 502, f"Gemini embedding authentication error: {api_msg}"

        if (
            code == 429
            or status_str == "RESOURCE_EXHAUSTED"
            or "rate limit" in lower_msg
            or "quota" in lower_msg
        ):
            return "rate_limit", 429, f"Gemini embedding quota/rate limit exceeded: {api_msg}"

        if (
            code == 404
            or status_str == "NOT_FOUND"
            or ("model" in lower_msg and "not found" in lower_msg)
        ):
            return (
                "model_unavailable",
                502,
                f"Configured Gemini embedding model '{self.model_name}' unavailable: {api_msg}",
            )

        if code == 504 or status_str == "DEADLINE_EXCEEDED":
            return "timeout", 504, f"Gemini embedding deadline exceeded: {api_msg}"

        if isinstance(code, int) and code >= 500:
            http_status = 503 if code == 503 else 502
            return (
                "upstream_unavailable",
                http_status,
                f"Gemini Embeddings API temporarily unavailable ({code}): {api_msg}",
            )

        return "embedding_error", 502, f"Gemini embedding request failed: {api_msg}"

    def warmup(self) -> None:
        """Initialize client lazily if credentials are configured; do not fail boot if unset."""
        if self.is_configured():
            self._get_client()

    def encode(self, text: str) -> np.ndarray:
        """Request a normalized embedding vector from Google Gemini Embeddings API."""
        client = self._get_client()

        from google.genai import types

        config = types.EmbedContentConfig(
            task_type="SEMANTIC_SIMILARITY",
            output_dimensionality=self.dimension,
        )

        attempts = 1 + self.max_retries
        last_error: EmbeddingServiceError | None = None

        for attempt in range(attempts):
            try:
                response = client.models.embed_content(
                    model=self.model_name,
                    contents=text,
                    config=config,
                )
                break
            except EmbeddingServiceError:
                raise
            except Exception as exc:
                category, http_status, message = self._classify_exception(exc)
                last_error = EmbeddingServiceError(
                    message,
                    category=category,
                    http_status=http_status,
                )
                should_retry = category in _RETRYABLE_CATEGORIES and attempt < attempts - 1
                logger.warning(
                    "Gemini embedding attempt %d/%d failed [%s] for model '%s': %s",
                    attempt + 1,
                    attempts,
                    category,
                    self.model_name,
                    message,
                )
                if should_retry:
                    if self.retry_backoff_seconds > 0:
                        delay = self.retry_backoff_seconds * (2**attempt) + random.uniform(0.0, 0.2)
                        time.sleep(delay)
                    continue
                raise last_error from exc
        else:
            assert last_error is not None
            raise last_error

        embeddings = getattr(response, "embeddings", None)
        if not embeddings:
            raise EmbeddingServiceError(
                "Gemini Embeddings API returned no embedding vectors.",
                category="invalid_embedding",
                http_status=502,
            )

        values = getattr(embeddings[0], "values", None)
        if not values:
            raise EmbeddingServiceError(
                "Gemini Embeddings API returned empty embedding values.",
                category="invalid_embedding",
                http_status=502,
            )

        return normalize_l2(values, expected_dimension=self.dimension)


class EmbeddingService:
    """Facade wrapping a configured BaseEmbeddingProvider."""

    def __init__(self, provider: BaseEmbeddingProvider) -> None:
        self.provider = provider

    @property
    def provider_name(self) -> str:
        return self.provider.provider_name

    @property
    def model_name(self) -> str:
        return self.provider.model_name

    @property
    def dimension(self) -> int:
        return self.provider.dimension

    def warmup(self) -> None:
        self.provider.warmup()

    def encode(self, text: str) -> np.ndarray:
        return self.provider.encode(text)


def build_embedding_service(settings: Settings) -> EmbeddingService:
    """Instantiate the configured hosted embedding provider."""
    provider_name = settings.embedding_provider.strip().lower()
    if provider_name == "gemini":
        provider = GeminiEmbeddingProvider(
            api_key=settings.gemini_api_key,
            model_name=settings.embedding_model,
            dimension=settings.embedding_dimension,
            timeout_seconds=settings.embedding_timeout_seconds,
            max_retries=settings.embedding_max_retries,
        )
        return EmbeddingService(provider=provider)

    raise EmbeddingServiceError(
        f"Unsupported EMBEDDING_PROVIDER '{settings.embedding_provider}'. "
        "Supported provider: 'gemini'.",
        category="configuration",
        http_status=500,
    )
