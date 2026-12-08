"""Custom service-layer exceptions for CacheFlow AI."""

from __future__ import annotations


class CacheFlowError(Exception):
    """Base exception for CacheFlow AI domain errors."""


class RedisServiceError(CacheFlowError):
    """Raised when Redis is unreachable or a Redis command fails."""


class GeminiServiceError(CacheFlowError):
    """Raised when calling the Gemini LLM API fails or is misconfigured."""

    def __init__(
        self,
        message: str,
        category: str = "api_error",
        http_status: int = 502,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.http_status = http_status


class EmbeddingServiceError(CacheFlowError):
    """Raised when generating query embeddings fails or provider config is invalid."""

    def __init__(
        self,
        message: str,
        category: str = "embedding_error",
        http_status: int = 502,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.http_status = http_status


class IncompatibleEmbeddingError(CacheFlowError):
    """Raised when vectors from different models or dimensions are mixed."""


class CacheEntryNotFoundError(CacheFlowError):
    """Raised when a requested cache entry ID does not exist."""
