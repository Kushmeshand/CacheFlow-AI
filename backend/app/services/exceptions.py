"""Custom service-layer exceptions for CacheFlow AI."""

from __future__ import annotations


class CacheFlowError(Exception):
    """Base exception for CacheFlow AI domain errors."""


class RedisServiceError(CacheFlowError):
    """Raised when Redis is unreachable or a Redis command fails."""


class GeminiServiceError(CacheFlowError):
    """Raised when calling the Gemini API fails or is misconfigured."""

    def __init__(
        self,
        message: str,
        category: str = "api_error",
        http_status: int = 502,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.http_status = http_status


class CacheEntryNotFoundError(CacheFlowError):
    """Raised when a requested cache entry ID does not exist."""
