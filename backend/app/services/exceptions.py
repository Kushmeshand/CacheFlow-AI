"""Custom service-layer exceptions for CacheFlow AI."""

from __future__ import annotations


class CacheFlowError(Exception):
    """Base exception for CacheFlow AI domain errors."""


class RedisServiceError(CacheFlowError):
    """Raised when Redis is unreachable or a Redis command fails."""


class GeminiServiceError(CacheFlowError):
    """Raised when calling the Gemini API fails or is misconfigured."""


class CacheEntryNotFoundError(CacheFlowError):
    """Raised when a requested cache entry ID does not exist."""
