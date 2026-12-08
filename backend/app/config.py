"""Application configuration and runtime-mutable cache settings."""

from __future__ import annotations

import threading
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed application configuration."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "CacheFlow AI"
    app_version: str = "0.1.0"
    app_env: str = "development"
    log_level: str = "INFO"

    # Google Gemini API
    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_timeout_seconds: float = Field(default=30.0, gt=0.0)
    gemini_max_retries: int = Field(default=2, ge=0, le=5)

    # Embeddings & Semantic Similarity
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    faiss_search_top_k: int = Field(default=20, ge=1, le=200)

    # Redis & Cache TTL
    redis_url: str = Field(default="redis://localhost:6379/0")
    cache_ttl_seconds: int = Field(default=3600, ge=1)
    redis_key_prefix: str = Field(default="cacheflow", min_length=1)
    default_namespace: str = Field(default="default", min_length=1)

    # CORS for local frontend integration
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )


class RuntimeCacheSettings:
    """Thread-safe container for runtime-configurable cache settings."""

    def __init__(
        self,
        similarity_threshold: float,
        ttl_seconds: int,
        default_model: str,
        embedding_model: str,
        default_namespace: str,
    ) -> None:
        self._lock = threading.RLock()
        self._similarity_threshold = similarity_threshold
        self._ttl_seconds = ttl_seconds
        self.default_model = default_model
        self.embedding_model = embedding_model
        self.default_namespace = default_namespace

    @property
    def similarity_threshold(self) -> float:
        with self._lock:
            return self._similarity_threshold

    @property
    def ttl_seconds(self) -> int:
        with self._lock:
            return self._ttl_seconds

    def update(
        self,
        similarity_threshold: float | None = None,
        ttl_seconds: int | None = None,
    ) -> tuple[float, int]:
        """Atomically update mutable cache parameters and return the current values."""
        with self._lock:
            if similarity_threshold is not None:
                self._similarity_threshold = similarity_threshold
            if ttl_seconds is not None:
                self._ttl_seconds = ttl_seconds
            return self._similarity_threshold, self._ttl_seconds


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance loaded from environment."""
    return Settings()
