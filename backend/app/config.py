"""Application configuration and runtime-mutable cache settings."""

from __future__ import annotations

import json
import threading
from functools import lru_cache
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_DEV_DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def _parse_cors_origins(value: str | list[str]) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip().rstrip("/") for item in value if str(item).strip()]
    raw = value.strip()
    if not raw:
        return []
    if raw.startswith("["):
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(item).strip().rstrip("/") for item in parsed if str(item).strip()]
    return [part.strip().rstrip("/") for part in raw.split(",") if part.strip()]


class Settings(BaseSettings):
    """Environment-backed application configuration."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "CacheFlow AI"
    app_version: str = "0.2.0"
    app_env: str = "development"
    log_level: str = "INFO"

    # Google Gemini API (shared key for hosted embeddings and LLM generation)
    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_timeout_seconds: float = Field(default=30.0, gt=0.0)
    gemini_max_retries: int = Field(default=2, ge=0, le=5)

    # Hosted Embeddings & Semantic Similarity
    embedding_provider: str = Field(default="gemini", min_length=1)
    embedding_model: str = Field(default="gemini-embedding-001", min_length=1)
    embedding_dimension: int = Field(default=768, ge=1, le=3072)
    embedding_timeout_seconds: float = Field(default=15.0, gt=0.0)
    embedding_max_retries: int = Field(default=2, ge=0, le=5)
    similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    faiss_search_top_k: int = Field(default=20, ge=1, le=200)
    query_vector_cache_size: int = Field(default=2048, ge=0, le=20000)

    # Redis & Cache TTL (supports redis:// and Upstash rediss:// TLS URLs)
    redis_url: str = Field(default="redis://localhost:6379/0")
    cache_ttl_seconds: int = Field(default=3600, ge=1)
    redis_key_prefix: str = Field(default="cacheflow", min_length=1)
    default_namespace: str = Field(default="default", min_length=1)

    # CORS for frontend integration (accepts JSON array or comma-separated URLs)
    frontend_url: str | None = Field(default=None)
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def validate_cors_origins(cls, value: str | list[str] | None) -> list[str]:
        if value is None:
            return []
        return _parse_cors_origins(value)

    @property
    def is_production(self) -> bool:
        return self.app_env.strip().lower() == "production"

    @property
    def effective_cors_origins(self) -> list[str]:
        """Return active CORS origins, excluding localhost defaults in production."""
        origins: list[str] = list(self.cors_origins)
        if self.frontend_url and self.frontend_url.strip():
            cleaned_frontend = self.frontend_url.strip().rstrip("/")
            if cleaned_frontend not in origins:
                origins.append(cleaned_frontend)

        if origins:
            return origins
        if self.is_production:
            return []
        return list(_DEV_DEFAULT_CORS_ORIGINS)


class RuntimeCacheSettings:
    """Thread-safe container for runtime-configurable cache settings."""

    def __init__(
        self,
        similarity_threshold: float,
        ttl_seconds: int,
        default_model: str,
        embedding_provider: str,
        embedding_model: str,
        embedding_dimension: int,
        default_namespace: str,
    ) -> None:
        self._lock = threading.RLock()
        self._similarity_threshold = similarity_threshold
        self._ttl_seconds = ttl_seconds
        self.default_model = default_model
        self.embedding_provider = embedding_provider
        self.embedding_model = embedding_model
        self.embedding_dimension = embedding_dimension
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
