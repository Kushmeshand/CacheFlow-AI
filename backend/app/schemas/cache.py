"""Pydantic schemas for CacheFlow AI API endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    """Health check response summarizing API, Redis, and FAISS status."""

    status: Literal["healthy", "unhealthy"]
    service: str
    version: str
    redis_connected: bool
    redis_error: str | None = None
    faiss_index_size: int
    default_model: str
    embedding_provider: str = "gemini"
    embedding_model: str
    embedding_dimension: int = 768
    timestamp: str


class QueryRequest(BaseModel):
    """Input payload for semantic cache query execution."""

    query: str = Field(..., min_length=1, max_length=16000, description="User prompt/query.")
    model: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Optional Gemini model override; defaults to configured model.",
    )
    namespace: str = Field(
        default="default",
        min_length=1,
        max_length=128,
        description="Logical cache namespace for user/session/tenant isolation.",
    )
    context: dict[str, str] | None = Field(
        default=None,
        description="Optional structured context key-value pairs used for cache isolation.",
    )
    similarity_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional per-request cosine similarity threshold override.",
    )

    @field_validator("query")
    @classmethod
    def validate_non_blank_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query must contain non-whitespace characters.")
        return value

    @field_validator("namespace")
    @classmethod
    def validate_namespace(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Namespace must not be blank.")
        return cleaned


class QueryResponse(BaseModel):
    """Structured response returned by POST /api/query."""

    answer: str
    cache_status: Literal["HIT", "MISS"]
    similarity_score: float | None = None
    matched_query: str | None = None
    response_latency_ms: float
    cache_lookup_latency_ms: float | None = None
    llm_model: str
    estimated_tokens_saved: int | None = None
    embedding_reused: bool = False
    entry_id: str
    namespace: str
    normalized_query: str


class CacheEntrySummary(BaseModel):
    """Public representation of a cached entry without raw embedding vectors."""

    entry_id: str
    faiss_id: int
    original_query: str
    normalized_query: str
    response: str
    model_id: str
    namespace: str
    context: dict[str, str] | None = None
    context_hash: str
    embedding_provider: str = ""
    embedding_model: str
    embedding_dim: int
    created_at: str
    expires_at: str | None = None
    ttl_seconds: int
    remaining_ttl_seconds: int | None = None
    hit_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class CacheEntriesResponse(BaseModel):
    """Paginated list of cached entries currently present in Redis."""

    total: int
    entries: list[CacheEntrySummary]


class DeleteEntryResponse(BaseModel):
    """Response returned when deleting a single cached entry."""

    deleted: bool
    entry_id: str
    message: str


class ClearCacheResponse(BaseModel):
    """Response returned after clearing cached entries."""

    cleared_entries: int
    faiss_index_size: int
    message: str


class CacheSettingsResponse(BaseModel):
    """Current runtime and static configuration for the semantic cache."""

    similarity_threshold: float
    ttl_seconds: int
    default_model: str
    embedding_provider: str = "gemini"
    embedding_model: str
    embedding_dimension: int = 768
    default_namespace: str


class CacheSettingsUpdateRequest(BaseModel):
    """Partial or full update payload for mutable cache settings."""

    similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    ttl_seconds: int | None = Field(default=None, ge=1)


class CacheStatsResponse(BaseModel):
    """Analytics response distinguishing measured metrics from estimates."""

    # Measured metrics
    total_queries: int
    cache_hits: int
    cache_misses: int
    cache_hit_rate: float
    gemini_api_calls: int
    embedding_api_calls: int = 0
    avg_hit_latency_ms: float
    avg_miss_latency_ms: float
    avg_cache_lookup_latency_ms: float = 0.0
    current_cache_entries: int
    faiss_index_size: int

    # Estimated metrics
    estimated_llm_calls_avoided: int
    estimated_tokens_saved: int | None = None

    # Explicit provenance / methodology
    measured_fields: list[str]
    estimated_fields: list[str]
    methodology: str
