"""REST API endpoints for CacheFlow AI."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import JSONResponse

from app.api.dependencies import get_app_settings, get_cache_service, get_runtime_settings
from app.config import RuntimeCacheSettings, Settings
from app.schemas.cache import (
    CacheEntriesResponse,
    CacheEntrySummary,
    CacheSettingsResponse,
    CacheSettingsUpdateRequest,
    CacheStatsResponse,
    ClearCacheResponse,
    DeleteEntryResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from app.services.cache_service import CacheService
from app.services.exceptions import (
    CacheEntryNotFoundError,
    EmbeddingServiceError,
    GeminiServiceError,
    RedisServiceError,
)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check(
    settings: Settings = Depends(get_app_settings),
    cache_service: CacheService = Depends(get_cache_service),
) -> HealthResponse | JSONResponse:
    """Report application, Redis, and FAISS index health."""
    timestamp = datetime.now(UTC).isoformat()
    faiss_size = cache_service.faiss_service.size
    try:
        redis_ok = cache_service.redis_service.ping()
        payload = HealthResponse(
            status="healthy" if redis_ok else "unhealthy",
            service=settings.app_name,
            version=settings.app_version,
            redis_connected=redis_ok,
            redis_error=None if redis_ok else "Redis ping returned False.",
            faiss_index_size=faiss_size,
            default_model=settings.gemini_model,
            embedding_provider=settings.embedding_provider,
            embedding_model=settings.embedding_model,
            embedding_dimension=settings.embedding_dimension,
            timestamp=timestamp,
        )
        if not redis_ok:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(),
            )
        return payload
    except RedisServiceError as exc:
        payload = HealthResponse(
            status="unhealthy",
            service=settings.app_name,
            version=settings.app_version,
            redis_connected=False,
            redis_error=str(exc),
            faiss_index_size=faiss_size,
            default_model=settings.gemini_model,
            embedding_provider=settings.embedding_provider,
            embedding_model=settings.embedding_model,
            embedding_dimension=settings.embedding_dimension,
            timestamp=timestamp,
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )


@router.post("/api/query", response_model=QueryResponse, tags=["Query"])
def execute_query(
    request: QueryRequest,
    cache_service: CacheService = Depends(get_cache_service),
) -> QueryResponse:
    """Execute the semantic caching pipeline for a user query."""
    try:
        outcome = cache_service.process_query(
            query=request.query,
            model=request.model,
            namespace=request.namespace,
            context=request.context,
            similarity_threshold=request.similarity_threshold,
        )
    except RedisServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Redis cache backend unavailable: {exc}",
        ) from exc
    except EmbeddingServiceError as exc:
        raise HTTPException(
            status_code=exc.http_status,
            detail=f"Embedding generation failed [{exc.category}]: {exc}",
        ) from exc
    except GeminiServiceError as exc:
        raise HTTPException(
            status_code=exc.http_status,
            detail=f"Gemini LLM generation failed [{exc.category}]: {exc}",
        ) from exc

    return QueryResponse(
        answer=outcome.answer,
        cache_status=outcome.cache_status,
        similarity_score=outcome.similarity_score,
        matched_query=outcome.matched_query,
        response_latency_ms=outcome.response_latency_ms,
        cache_lookup_latency_ms=outcome.cache_lookup_latency_ms,
        llm_model=outcome.llm_model,
        estimated_tokens_saved=outcome.estimated_tokens_saved,
        embedding_reused=outcome.embedding_reused,
        entry_id=outcome.entry_id,
        namespace=outcome.namespace,
        normalized_query=outcome.normalized_query,
    )


@router.get("/api/cache/stats", response_model=CacheStatsResponse, tags=["Cache Analytics"])
def get_cache_stats(
    cache_service: CacheService = Depends(get_cache_service),
) -> CacheStatsResponse:
    """Return measured cache performance counters and grounded savings estimates."""
    try:
        snapshot, redis_count, faiss_count = cache_service.get_stats()
    except RedisServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Redis cache backend unavailable: {exc}",
        ) from exc

    return CacheStatsResponse(
        total_queries=snapshot.total_queries,
        cache_hits=snapshot.cache_hits,
        cache_misses=snapshot.cache_misses,
        cache_hit_rate=snapshot.cache_hit_rate,
        gemini_api_calls=snapshot.gemini_api_calls,
        embedding_api_calls=snapshot.embedding_api_calls,
        avg_hit_latency_ms=snapshot.avg_hit_latency_ms,
        avg_miss_latency_ms=snapshot.avg_miss_latency_ms,
        avg_cache_lookup_latency_ms=snapshot.avg_cache_lookup_latency_ms,
        current_cache_entries=redis_count,
        faiss_index_size=faiss_count,
        estimated_llm_calls_avoided=snapshot.estimated_llm_calls_avoided,
        estimated_tokens_saved=snapshot.estimated_tokens_saved,
        measured_fields=[
            "total_queries",
            "cache_hits",
            "cache_misses",
            "cache_hit_rate",
            "gemini_api_calls",
            "embedding_api_calls",
            "avg_hit_latency_ms",
            "avg_miss_latency_ms",
            "avg_cache_lookup_latency_ms",
            "current_cache_entries",
            "faiss_index_size",
        ],
        estimated_fields=[
            "estimated_llm_calls_avoided",
            "estimated_tokens_saved",
        ],
        methodology=(
            "Measured fields record exact runtime counters and Redis/FAISS counts. "
            "estimated_llm_calls_avoided equals cache_hits assuming each hit avoided one "
            "upstream LLM request. estimated_tokens_saved sums recorded Gemini usage_metadata "
            "total_tokens from reused entries and is null when usage metadata is unavailable."
        ),
    )


@router.get("/api/cache/entries", response_model=CacheEntriesResponse, tags=["Cache Management"])
def list_cache_entries(
    namespace: str | None = Query(default=None, description="Optional namespace filter."),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    cache_service: CacheService = Depends(get_cache_service),
) -> CacheEntriesResponse:
    """List active cached entries stored in Redis."""
    try:
        entries_with_ttl = cache_service.list_entries(namespace=namespace)
    except RedisServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Redis cache backend unavailable: {exc}",
        ) from exc

    total = len(entries_with_ttl)
    page = entries_with_ttl[offset : offset + limit]
    summaries = [
        CacheEntrySummary(
            entry_id=entry.entry_id,
            faiss_id=entry.faiss_id,
            original_query=entry.original_query,
            normalized_query=entry.normalized_query,
            response=entry.response,
            model_id=entry.model_id,
            namespace=entry.namespace,
            context=entry.context,
            context_hash=entry.context_hash,
            embedding_provider=entry.embedding_provider,
            embedding_model=entry.embedding_model,
            embedding_dim=entry.embedding_dim,
            created_at=entry.created_at,
            expires_at=entry.expires_at,
            ttl_seconds=entry.ttl_seconds,
            remaining_ttl_seconds=remaining_ttl,
            hit_count=entry.hit_count,
            metadata=entry.metadata,
        )
        for entry, remaining_ttl in page
    ]
    return CacheEntriesResponse(total=total, entries=summaries)


@router.delete(
    "/api/cache/entries/{entry_id}",
    response_model=DeleteEntryResponse,
    tags=["Cache Management"],
)
def delete_cache_entry(
    entry_id: str,
    cache_service: CacheService = Depends(get_cache_service),
) -> DeleteEntryResponse:
    """Delete a specific cache entry from both Redis and FAISS."""
    try:
        cache_service.delete_entry(entry_id)
    except CacheEntryNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except RedisServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Redis cache backend unavailable: {exc}",
        ) from exc

    return DeleteEntryResponse(
        deleted=True,
        entry_id=entry_id,
        message=f"Cache entry '{entry_id}' deleted from Redis and FAISS.",
    )


@router.delete("/api/cache/clear", response_model=ClearCacheResponse, tags=["Cache Management"])
def clear_cache(
    cache_service: CacheService = Depends(get_cache_service),
) -> ClearCacheResponse:
    """Clear all CacheFlow entries from Redis and reset the FAISS index."""
    try:
        cleared, faiss_size = cache_service.clear_cache()
    except RedisServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Redis cache backend unavailable: {exc}",
        ) from exc

    return ClearCacheResponse(
        cleared_entries=cleared,
        faiss_index_size=faiss_size,
        message=f"Cleared {cleared} entries from Redis and reset FAISS index.",
    )


@router.get("/api/cache/settings", response_model=CacheSettingsResponse, tags=["Cache Settings"])
def get_cache_settings(
    runtime_settings: RuntimeCacheSettings = Depends(get_runtime_settings),
) -> CacheSettingsResponse:
    """Retrieve current similarity threshold, TTL, and model defaults."""
    return CacheSettingsResponse(
        similarity_threshold=runtime_settings.similarity_threshold,
        ttl_seconds=runtime_settings.ttl_seconds,
        default_model=runtime_settings.default_model,
        embedding_provider=runtime_settings.embedding_provider,
        embedding_model=runtime_settings.embedding_model,
        embedding_dimension=runtime_settings.embedding_dimension,
        default_namespace=runtime_settings.default_namespace,
    )


@router.put("/api/cache/settings", response_model=CacheSettingsResponse, tags=["Cache Settings"])
def update_cache_settings(
    payload: CacheSettingsUpdateRequest,
    runtime_settings: RuntimeCacheSettings = Depends(get_runtime_settings),
) -> CacheSettingsResponse:
    """Update runtime similarity threshold and/or default cache TTL."""
    if payload.similarity_threshold is None and payload.ttl_seconds is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide at least one setting to update (similarity_threshold or ttl_seconds).",
        )

    threshold, ttl = runtime_settings.update(
        similarity_threshold=payload.similarity_threshold,
        ttl_seconds=payload.ttl_seconds,
    )
    return CacheSettingsResponse(
        similarity_threshold=threshold,
        ttl_seconds=ttl,
        default_model=runtime_settings.default_model,
        embedding_provider=runtime_settings.embedding_provider,
        embedding_model=runtime_settings.embedding_model,
        embedding_dimension=runtime_settings.embedding_dimension,
        default_namespace=runtime_settings.default_namespace,
    )
