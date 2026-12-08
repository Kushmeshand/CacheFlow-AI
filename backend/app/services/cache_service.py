"""Semantic caching orchestrator coordinating embeddings, FAISS, Redis, and Gemini."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import OrderedDict
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from app.config import RuntimeCacheSettings
from app.models.cache import CacheEntry, QueryOutcome
from app.services.analytics_service import AnalyticsService, AnalyticsSnapshot
from app.services.embedding_service import EmbeddingService
from app.services.exceptions import CacheEntryNotFoundError
from app.services.faiss_service import FaissService
from app.services.gemini_service import GeminiService
from app.services.redis_service import RedisService
from app.utils.text import compute_context_hash, normalize_query

logger = logging.getLogger(__name__)


class CacheService:
    """Core semantic cache pipeline and synchronization coordinator."""

    def __init__(
        self,
        runtime_settings: RuntimeCacheSettings,
        embedding_service: EmbeddingService,
        faiss_service: FaissService,
        redis_service: RedisService,
        gemini_service: GeminiService,
        analytics_service: AnalyticsService,
        search_top_k: int = 20,
        query_vector_cache_size: int = 2048,
    ) -> None:
        self.runtime_settings = runtime_settings
        self.embedding_service = embedding_service
        self.faiss_service = faiss_service
        self.redis_service = redis_service
        self.gemini_service = gemini_service
        self.analytics_service = analytics_service
        self.search_top_k = search_top_k
        self._generation_lock = threading.Lock()
        self._clear_generation = 0
        self._vector_cache_size = max(0, int(query_vector_cache_size))
        self._vector_cache_lock = threading.Lock()
        self._query_vector_cache: OrderedDict[tuple[str, str, int, str], np.ndarray] = OrderedDict()

    def _vector_cache_key(self, normalized_query: str) -> tuple[str, str, int, str]:
        return (
            self.embedding_service.provider_name,
            self.embedding_service.model_name,
            self.embedding_service.dimension,
            normalized_query,
        )

    def _get_cached_query_vector(self, normalized_query: str) -> np.ndarray | None:
        if self._vector_cache_size <= 0:
            return None
        key = self._vector_cache_key(normalized_query)
        with self._vector_cache_lock:
            vec = self._query_vector_cache.get(key)
            if vec is None:
                return None
            self._query_vector_cache.move_to_end(key)
            return vec

    def _put_cached_query_vector(self, normalized_query: str, vector: np.ndarray) -> None:
        if self._vector_cache_size <= 0:
            return
        key = self._vector_cache_key(normalized_query)
        with self._vector_cache_lock:
            self._query_vector_cache[key] = vector
            self._query_vector_cache.move_to_end(key)
            while len(self._query_vector_cache) > self._vector_cache_size:
                self._query_vector_cache.popitem(last=False)

    def _evict_cached_query_vector(self, normalized_query: str) -> None:
        key = self._vector_cache_key(normalized_query)
        with self._vector_cache_lock:
            self._query_vector_cache.pop(key, None)

    def _clear_cached_query_vectors(self) -> None:
        with self._vector_cache_lock:
            self._query_vector_cache.clear()

    def initialize_from_redis(self) -> int:
        """Rebuild FAISS from compatible Redis entries and invalidate on model change."""
        self.faiss_service.configure_space(
            dimension=self.embedding_service.dimension,
            embedding_provider=self.embedding_service.provider_name,
            embedding_model=self.embedding_service.model_name,
        )

        previous_meta = self.redis_service.get_index_metadata()
        if previous_meta is not None:
            prev_provider = str(previous_meta.get("embedding_provider", ""))
            prev_model = str(previous_meta.get("embedding_model", ""))
            prev_dim = int(previous_meta.get("embedding_dim", 0))
            if (
                prev_provider != self.embedding_service.provider_name
                or prev_model != self.embedding_service.model_name
                or prev_dim != self.embedding_service.dimension
            ):
                logger.warning(
                    "Embedding configuration changed (%s/%s/%d -> %s/%s/%d); "
                    "resetting FAISS index and skipping incompatible Redis entries.",
                    prev_provider or "legacy",
                    prev_model or "unknown",
                    prev_dim,
                    self.embedding_service.provider_name,
                    self.embedding_service.model_name,
                    self.embedding_service.dimension,
                )
                self.faiss_service.reset()
                self._clear_cached_query_vectors()

        entries_with_ttl = self.redis_service.list_entries()
        entries = [entry for entry, _ in entries_with_ttl]
        rebuilt = self.faiss_service.rebuild(entries)

        self._clear_cached_query_vectors()
        for entry in entries:
            if self.faiss_service.is_entry_compatible(entry):
                vec = np.asarray(entry.embedding, dtype=np.float32)
                self._put_cached_query_vector(entry.normalized_query, vec)

        self.redis_service.set_index_metadata(
            embedding_provider=self.embedding_service.provider_name,
            embedding_model=self.embedding_service.model_name,
            embedding_dimension=self.embedding_service.dimension,
        )
        return rebuilt

    def _current_generation(self) -> int:
        with self._generation_lock:
            return self._clear_generation

    def process_query(
        self,
        query: str,
        model: str | None = None,
        namespace: str | None = None,
        context: dict[str, str] | None = None,
        similarity_threshold: float | None = None,
    ) -> QueryOutcome:
        """Execute semantic cache lookup (HIT) or Gemini generation + store (MISS)."""
        start = time.perf_counter()
        generation_at_start = self._current_generation()

        target_model = (model or self.runtime_settings.default_model).strip()
        target_namespace = (namespace or self.runtime_settings.default_namespace).strip()
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.runtime_settings.similarity_threshold
        )

        normalized = normalize_query(query)
        context_hash = compute_context_hash(context)

        cached_vector = self._get_cached_query_vector(normalized)
        embedding_reused = cached_vector is not None
        if cached_vector is not None:
            query_vector = cached_vector
        else:
            query_vector = self.embedding_service.encode(normalized)
            self.analytics_service.record_embedding_call()

        # Search FAISS for nearest semantic neighbors
        candidates = self.faiss_service.search(query_vector, top_k=self.search_top_k)

        for candidate in candidates:
            if candidate.similarity_score < threshold:
                # Candidates are ordered by descending cosine similarity
                break

            if candidate.entry_id is None:
                self.faiss_service.remove_by_faiss_id(candidate.faiss_id)
                continue

            entry = self.redis_service.get_entry(candidate.entry_id)
            if entry is None:
                logger.debug(
                    "Removing stale FAISS ID %d (entry '%s' missing from Redis).",
                    candidate.faiss_id,
                    candidate.entry_id,
                )
                self.faiss_service.remove_by_faiss_id(candidate.faiss_id)
                continue

            if not self._is_compatible(entry, target_model, target_namespace, context_hash):
                continue

            # Valid semantic cache HIT
            self.redis_service.increment_hit_count(entry.entry_id)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

            # Cache normalized-query vector so exact replays avoid future embedding calls
            self._put_cached_query_vector(normalized, query_vector)

            tokens_saved = entry.metadata.get("total_tokens")
            estimated_tokens_saved = (
                int(tokens_saved) if isinstance(tokens_saved, int) and tokens_saved > 0 else None
            )
            self.analytics_service.record_hit(
                latency_ms=latency_ms,
                estimated_tokens_saved=estimated_tokens_saved,
                cache_lookup_latency_ms=latency_ms,
            )

            return QueryOutcome(
                answer=entry.response,
                cache_status="HIT",
                similarity_score=round(candidate.similarity_score, 6),
                matched_query=entry.original_query,
                response_latency_ms=latency_ms,
                cache_lookup_latency_ms=latency_ms,
                llm_model=entry.model_id,
                estimated_tokens_saved=estimated_tokens_saved,
                embedding_reused=embedding_reused,
                entry_id=entry.entry_id,
                namespace=entry.namespace,
                normalized_query=normalized,
            )

        lookup_latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        # Cache MISS -> generate response via Gemini LLM
        gemini_result = self.gemini_service.generate(
            prompt=query,
            model=target_model,
            context=context,
        )

        entry_id = uuid.uuid4().hex
        ttl_seconds = self.runtime_settings.ttl_seconds
        now = datetime.now(UTC)
        expires_at = (now + timedelta(seconds=ttl_seconds)).isoformat()

        metadata: dict[str, Any] = {}
        if gemini_result.prompt_tokens is not None:
            metadata["prompt_tokens"] = gemini_result.prompt_tokens
        if gemini_result.completion_tokens is not None:
            metadata["completion_tokens"] = gemini_result.completion_tokens
        if gemini_result.total_tokens is not None:
            metadata["total_tokens"] = gemini_result.total_tokens

        # Store only if cache was not cleared while Gemini request was in flight
        with self._generation_lock:
            if self._clear_generation == generation_at_start:
                faiss_id = self.faiss_service.allocate_id()
                entry = CacheEntry(
                    entry_id=entry_id,
                    faiss_id=faiss_id,
                    original_query=query,
                    normalized_query=normalized,
                    response=gemini_result.text,
                    model_id=gemini_result.model_id,
                    namespace=target_namespace,
                    context=context,
                    context_hash=context_hash,
                    embedding=query_vector.tolist(),
                    embedding_provider=self.embedding_service.provider_name,
                    embedding_model=self.embedding_service.model_name,
                    embedding_dim=int(query_vector.shape[0]),
                    created_at=now.isoformat(),
                    expires_at=expires_at,
                    ttl_seconds=ttl_seconds,
                    hit_count=0,
                    metadata=metadata,
                )
                self.redis_service.save_entry(entry)
                try:
                    self.faiss_service.add(
                        entry.entry_id,
                        query_vector,
                        faiss_id=faiss_id,
                        embedding_provider=self.embedding_service.provider_name,
                        embedding_model=self.embedding_service.model_name,
                    )
                except Exception:
                    self.redis_service.delete_entry(entry.entry_id)
                    raise
                self._put_cached_query_vector(normalized, query_vector)

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        self.analytics_service.record_miss(
            latency_ms=latency_ms,
            gemini_called=True,
            cache_lookup_latency_ms=lookup_latency_ms,
        )

        return QueryOutcome(
            answer=gemini_result.text,
            cache_status="MISS",
            similarity_score=None,
            matched_query=None,
            response_latency_ms=latency_ms,
            cache_lookup_latency_ms=lookup_latency_ms,
            llm_model=gemini_result.model_id,
            estimated_tokens_saved=None,
            embedding_reused=embedding_reused,
            entry_id=entry_id,
            namespace=target_namespace,
            normalized_query=normalized,
        )

    def _is_compatible(
        self,
        entry: CacheEntry,
        target_model: str,
        target_namespace: str,
        target_context_hash: str,
    ) -> bool:
        return (
            entry.model_id == target_model
            and entry.namespace == target_namespace
            and entry.context_hash == target_context_hash
            and self.faiss_service.is_entry_compatible(entry)
        )

    def list_entries(self, namespace: str | None = None) -> list[tuple[CacheEntry, int | None]]:
        """List valid cached entries currently in Redis."""
        return self.redis_service.list_entries(namespace=namespace)

    def delete_entry(self, entry_id: str) -> None:
        """Delete a cache entry from Redis, FAISS, and exact query-vector cache."""
        existing = self.redis_service.get_entry(entry_id)
        deleted = self.redis_service.delete_entry(entry_id)
        self.faiss_service.remove_by_entry_id(entry_id)
        if existing is not None:
            self._evict_cached_query_vector(existing.normalized_query)
        if not deleted:
            raise CacheEntryNotFoundError(f"Cache entry '{entry_id}' was not found.")

    def clear_cache(self) -> tuple[int, int]:
        """Clear all cache entries from Redis, reset FAISS, and clear query-vector cache."""
        with self._generation_lock:
            self._clear_generation += 1
            cleared = self.redis_service.clear_entries()
            self.faiss_service.reset()
            self._clear_cached_query_vectors()
            return cleared, self.faiss_service.size

    def get_stats(self) -> tuple[AnalyticsSnapshot, int, int]:
        """Return analytics snapshot alongside current Redis and FAISS counts."""
        snapshot = self.analytics_service.snapshot()
        redis_count = self.redis_service.count_entries()
        faiss_count = self.faiss_service.size
        return snapshot, redis_count, faiss_count
