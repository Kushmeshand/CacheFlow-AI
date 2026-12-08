"""Thread-safe analytics tracker separating measured metrics from estimates."""

from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass(slots=True)
class AnalyticsSnapshot:
    """Point-in-time snapshot of measured and estimated cache metrics."""

    total_queries: int
    cache_hits: int
    cache_misses: int
    cache_hit_rate: float
    gemini_api_calls: int
    embedding_api_calls: int
    avg_hit_latency_ms: float
    avg_miss_latency_ms: float
    avg_cache_lookup_latency_ms: float
    estimated_llm_calls_avoided: int
    estimated_tokens_saved: int | None


class AnalyticsService:
    """Tracks measured request/latency counters and grounded savings estimates."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total_queries: int = 0
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        self._gemini_api_calls: int = 0
        self._embedding_api_calls: int = 0
        self._hit_latency_sum_ms: float = 0.0
        self._miss_latency_sum_ms: float = 0.0
        self._cache_lookup_latency_sum_ms: float = 0.0
        self._cache_lookup_count: int = 0
        self._estimated_tokens_saved_sum: int = 0
        self._has_token_estimate: bool = False

    def record_embedding_call(self, count: int = 1) -> None:
        """Record an upstream embedding API call."""
        with self._lock:
            self._embedding_api_calls += max(0, count)

    def record_hit(
        self,
        latency_ms: float,
        estimated_tokens_saved: int | None = None,
        cache_lookup_latency_ms: float | None = None,
    ) -> None:
        """Record a measured cache HIT."""
        with self._lock:
            self._total_queries += 1
            self._cache_hits += 1
            self._hit_latency_sum_ms += latency_ms
            lookup_ms = (
                cache_lookup_latency_ms if cache_lookup_latency_ms is not None else latency_ms
            )
            self._cache_lookup_latency_sum_ms += lookup_ms
            self._cache_lookup_count += 1
            if estimated_tokens_saved is not None and estimated_tokens_saved > 0:
                self._estimated_tokens_saved_sum += estimated_tokens_saved
                self._has_token_estimate = True

    def record_miss(
        self,
        latency_ms: float,
        gemini_called: bool = True,
        cache_lookup_latency_ms: float | None = None,
    ) -> None:
        """Record a measured cache MISS."""
        with self._lock:
            self._total_queries += 1
            self._cache_misses += 1
            self._miss_latency_sum_ms += latency_ms
            if cache_lookup_latency_ms is not None:
                self._cache_lookup_latency_sum_ms += cache_lookup_latency_ms
                self._cache_lookup_count += 1
            if gemini_called:
                self._gemini_api_calls += 1

    def snapshot(self) -> AnalyticsSnapshot:
        """Return a consistent snapshot of all counters."""
        with self._lock:
            hit_rate = (
                round(self._cache_hits / self._total_queries, 4) if self._total_queries > 0 else 0.0
            )
            avg_hit = (
                round(self._hit_latency_sum_ms / self._cache_hits, 3)
                if self._cache_hits > 0
                else 0.0
            )
            avg_miss = (
                round(self._miss_latency_sum_ms / self._cache_misses, 3)
                if self._cache_misses > 0
                else 0.0
            )
            avg_lookup = (
                round(self._cache_lookup_latency_sum_ms / self._cache_lookup_count, 3)
                if self._cache_lookup_count > 0
                else 0.0
            )
            return AnalyticsSnapshot(
                total_queries=self._total_queries,
                cache_hits=self._cache_hits,
                cache_misses=self._cache_misses,
                cache_hit_rate=hit_rate,
                gemini_api_calls=self._gemini_api_calls,
                embedding_api_calls=self._embedding_api_calls,
                avg_hit_latency_ms=avg_hit,
                avg_miss_latency_ms=avg_miss,
                avg_cache_lookup_latency_ms=avg_lookup,
                estimated_llm_calls_avoided=self._cache_hits,
                estimated_tokens_saved=(
                    self._estimated_tokens_saved_sum if self._has_token_estimate else None
                ),
            )

    def reset(self) -> None:
        """Reset all counters (useful in tests)."""
        with self._lock:
            self._total_queries = 0
            self._cache_hits = 0
            self._cache_misses = 0
            self._gemini_api_calls = 0
            self._embedding_api_calls = 0
            self._hit_latency_sum_ms = 0.0
            self._miss_latency_sum_ms = 0.0
            self._cache_lookup_latency_sum_ms = 0.0
            self._cache_lookup_count = 0
            self._estimated_tokens_saved_sum = 0
            self._has_token_estimate = False
