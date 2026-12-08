"""Real-service integration tests against live Docker Redis and Gemini API.

Run explicitly with: pytest -m integration
Skipped cleanly when local Redis (localhost:6379) or GEMINI_API_KEY is unavailable.
"""

from __future__ import annotations

import os
import time
import uuid

import pytest
import redis
from dotenv import dotenv_values

from app.config import RuntimeCacheSettings, Settings
from app.models.cache import CacheEntry
from app.services.analytics_service import AnalyticsService
from app.services.cache_service import CacheService
from app.services.embedding_service import EmbeddingService
from app.services.exceptions import RedisServiceError
from app.services.faiss_service import FaissService
from app.services.gemini_service import GeminiService
from app.services.redis_service import RedisService

_ENV_VALUES = dotenv_values(".env") if os.path.exists(".env") else {}
_ENV_VALUES_PARENT = dotenv_values("../.env") if os.path.exists("../.env") else {}
_API_KEY = (
    os.getenv("GEMINI_API_KEY")
    or _ENV_VALUES.get("GEMINI_API_KEY")
    or _ENV_VALUES_PARENT.get("GEMINI_API_KEY")
    or ""
).strip()
_REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")


def _is_redis_available() -> bool:
    try:
        client = redis.Redis.from_url(_REDIS_URL, socket_connect_timeout=1.5, socket_timeout=1.5)
        return bool(client.ping())
    except Exception:
        return False


def _has_real_gemini_key() -> bool:
    return bool(_API_KEY) and _API_KEY.lower() not in {
        "your_gemini_api_key_here",
        "changeme",
        "replace_me",
    }


@pytest.mark.integration
@pytest.mark.skipif(not _is_redis_available(), reason="Live Redis server not reachable.")
def test_real_redis_persistence_ttl_and_faiss_rebuild() -> None:
    prefix = f"cacheflow_int_{uuid.uuid4().hex[:8]}"
    redis_svc = RedisService(redis_url=_REDIS_URL, key_prefix=prefix)
    try:
        assert redis_svc.ping() is True

        # Store short-TTL entry and confirm automatic expiration
        short_entry = CacheEntry(
            entry_id="short-ttl",
            faiss_id=1,
            original_query="Short TTL test",
            normalized_query="short ttl test",
            response="ephemeral",
            model_id="gemini-3.5-flash-lite",
            namespace="int",
            context=None,
            context_hash="none",
            embedding=[1.0] + [0.0] * 383,
            embedding_model="test",
            embedding_dim=384,
            created_at="2026-12-08T00:00:00+00:00",
            expires_at=None,
            ttl_seconds=1,
        )
        redis_svc.save_entry(short_entry)
        assert redis_svc.get_entry("short-ttl") is not None
        time.sleep(1.3)
        assert redis_svc.get_entry("short-ttl") is None

        # Store persistent entry and verify FAISS rebuild
        durable_entry = CacheEntry(
            entry_id="durable-1",
            faiss_id=10,
            original_query="What is semantic caching?",
            normalized_query="what is semantic caching?",
            response="Semantic caching matches intent via embeddings.",
            model_id="gemini-3.5-flash-lite",
            namespace="int",
            context=None,
            context_hash="none",
            embedding=[1.0] + [0.0] * 383,
            embedding_model="test",
            embedding_dim=384,
            created_at="2026-12-08T00:00:00+00:00",
            expires_at=None,
            ttl_seconds=120,
        )
        redis_svc.save_entry(durable_entry)

        faiss_svc = FaissService(dimension=384)
        rebuilt = faiss_svc.rebuild([entry for entry, _ in redis_svc.list_entries()])
        assert rebuilt == 1
        assert faiss_svc.size == 1
    finally:
        try:
            redis_svc.clear_entries()
        except RedisServiceError:
            pass


@pytest.mark.integration
@pytest.mark.skipif(
    not (_is_redis_available() and _has_real_gemini_key()),
    reason="Requires both live Redis and configured GEMINI_API_KEY.",
)
def test_real_redis_and_gemini_semantic_hit_miss_roundtrip() -> None:
    prefix = f"cacheflow_e2e_{uuid.uuid4().hex[:8]}"
    cfg = Settings(
        gemini_api_key=_API_KEY,
        redis_url=_REDIS_URL,
        redis_key_prefix=prefix,
        similarity_threshold=0.85,
        cache_ttl_seconds=120,
    )
    redis_svc = RedisService(redis_url=cfg.redis_url, key_prefix=prefix)
    embedder = EmbeddingService(model_name=cfg.embedding_model)
    embedder.warmup()
    faiss_svc = FaissService(dimension=embedder.dimension)
    gemini_svc = GeminiService(
        api_key=cfg.gemini_api_key,
        default_model=cfg.gemini_model,
        timeout_seconds=cfg.gemini_timeout_seconds,
        max_retries=cfg.gemini_max_retries,
    )
    analytics = AnalyticsService()
    runtime_settings = RuntimeCacheSettings(
        similarity_threshold=0.85,
        ttl_seconds=120,
        default_model=cfg.gemini_model,
        embedding_model=cfg.embedding_model,
        default_namespace="default",
    )
    cache_svc = CacheService(
        runtime_settings=runtime_settings,
        embedding_service=embedder,
        faiss_service=faiss_svc,
        redis_service=redis_svc,
        gemini_service=gemini_svc,
        analytics_service=analytics,
    )

    try:
        r1 = cache_svc.process_query("What is supervised machine learning?")
        assert r1.cache_status == "MISS"
        assert r1.answer

        r2 = cache_svc.process_query("Tell me what supervised machine learning is")
        assert r2.cache_status == "HIT"
        assert r2.similarity_score is not None and r2.similarity_score >= 0.85
        assert r2.answer == r1.answer

        snap = analytics.snapshot()
        assert snap.gemini_api_calls == 1
        assert snap.cache_hits == 1
    finally:
        cache_svc.clear_cache()
