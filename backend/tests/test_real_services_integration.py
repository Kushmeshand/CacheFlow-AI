"""Real-service integration tests against live Docker/Upstash Redis and Gemini API.

Run explicitly with: pytest -m integration
Skipped cleanly when Redis or GEMINI_API_KEY is unavailable.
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
from app.services.embedding_service import build_embedding_service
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
_REDIS_URL = (
    os.getenv("REDIS_URL")
    or _ENV_VALUES.get("REDIS_URL")
    or _ENV_VALUES_PARENT.get("REDIS_URL")
    or "redis://localhost:6379/0"
)


def _is_redis_available() -> bool:
    try:
        client = redis.Redis.from_url(_REDIS_URL, socket_connect_timeout=2.0, socket_timeout=2.0)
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
            embedding=[1.0] + [0.0] * 767,
            embedding_provider="test",
            embedding_model="test-model",
            embedding_dim=768,
            created_at="2026-12-08T00:00:00+00:00",
            expires_at=None,
            ttl_seconds=1,
        )
        redis_svc.save_entry(short_entry)
        assert redis_svc.get_entry("short-ttl") is not None
        time.sleep(1.3)
        assert redis_svc.get_entry("short-ttl") is None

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
            embedding=[1.0] + [0.0] * 767,
            embedding_provider="test",
            embedding_model="test-model",
            embedding_dim=768,
            created_at="2026-12-08T00:00:00+00:00",
            expires_at=None,
            ttl_seconds=120,
        )
        redis_svc.save_entry(durable_entry)

        faiss_svc = FaissService(
            dimension=768,
            embedding_provider="test",
            embedding_model="test-model",
        )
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
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
        embedding_dimension=768,
        similarity_threshold=0.85,
        cache_ttl_seconds=120,
    )
    redis_svc = RedisService(redis_url=cfg.redis_url, key_prefix=prefix)
    embedder = build_embedding_service(cfg)
    embedder.warmup()
    faiss_svc = FaissService(
        dimension=embedder.dimension,
        embedding_provider=embedder.provider_name,
        embedding_model=embedder.model_name,
    )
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
        embedding_provider=embedder.provider_name,
        embedding_model=embedder.model_name,
        embedding_dimension=embedder.dimension,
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
        # 1. Initial MISS -> 1 embedding call + 1 LLM call
        r1 = cache_svc.process_query("What is machine learning?")
        assert r1.cache_status == "MISS"
        assert r1.answer

        # 2. Exact repeat -> HIT with 0 additional embedding or LLM calls
        r_exact = cache_svc.process_query("What is machine learning?")
        assert r_exact.cache_status == "HIT"
        assert r_exact.embedding_reused is True
        assert r_exact.answer == r1.answer

        # 3. Paraphrased semantic query -> HIT with 1 embedding call and 0 LLM calls
        r_para = cache_svc.process_query("Can you explain machine learning?")
        assert r_para.cache_status == "HIT"
        assert r_para.similarity_score is not None and r_para.similarity_score >= 0.85
        assert r_para.answer == r1.answer

        snap = analytics.snapshot()
        assert snap.gemini_api_calls == 1
        assert snap.embedding_api_calls == 2
        assert snap.cache_hits == 2
    finally:
        cache_svc.clear_cache()
