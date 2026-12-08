"""Deterministic tests covering core semantic cache behavior and lifecycle."""

from __future__ import annotations

import time

import fakeredis
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.cache import CacheEntry
from app.services.analytics_service import AnalyticsService
from app.services.embedding_service import EmbeddingService, GeminiEmbeddingProvider
from app.services.exceptions import EmbeddingServiceError, IncompatibleEmbeddingError
from app.services.faiss_service import FaissService
from app.services.redis_service import RedisService
from tests.conftest import DeterministicEmbeddingProvider, MockGeminiService


def test_health_endpoint_healthy(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["redis_connected"] is True
    assert body["default_model"] == "gemini-3.5-flash-lite"


def test_first_query_miss_calls_gemini_once_and_stores_entry(
    client: TestClient,
    mock_gemini: MockGeminiService,
    redis_service: RedisService,
) -> None:
    resp = client.post("/api/query", json={"query": "What is machine learning?"})
    assert resp.status_code == 200
    data = resp.json()

    assert data["cache_status"] == "MISS"
    assert data["similarity_score"] is None
    assert data["matched_query"] is None
    assert data["llm_model"] == "gemini-3.5-flash-lite"
    assert data["estimated_tokens_saved"] is None
    assert len(mock_gemini.calls) == 1

    # Stored in Redis & exposed via /api/cache/entries
    assert redis_service.count_entries() == 1
    entries_resp = client.get("/api/cache/entries")
    assert entries_resp.status_code == 200
    entries_data = entries_resp.json()
    assert entries_data["total"] == 1
    assert entries_data["entries"][0]["original_query"] == "What is machine learning?"
    assert entries_data["entries"][0]["normalized_query"] == "what is machine learning?"


def test_exact_repeat_query_produces_hit_without_calling_gemini(
    client: TestClient,
    mock_gemini: MockGeminiService,
) -> None:
    first = client.post("/api/query", json={"query": "What is machine learning?"}).json()
    second = client.post("/api/query", json={"query": "  what   is machine learning? "}).json()

    assert first["cache_status"] == "MISS"
    assert second["cache_status"] == "HIT"
    assert second["answer"] == first["answer"]
    assert second["matched_query"] == "What is machine learning?"
    assert second["similarity_score"] >= 0.999
    assert second["estimated_tokens_saved"] == 36
    assert len(mock_gemini.calls) == 1


def test_semantically_similar_query_produces_hit(
    client: TestClient,
    mock_gemini: MockGeminiService,
) -> None:
    first = client.post("/api/query", json={"query": "What is machine learning?"}).json()
    similar = client.post("/api/query", json={"query": "Can you explain machine learning?"}).json()

    assert first["cache_status"] == "MISS"
    assert similar["cache_status"] == "HIT"
    assert similar["answer"] == first["answer"]
    assert similar["matched_query"] == "What is machine learning?"
    assert similar["similarity_score"] >= 0.85
    assert len(mock_gemini.calls) == 1


def test_unrelated_query_produces_miss(
    client: TestClient,
    mock_gemini: MockGeminiService,
) -> None:
    first = client.post("/api/query", json={"query": "What is machine learning?"}).json()
    unrelated = client.post("/api/query", json={"query": "What is the capital of Japan?"}).json()

    assert first["cache_status"] == "MISS"
    assert unrelated["cache_status"] == "MISS"
    assert unrelated["similarity_score"] is None
    assert unrelated["matched_query"] is None
    assert len(mock_gemini.calls) == 2


def test_threshold_change_affects_hit_miss_decisions(
    client: TestClient,
    mock_gemini: MockGeminiService,
) -> None:
    client.post("/api/query", json={"query": "What is machine learning?"})
    assert len(mock_gemini.calls) == 1

    # Raise threshold to 0.999 so paraphrase is no longer a HIT
    update_resp = client.put("/api/cache/settings", json={"similarity_threshold": 0.999})
    assert update_resp.status_code == 200
    assert update_resp.json()["similarity_threshold"] == 0.999

    paraphrase = client.post(
        "/api/query",
        json={"query": "Can you explain machine learning?"},
    ).json()
    assert paraphrase["cache_status"] == "MISS"
    assert len(mock_gemini.calls) == 2

    # Lower threshold back to 0.80 -> exact/paraphrase hits
    client.put("/api/cache/settings", json={"similarity_threshold": 0.80})
    hit_again = client.post("/api/query", json={"query": "Please define machine learning"}).json()
    assert hit_again["cache_status"] == "HIT"
    assert len(mock_gemini.calls) == 2


def test_expired_redis_entries_are_not_returned_and_stale_faiss_id_cleaned(
    client: TestClient,
    mock_gemini: MockGeminiService,
) -> None:
    # Configure 1-second TTL
    settings_resp = client.put("/api/cache/settings", json={"ttl_seconds": 1})
    assert settings_resp.status_code == 200

    first = client.post("/api/query", json={"query": "What is Redis TTL?"}).json()
    assert first["cache_status"] == "MISS"
    assert len(mock_gemini.calls) == 1

    # Wait for TTL expiration in fakeredis
    time.sleep(1.2)

    second = client.post("/api/query", json={"query": "What is Redis TTL?"}).json()
    assert second["cache_status"] == "MISS"
    assert len(mock_gemini.calls) == 2


def test_delete_entry_prevents_subsequent_hits(
    client: TestClient,
    mock_gemini: MockGeminiService,
) -> None:
    first = client.post("/api/query", json={"query": "What is vector search?"}).json()
    entry_id = first["entry_id"]

    del_resp = client.delete(f"/api/cache/entries/{entry_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    # Deleting again returns 404
    missing_resp = client.delete(f"/api/cache/entries/{entry_id}")
    assert missing_resp.status_code == 404

    # Querying again must MISS and call Gemini
    second = client.post("/api/query", json={"query": "What is vector search?"}).json()
    assert second["cache_status"] == "MISS"
    assert len(mock_gemini.calls) == 2


def test_clear_cache_removes_all_reusable_entries(
    client: TestClient,
    mock_gemini: MockGeminiService,
) -> None:
    client.post("/api/query", json={"query": "What is machine learning?"})
    client.post("/api/query", json={"query": "What is the capital of Japan?"})
    assert len(mock_gemini.calls) == 2

    clear_resp = client.delete("/api/cache/clear")
    assert clear_resp.status_code == 200
    clear_data = clear_resp.json()
    assert clear_data["cleared_entries"] == 2
    assert clear_data["faiss_index_size"] == 0

    entries_resp = client.get("/api/cache/entries").json()
    assert entries_resp["total"] == 0

    replay = client.post("/api/query", json={"query": "What is machine learning?"}).json()
    assert replay["cache_status"] == "MISS"
    assert len(mock_gemini.calls) == 3


def test_cache_isolation_by_namespace_model_and_context(
    client: TestClient,
    mock_gemini: MockGeminiService,
) -> None:
    q1 = client.post(
        "/api/query",
        json={
            "query": "What is machine learning?",
            "namespace": "tenant-a",
            "model": "gemini-3.5-flash-lite",
            "context": {"audience": "beginner"},
        },
    ).json()
    assert q1["cache_status"] == "MISS"

    # Different namespace must MISS
    q_ns = client.post(
        "/api/query",
        json={
            "query": "What is machine learning?",
            "namespace": "tenant-b",
            "model": "gemini-3.5-flash-lite",
            "context": {"audience": "beginner"},
        },
    ).json()
    assert q_ns["cache_status"] == "MISS"

    # Different model must MISS
    q_model = client.post(
        "/api/query",
        json={
            "query": "What is machine learning?",
            "namespace": "tenant-a",
            "model": "gemini-2.5-pro",
            "context": {"audience": "beginner"},
        },
    ).json()
    assert q_model["cache_status"] == "MISS"

    # Different context must MISS
    q_ctx = client.post(
        "/api/query",
        json={
            "query": "What is machine learning?",
            "namespace": "tenant-a",
            "model": "gemini-3.5-flash-lite",
            "context": {"audience": "expert"},
        },
    ).json()
    assert q_ctx["cache_status"] == "MISS"

    # Matching namespace + model + context must HIT tenant-a's entry (not shadowed by tenant-b)
    q_hit = client.post(
        "/api/query",
        json={
            "query": "Can you explain machine learning?",
            "namespace": "tenant-a",
            "model": "gemini-3.5-flash-lite",
            "context": {"audience": "beginner"},
        },
    ).json()
    assert q_hit["cache_status"] == "HIT"
    assert q_hit["answer"] == q1["answer"]
    assert len(mock_gemini.calls) == 4


def test_faiss_index_rebuilds_from_redis_on_startup(
    test_settings: Settings,
    fake_redis_client: fakeredis.FakeRedis,
) -> None:
    # Populate Redis via first app instance
    redis_svc_1 = RedisService(key_prefix="cacheflow_test", client=fake_redis_client)
    embedder_1 = EmbeddingService(provider=DeterministicEmbeddingProvider(dimension=768))
    gemini_1 = MockGeminiService()
    app_1 = create_app(
        settings=test_settings,
        embedding_service=embedder_1,
        faiss_service=FaissService(
            dimension=768,
            embedding_provider=embedder_1.provider_name,
            embedding_model=embedder_1.model_name,
        ),
        redis_service=redis_svc_1,
        gemini_service=gemini_1,
        analytics_service=AnalyticsService(),
        warmup_embeddings=False,
    )
    with TestClient(app_1) as client_1:
        r1 = client_1.post("/api/query", json={"query": "What is semantic caching?"}).json()
        assert r1["cache_status"] == "MISS"
        assert len(gemini_1.calls) == 1

    # Simulate fresh process restart with empty FAISS index and same Redis backend
    redis_svc_2 = RedisService(key_prefix="cacheflow_test", client=fake_redis_client)
    fresh_faiss = FaissService(
        dimension=768,
        embedding_provider="deterministic",
        embedding_model="deterministic-test-768",
    )
    assert fresh_faiss.size == 0
    gemini_2 = MockGeminiService()

    app_2 = create_app(
        settings=test_settings,
        embedding_service=EmbeddingService(provider=DeterministicEmbeddingProvider(dimension=768)),
        faiss_service=fresh_faiss,
        redis_service=redis_svc_2,
        gemini_service=gemini_2,
        analytics_service=AnalyticsService(),
        warmup_embeddings=False,
    )
    with TestClient(app_2) as client_2:
        health = client_2.get("/health").json()
        assert health["faiss_index_size"] == 1

        r2 = client_2.post("/api/query", json={"query": "Can you explain semantic caching?"}).json()
        assert r2["cache_status"] == "HIT"
        assert r2["answer"] == r1["answer"]
        assert len(gemini_2.calls) == 0


def test_stats_and_settings_endpoints(
    client: TestClient,
) -> None:
    client.post("/api/query", json={"query": "What is machine learning?"})
    client.post("/api/query", json={"query": "Can you explain machine learning?"})
    client.post("/api/query", json={"query": "What is the capital of Japan?"})

    stats = client.get("/api/cache/stats").json()
    assert stats["total_queries"] == 3
    assert stats["cache_hits"] == 1
    assert stats["cache_misses"] == 2
    assert stats["gemini_api_calls"] == 2
    assert stats["current_cache_entries"] == 2
    assert stats["faiss_index_size"] == 2
    assert stats["estimated_llm_calls_avoided"] == 1
    assert stats["estimated_tokens_saved"] == 36
    assert "total_queries" in stats["measured_fields"]
    assert "estimated_llm_calls_avoided" in stats["estimated_fields"]

    settings = client.get("/api/cache/settings").json()
    assert settings["similarity_threshold"] == 0.85
    assert settings["ttl_seconds"] == 3600


def test_cors_allows_frontend_origin(client: TestClient) -> None:
    resp = client.options(
        "/api/query",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_production_cors_settings_exclude_localhost_and_parse_csv() -> None:
    prod_default = Settings(app_env="production")
    assert prod_default.effective_cors_origins == []

    prod_csv = Settings(
        app_env="production",
        cors_origins="https://cacheflow-ai.vercel.app/, https://preview.vercel.app",  # type: ignore[arg-type]
    )
    assert prod_csv.effective_cors_origins == [
        "https://cacheflow-ai.vercel.app",
        "https://preview.vercel.app",
    ]

    prod_frontend_url = Settings(
        app_env="production",
        frontend_url="https://cacheflow-ai.vercel.app/",
    )
    assert prod_frontend_url.effective_cors_origins == ["https://cacheflow-ai.vercel.app"]

    dev_default = Settings(app_env="development")
    assert "http://localhost:5173" in dev_default.effective_cors_origins


def test_redis_tls_detection_and_credential_redaction() -> None:
    from redis.exceptions import ConnectionError as RedisConnectionError

    from app.services.exceptions import RedisServiceError

    class FailingTlsStub:
        def ping(self) -> bool:
            raise RedisConnectionError(
                "Error connecting to rediss://default:super_secret_token@upstash.io:6379"
            )

    svc = RedisService(
        redis_url="rediss://default:super_secret_token@upstash.io:6379",
        client=FailingTlsStub(),  # type: ignore[arg-type]
    )
    assert svc.is_tls is True

    try:
        svc.ping()
        raise AssertionError("Expected RedisServiceError")
    except RedisServiceError as exc:
        assert "super_secret_token" not in str(exc)
        assert "[REDACTED]" in str(exc)


def test_gemini_embedding_provider_normalization_dimensions_and_errors() -> None:
    from types import SimpleNamespace

    import numpy as np

    raw_values = [3.0] + [4.0] + [0.0] * 766
    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **_kwargs: SimpleNamespace(
                embeddings=[SimpleNamespace(values=raw_values)]
            )
        )
    )
    provider = GeminiEmbeddingProvider(
        api_key="SECRET_EMB_KEY",
        model_name="gemini-embedding-001",
        dimension=768,
        client=fake_client,
    )
    vec = provider.encode("what is semantic caching?")
    assert vec.shape == (768,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5
    assert abs(float(vec[0]) - 0.6) < 1e-5
    assert abs(float(vec[1]) - 0.8) < 1e-5

    bad_dim_client = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **_kwargs: SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0] * 384)]
            )
        )
    )
    bad_dim_provider = GeminiEmbeddingProvider(
        api_key="SECRET_EMB_KEY",
        dimension=768,
        client=bad_dim_client,
    )
    try:
        bad_dim_provider.encode("test")
        raise AssertionError("Expected EmbeddingServiceError")
    except EmbeddingServiceError as exc:
        assert exc.category == "dimension_mismatch"

    def raise_auth(**_kwargs):
        err = RuntimeError("Invalid API key SECRET_EMB_KEY")
        err.code = 401
        err.status = "UNAUTHENTICATED"
        raise err

    err_client = SimpleNamespace(models=SimpleNamespace(embed_content=raise_auth))
    err_provider = GeminiEmbeddingProvider(
        api_key="SECRET_EMB_KEY",
        max_retries=2,
        retry_backoff_seconds=0.0,
        client=err_client,
    )
    try:
        err_provider.encode("test")
        raise AssertionError("Expected EmbeddingServiceError")
    except EmbeddingServiceError as exc:
        assert exc.category == "authentication"
        assert "SECRET_EMB_KEY" not in str(exc)
        assert "[REDACTED]" in str(exc)


def test_faiss_rejects_incompatible_embedding_models_and_dimensions(
    test_settings: Settings,
    fake_redis_client: fakeredis.FakeRedis,
) -> None:
    faiss_768 = FaissService(
        dimension=768,
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
    )
    try:
        faiss_768.add("bad-dim", [1.0] + [0.0] * 383)
        raise AssertionError("Expected IncompatibleEmbeddingError")
    except IncompatibleEmbeddingError:
        pass

    try:
        faiss_768.add(
            "bad-model",
            [1.0] + [0.0] * 767,
            embedding_provider="gemini",
            embedding_model="all-MiniLM-L6-v2",
        )
        raise AssertionError("Expected IncompatibleEmbeddingError")
    except IncompatibleEmbeddingError:
        pass

    redis_svc = RedisService(key_prefix="cacheflow_mig", client=fake_redis_client)
    redis_svc.set_index_metadata("sentence_transformers", "all-MiniLM-L6-v2", 384)
    redis_svc.save_entry(
        CacheEntry(
            entry_id="legacy-minilm-1",
            faiss_id=1,
            original_query="What is machine learning?",
            normalized_query="what is machine learning?",
            response="Legacy answer",
            model_id="gemini-3.5-flash-lite",
            namespace="default",
            context=None,
            context_hash="none",
            embedding=[1.0] + [0.0] * 383,
            embedding_provider="",
            embedding_model="all-MiniLM-L6-v2",
            embedding_dim=384,
            created_at="2026-12-08T00:00:00+00:00",
            expires_at=None,
            ttl_seconds=3600,
        )
    )

    embedder = EmbeddingService(
        provider=DeterministicEmbeddingProvider(dimension=768, model_name="gemini-embedding-001")
    )
    new_faiss = FaissService(
        dimension=768,
        embedding_provider="deterministic",
        embedding_model="gemini-embedding-001",
    )
    gemini_mock = MockGeminiService()
    app = create_app(
        settings=test_settings,
        embedding_service=embedder,
        faiss_service=new_faiss,
        redis_service=redis_svc,
        gemini_service=gemini_mock,
        analytics_service=AnalyticsService(),
        warmup_embeddings=False,
    )
    with TestClient(app) as test_client:
        health = test_client.get("/health").json()
        assert health["faiss_index_size"] == 0
        assert new_faiss.last_rebuild_skipped_count == 1

        r1 = test_client.post("/api/query", json={"query": "What is machine learning?"}).json()
        assert r1["cache_status"] == "MISS"
        assert len(gemini_mock.calls) == 1


def test_embedding_api_calls_separated_from_llm_calls_and_reused_on_exact_hit(
    client: TestClient,
    mock_gemini: MockGeminiService,
) -> None:
    r1 = client.post("/api/query", json={"query": "What is machine learning?"}).json()
    assert r1["cache_status"] == "MISS"
    assert r1["embedding_reused"] is False

    r2 = client.post("/api/query", json={"query": "  what   is machine learning? "}).json()
    assert r2["cache_status"] == "HIT"
    assert r2["embedding_reused"] is True

    r3 = client.post("/api/query", json={"query": "Can you explain machine learning?"}).json()
    assert r3["cache_status"] == "HIT"
    assert r3["embedding_reused"] is False

    stats = client.get("/api/cache/stats").json()
    assert stats["total_queries"] == 3
    assert stats["cache_hits"] == 2
    assert stats["cache_misses"] == 1
    assert stats["gemini_api_calls"] == 1
    assert stats["embedding_api_calls"] == 2
    assert len(mock_gemini.calls) == 1
