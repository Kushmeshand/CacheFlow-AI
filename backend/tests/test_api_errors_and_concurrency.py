"""Tests for error handling (Gemini/Redis failures) and concurrent cache safety."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.config import Settings
from app.main import create_app
from app.services.analytics_service import AnalyticsService
from app.services.embedding_service import EmbeddingService
from app.services.exceptions import GeminiServiceError
from app.services.faiss_service import FaissService
from app.services.gemini_service import GeminiService
from app.services.redis_service import RedisService
from tests.conftest import DeterministicEmbeddingProvider, MockGeminiService


class BrokenRedisClient:
    """Stub Redis client simulating Redis outages."""

    def ping(self) -> bool:
        raise RedisConnectionError("Simulated Redis connection refused")

    def get(self, _key: str) -> None:
        raise RedisConnectionError("Simulated Redis connection refused")

    def set(self, *_args, **_kwargs) -> None:
        raise RedisConnectionError("Simulated Redis connection refused")

    def delete(self, *_keys: str) -> int:
        raise RedisConnectionError("Simulated Redis connection refused")

    def scan_iter(self, **_kwargs):
        raise RedisConnectionError("Simulated Redis connection refused")

    def pipeline(self):
        raise RedisConnectionError("Simulated Redis connection refused")


def test_gemini_api_error_returns_502_and_does_not_cache(
    client: TestClient,
    mock_gemini: MockGeminiService,
    redis_service: RedisService,
) -> None:
    mock_gemini.error_to_raise = RuntimeError("Upstream 429 quota exceeded")

    resp = client.post("/api/query", json={"query": "Explain neural networks"})
    assert resp.status_code == 502
    assert "Gemini LLM generation failed" in resp.json()["detail"]
    assert redis_service.count_entries() == 0

    stats = client.get("/api/cache/stats").json()
    assert stats["total_queries"] == 0
    assert stats["cache_hits"] == 0


def test_redis_connection_errors_handled_gracefully(test_settings: Settings) -> None:
    broken_redis = RedisService(key_prefix="broken", client=BrokenRedisClient())  # type: ignore[arg-type]
    app = create_app(
        settings=test_settings,
        embedding_service=EmbeddingService(provider=DeterministicEmbeddingProvider(dimension=768)),
        faiss_service=FaissService(
            dimension=768,
            embedding_provider="deterministic",
            embedding_model="deterministic-test-768",
        ),
        redis_service=broken_redis,
        gemini_service=MockGeminiService(),
        analytics_service=AnalyticsService(),
        warmup_embeddings=False,
    )

    with TestClient(app) as broken_client:
        health = broken_client.get("/health")
        assert health.status_code == 503
        assert health.json()["status"] == "unhealthy"
        assert health.json()["redis_connected"] is False

        query_resp = broken_client.post("/api/query", json={"query": "Hello"})
        assert query_resp.status_code == 503

        entries_resp = broken_client.get("/api/cache/entries")
        assert entries_resp.status_code == 503

        stats_resp = broken_client.get("/api/cache/stats")
        assert stats_resp.status_code == 503

        clear_resp = broken_client.delete("/api/cache/clear")
        assert clear_resp.status_code == 503

        del_resp = broken_client.delete("/api/cache/entries/nonexistent")
        assert del_resp.status_code == 503


def test_concurrent_requests_do_not_corrupt_cache_state(
    client: TestClient,
) -> None:
    # Seed one entry first
    seed = client.post("/api/query", json={"query": "What is distributed consensus?"})
    assert seed.status_code == 200

    queries = [
        "What is distributed consensus?",
        "Explain distributed consensus",
        "What is Python asyncio?",
        "What is Docker Compose?",
        "What is distributed consensus?",
        "What is FAISS indexing?",
        "Explain Docker Compose",
        "What is Redis persistence?",
        "What is distributed consensus?",
        "What is FastAPI?",
        "What is Python asyncio?",
        "What is Redis persistence?",
    ]

    def send_query(q: str) -> int:
        r = client.post("/api/query", json={"query": q})
        return r.status_code

    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = list(pool.map(send_query, queries))

    assert all(code == 200 for code in statuses)

    stats = client.get("/api/cache/stats").json()
    assert stats["total_queries"] == len(queries) + 1
    assert stats["cache_hits"] + stats["cache_misses"] == stats["total_queries"]
    assert stats["current_cache_entries"] == stats["faiss_index_size"]
    assert stats["current_cache_entries"] >= 1


def test_gemini_error_classification_redaction_and_retry() -> None:
    class FlakyRateLimitModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                err = RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded for key SECRET_KEY_123")
                err.code = 429
                err.status = "RESOURCE_EXHAUSTED"
                raise err
            return SimpleNamespace(text="Recovered after retry", usage_metadata=None)

    flaky_client = SimpleNamespace(models=FlakyRateLimitModels())
    svc = GeminiService(
        api_key="SECRET_KEY_123",
        default_model="gemini-3.5-flash-lite",
        max_retries=1,
        retry_backoff_seconds=0.0,
        client=flaky_client,
    )
    res = svc.generate("hello")
    assert res.text == "Recovered after retry"
    assert flaky_client.models.calls == 2

    # Authentication failure is not retried and redacts API key
    class AuthFailModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **_kwargs):
            self.calls += 1
            err = RuntimeError("API key not valid: SECRET_KEY_123")
            err.code = 401
            err.status = "UNAUTHENTICATED"
            raise err

    auth_client = SimpleNamespace(models=AuthFailModels())
    auth_svc = GeminiService(
        api_key="SECRET_KEY_123",
        max_retries=2,
        retry_backoff_seconds=0.0,
        client=auth_client,
    )
    try:
        auth_svc.generate("hello")
        raise AssertionError("Expected GeminiServiceError")
    except GeminiServiceError as exc:
        assert exc.category == "authentication"
        assert "SECRET_KEY_123" not in str(exc)
        assert "[REDACTED]" in str(exc)
        assert auth_client.models.calls == 1

    # Timeout failure maps to 504 timeout category
    timeout_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **_kwargs: (_ for _ in ()).throw(httpx.ReadTimeout("timed out"))
        )
    )
    timeout_svc = GeminiService(
        api_key="SECRET_KEY_123",
        max_retries=0,
        retry_backoff_seconds=0.0,
        client=timeout_client,
    )
    try:
        timeout_svc.generate("hello")
        raise AssertionError("Expected GeminiServiceError")
    except GeminiServiceError as exc:
        assert exc.category == "timeout"
        assert exc.http_status == 504


def test_gemini_503_retries_bounded_and_does_not_corrupt_cache(
    test_settings: Settings,
    embedding_service: EmbeddingService,
    faiss_service: FaissService,
    redis_service: RedisService,
    analytics_service: AnalyticsService,
) -> None:
    class Always503Models:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **_kwargs):
            self.calls += 1
            err = RuntimeError("This model is currently experiencing high demand for SECRET_503.")
            err.code = 503
            err.status = "UNAVAILABLE"
            raise err

    models_stub = Always503Models()
    gemini_svc = GeminiService(
        api_key="SECRET_503",
        default_model="gemini-3.5-flash-lite",
        max_retries=2,
        retry_backoff_seconds=0.0,
        client=SimpleNamespace(models=models_stub),
    )
    app = create_app(
        settings=test_settings,
        embedding_service=embedding_service,
        faiss_service=faiss_service,
        redis_service=redis_service,
        gemini_service=gemini_svc,
        analytics_service=analytics_service,
        warmup_embeddings=False,
    )

    with TestClient(app) as test_client:
        resp = test_client.post("/api/query", json={"query": "What is machine learning?"})
        assert resp.status_code == 503
        detail = resp.json()["detail"]
        assert "upstream_unavailable" in detail
        assert "temporarily unavailable (503)" in detail
        assert "SECRET_503" not in detail
        assert models_stub.calls == 3  # 1 initial attempt + 2 bounded retries
        assert redis_service.count_entries() == 0
        assert faiss_service.size == 0
