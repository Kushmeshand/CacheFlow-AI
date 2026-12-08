"""Shared pytest fixtures using fakeredis, real FAISS, and deterministic test doubles."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Generator
from typing import Any

import fakeredis
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.cache import GeminiResult
from app.services.analytics_service import AnalyticsService
from app.services.embedding_service import EmbeddingService
from app.services.exceptions import GeminiServiceError
from app.services.faiss_service import FaissService
from app.services.gemini_service import GeminiService
from app.services.redis_service import RedisService

_STOPWORDS = {
    "what",
    "is",
    "can",
    "you",
    "explain",
    "the",
    "of",
    "a",
    "an",
    "in",
    "tell",
    "me",
    "about",
    "how",
    "does",
    "please",
    "define",
    "describe",
}


class DeterministicEmbeddingService(EmbeddingService):
    """Deterministic local 384-d normalized embedder for fast offline unit tests.

    Maps content tokens (ignoring common question phrasing words) into orthogonal
    dimensions with slight character n-gram mixing so paraphrases yield high
    cosine similarity (>0.88) while unrelated topics yield near-zero similarity.
    """

    def __init__(self, dimension: int = 384) -> None:
        super().__init__(model_name="deterministic-test-minilm-384")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def warmup(self) -> None:
        return None

    def encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dimension, dtype=np.float32)
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        content_tokens = [tok for tok in tokens if tok not in _STOPWORDS] or tokens

        for tok in content_tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx1 = int.from_bytes(digest[0:4], "big") % self._dimension
            idx2 = int.from_bytes(digest[4:8], "big") % self._dimension
            vec[idx1] += 2.0
            vec[idx2] += 0.5

        # Add weak phrasing signal so exact repeats score 1.0 and paraphrases score ~0.92
        for tok in tokens:
            if tok in _STOPWORDS:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(digest[8:12], "big") % self._dimension
                vec[idx] += 0.2

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        return np.ascontiguousarray(vec, dtype=np.float32)


class MockGeminiService(GeminiService):
    """Controllable mock Gemini service recording call counts and raising configured errors."""

    def __init__(
        self,
        default_model: str = "gemini-3.5-flash-lite",
        include_token_usage: bool = True,
    ) -> None:
        super().__init__(api_key="test-mock-key", default_model=default_model)
        self.calls: list[dict[str, Any]] = []
        self.error_to_raise: Exception | None = None
        self.include_token_usage = include_token_usage

    def generate(
        self,
        prompt: str,
        model: str | None = None,
        context: dict[str, str] | None = None,
    ) -> GeminiResult:
        self.calls.append({"prompt": prompt, "model": model, "context": context})
        if self.error_to_raise is not None:
            raise GeminiServiceError(str(self.error_to_raise))

        target_model = model or self.default_model
        answer = f"Answer for '{prompt}' (model={target_model})"
        return GeminiResult(
            text=answer,
            model_id=target_model,
            prompt_tokens=12 if self.include_token_usage else None,
            completion_tokens=24 if self.include_token_usage else None,
            total_tokens=36 if self.include_token_usage else None,
        )


@pytest.fixture()
def fake_redis_client() -> fakeredis.FakeRedis:
    server = fakeredis.FakeServer()
    return fakeredis.FakeRedis(server=server, decode_responses=True)


@pytest.fixture()
def redis_service(fake_redis_client: fakeredis.FakeRedis) -> RedisService:
    return RedisService(key_prefix="cacheflow_test", client=fake_redis_client)


@pytest.fixture()
def embedding_service() -> DeterministicEmbeddingService:
    return DeterministicEmbeddingService(dimension=384)


@pytest.fixture()
def faiss_service() -> FaissService:
    return FaissService(dimension=384)


@pytest.fixture()
def mock_gemini() -> MockGeminiService:
    return MockGeminiService()


@pytest.fixture()
def analytics_service() -> AnalyticsService:
    return AnalyticsService()


@pytest.fixture()
def test_settings() -> Settings:
    return Settings(
        app_name="CacheFlow AI Test",
        gemini_api_key="test-mock-key",
        gemini_model="gemini-3.5-flash-lite",
        embedding_model="all-MiniLM-L6-v2",
        similarity_threshold=0.85,
        cache_ttl_seconds=3600,
        redis_key_prefix="cacheflow_test",
    )


@pytest.fixture()
def client(
    test_settings: Settings,
    embedding_service: DeterministicEmbeddingService,
    faiss_service: FaissService,
    redis_service: RedisService,
    mock_gemini: MockGeminiService,
    analytics_service: AnalyticsService,
) -> Generator[TestClient, None, None]:
    app = create_app(
        settings=test_settings,
        embedding_service=embedding_service,
        faiss_service=faiss_service,
        redis_service=redis_service,
        gemini_service=mock_gemini,
        analytics_service=analytics_service,
        warmup_embeddings=False,
    )
    with TestClient(app) as test_client:
        yield test_client
