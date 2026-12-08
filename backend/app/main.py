"""FastAPI application factory and lifecycle management for CacheFlow AI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import RuntimeCacheSettings, Settings, get_settings
from app.services.analytics_service import AnalyticsService
from app.services.cache_service import CacheService
from app.services.embedding_service import EmbeddingService, build_embedding_service
from app.services.exceptions import RedisServiceError
from app.services.faiss_service import FaissService
from app.services.gemini_service import GeminiService
from app.services.redis_service import RedisService

logger = logging.getLogger(__name__)


def _configure_logging(log_level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def create_app(
    settings: Settings | None = None,
    embedding_service: EmbeddingService | None = None,
    faiss_service: FaissService | None = None,
    redis_service: RedisService | None = None,
    gemini_service: GeminiService | None = None,
    analytics_service: AnalyticsService | None = None,
    warmup_embeddings: bool = True,
) -> FastAPI:
    """Build and configure the CacheFlow AI FastAPI application."""
    cfg = settings or get_settings()
    _configure_logging(cfg.log_level)

    embedder = embedding_service or build_embedding_service(cfg)
    runtime_settings = RuntimeCacheSettings(
        similarity_threshold=cfg.similarity_threshold,
        ttl_seconds=cfg.cache_ttl_seconds,
        default_model=cfg.gemini_model,
        embedding_provider=embedder.provider_name,
        embedding_model=embedder.model_name,
        embedding_dimension=embedder.dimension,
        default_namespace=cfg.default_namespace,
    )
    faiss_svc = faiss_service or FaissService(
        dimension=embedder.dimension,
        embedding_provider=embedder.provider_name,
        embedding_model=embedder.model_name,
    )
    redis_svc = redis_service or RedisService(
        redis_url=cfg.redis_url,
        key_prefix=cfg.redis_key_prefix,
    )
    gemini_svc = gemini_service or GeminiService(
        api_key=cfg.gemini_api_key,
        default_model=cfg.gemini_model,
        timeout_seconds=cfg.gemini_timeout_seconds,
        max_retries=cfg.gemini_max_retries,
    )
    analytics_svc = analytics_service or AnalyticsService()

    cache_svc = CacheService(
        runtime_settings=runtime_settings,
        embedding_service=embedder,
        faiss_service=faiss_svc,
        redis_service=redis_svc,
        gemini_service=gemini_svc,
        analytics_service=analytics_svc,
        search_top_k=cfg.faiss_search_top_k,
        query_vector_cache_size=cfg.query_vector_cache_size,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if warmup_embeddings:
            embedder.warmup()
        try:
            rebuilt = cache_svc.initialize_from_redis()
            logger.info("Startup complete: rebuilt FAISS index with %d entries.", rebuilt)
        except RedisServiceError as exc:
            logger.warning(
                "Could not rebuild FAISS index from Redis on startup: %s",
                exc,
            )
        yield

    cors_origins = cfg.effective_cors_origins
    if cfg.is_production and not cors_origins:
        logger.warning(
            "Production mode active with no CORS_ORIGINS or FRONTEND_URL configured; "
            "cross-origin browser requests will be blocked."
        )

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description="Production-minded semantic caching backend for LLM applications.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = cfg
    app.state.runtime_settings = runtime_settings
    app.state.cache_service = cache_svc
    app.include_router(router)
    return app


app = create_app()
