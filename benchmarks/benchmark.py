"""Reproducible latency and cache-hit benchmark for CacheFlow AI.

Compares:
1. Direct Gemini API calls without caching
2. Semantic cache MISS path (normalize -> embed -> FAISS -> Redis -> Gemini -> store)
3. Semantic cache HIT path (normalize -> embed -> FAISS -> Redis)

Separates local embedding, FAISS, and Redis overhead from network/LLM latency.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

# Ensure backend package is importable when run from repo root or benchmarks/
_REPO_ROOT = Path(__file__).resolve().parent.parent
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.config import RuntimeCacheSettings, Settings  # noqa: E402
from app.models.cache import CacheEntry  # noqa: E402
from app.services.analytics_service import AnalyticsService  # noqa: E402
from app.services.cache_service import CacheService  # noqa: E402
from app.services.embedding_service import build_embedding_service  # noqa: E402
from app.services.faiss_service import FaissService  # noqa: E402
from app.services.gemini_service import GeminiService  # noqa: E402
from app.services.redis_service import RedisService  # noqa: E402
from app.utils.text import compute_context_hash, normalize_query  # noqa: E402

_BENCHMARK_TOPICS = [
    ("What is supervised machine learning?", "Tell me what supervised machine learning is"),
    ("What is gradient descent optimization?", "Tell me what gradient descent optimization is"),
    ("What is a convolutional neural network?", "Tell me what a convolutional neural network is"),
    (
        "What is cosine similarity in vector search?",
        "Tell me what cosine similarity in vector search is",
    ),
    ("What is Redis in-memory caching?", "Tell me what Redis in-memory caching is"),
    ("What is FAISS vector indexing?", "Tell me what FAISS vector indexing is"),
    ("What is transformer self-attention?", "Tell me what transformer self-attention is"),
    ("What is retrieval augmented generation?", "Tell me what retrieval augmented generation is"),
    (
        "What is overfitting in predictive models?",
        "Tell me what overfitting in predictive models is",
    ),
    ("What is dimensionality reduction in PCA?", "Tell me what dimensionality reduction in PCA is"),
    (
        "What is backpropagation in neural networks?",
        "Tell me what backpropagation in neural networks is",
    ),
    (
        "What is precision and recall in classification?",
        "Tell me what precision and recall in classification is",
    ),
    ("What is a hash table data structure?", "Tell me what a hash table data structure is"),
    ("What is database connection pooling?", "Tell me what database connection pooling is"),
    ("What is REST API rate limiting?", "Tell me what REST API rate limiting is"),
    ("What is Docker containerization?", "Tell me what Docker containerization is"),
    ("What is HTTP CORS middleware?", "Tell me what HTTP CORS middleware is"),
    ("What is semantic text embedding?", "Tell me what semantic text embedding is"),
    ("What is time-to-live cache expiration?", "Tell me what time-to-live cache expiration is"),
    ("What is asynchronous I/O in Python?", "Tell me what asynchronous I/O in Python is"),
]


def _summarize(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"sample_count": 0}
    sorted_vals = sorted(values)
    p95 = float(np.percentile(sorted_vals, 95)) if len(sorted_vals) >= 2 else sorted_vals[-1]
    return {
        "sample_count": len(sorted_vals),
        "avg_ms": round(statistics.mean(sorted_vals), 3),
        "median_ms": round(statistics.median(sorted_vals), 3),
        "p95_ms": round(p95, 3),
        "p95_reliable": len(sorted_vals) >= 20,
        "min_ms": round(min(sorted_vals), 3),
        "max_ms": round(max(sorted_vals), 3),
    }


def _build_queries(count: int) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for i in range(count):
        base_q, para_q = _BENCHMARK_TOPICS[i % len(_BENCHMARK_TOPICS)]
        if i >= len(_BENCHMARK_TOPICS):
            suffix = f" (topic variation {i // len(_BENCHMARK_TOPICS)})"
            pairs.append((f"{base_q}{suffix}", f"{para_q}{suffix}"))
        else:
            pairs.append((base_q, para_q))
    return pairs


def run_benchmark(
    samples: int,
    warmup: int,
    threshold: float,
    output_path: Path,
    pause_seconds: float,
) -> dict[str, Any]:
    env_file = _REPO_ROOT / ".env"
    cfg = Settings(
        _env_file=str(env_file) if env_file.exists() else None,
        similarity_threshold=threshold,
        redis_key_prefix="cacheflow_bench",
    )

    redis_svc = RedisService(redis_url=cfg.redis_url, key_prefix=cfg.redis_key_prefix)
    redis_svc.ping()
    redis_info = redis_svc._client.info("server")

    gemini_svc = GeminiService(
        api_key=cfg.gemini_api_key,
        default_model=cfg.gemini_model,
        timeout_seconds=cfg.gemini_timeout_seconds,
        max_retries=cfg.gemini_max_retries,
    )
    if not gemini_svc.is_configured():
        raise RuntimeError(
            "GEMINI_API_KEY must be configured in .env to run real-service benchmarks."
        )

    embedder = build_embedding_service(cfg)
    embedder.warmup()
    faiss_svc = FaissService(
        dimension=embedder.dimension,
        embedding_provider=embedder.provider_name,
        embedding_model=embedder.model_name,
    )
    analytics = AnalyticsService()
    runtime_settings = RuntimeCacheSettings(
        similarity_threshold=threshold,
        ttl_seconds=3600,
        default_model=cfg.gemini_model,
        embedding_provider=embedder.provider_name,
        embedding_model=embedder.model_name,
        embedding_dimension=embedder.dimension,
        default_namespace="benchmark",
    )
    cache_svc = CacheService(
        runtime_settings=runtime_settings,
        embedding_service=embedder,
        faiss_service=faiss_svc,
        redis_service=redis_svc,
        gemini_service=gemini_svc,
        analytics_service=analytics,
    )

    # Start from a clean isolated benchmark namespace/prefix
    cache_svc.clear_cache()

    try:
        # Warm-up iterations (excluded from reported metrics)
        for i in range(warmup):
            warm_q = f"Warmup question {i}: define caching in one sentence."
            _ = embedder.encode(normalize_query(warm_q))
            _ = gemini_svc.generate(warm_q)
            if pause_seconds > 0:
                time.sleep(pause_seconds)

        # 1. Direct Gemini without cache
        direct_total_ms: list[float] = []
        direct_pairs = _build_queries(samples)
        for idx, (query, _) in enumerate(direct_pairs):
            prompt = f"Answer in one concise sentence: {query}"
            t0 = time.perf_counter()
            gemini_svc.generate(prompt)
            direct_total_ms.append((time.perf_counter() - t0) * 1000.0)
            if pause_seconds > 0 and idx < samples - 1:
                time.sleep(pause_seconds)

        # 2. Semantic Cache MISS (instrumented per stage + real Redis/FAISS/Gemini)
        miss_total_ms: list[float] = []
        miss_embed_ms: list[float] = []
        miss_faiss_lookup_ms: list[float] = []
        miss_llm_ms: list[float] = []
        miss_store_ms: list[float] = []

        cache_pairs = _build_queries(samples)
        gemini_calls_during_cache_phase = 0

        for idx, (base_q, _) in enumerate(cache_pairs):
            prompt = f"Answer in one concise sentence: {base_q}"
            t_start = time.perf_counter()

            normalized = normalize_query(prompt)
            ctx_hash = compute_context_hash(None)

            t_emb0 = time.perf_counter()
            vec = embedder.encode(normalized)
            miss_embed_ms.append((time.perf_counter() - t_emb0) * 1000.0)

            t_faiss0 = time.perf_counter()
            candidates = faiss_svc.search(vec, top_k=cfg.faiss_search_top_k)
            miss_faiss_lookup_ms.append((time.perf_counter() - t_faiss0) * 1000.0)

            # Confirm MISS
            matched = False
            for c in candidates:
                if c.similarity_score < threshold:
                    break
                if c.entry_id and redis_svc.get_entry(c.entry_id) is not None:
                    matched = True
                    break
            assert not matched, f"Unexpected cache hit during MISS phase for: {prompt}"

            t_llm0 = time.perf_counter()
            gem_res = gemini_svc.generate(prompt, model=cfg.gemini_model)
            miss_llm_ms.append((time.perf_counter() - t_llm0) * 1000.0)
            gemini_calls_during_cache_phase += 1

            t_store0 = time.perf_counter()
            entry_id = uuid.uuid4().hex
            faiss_id = faiss_svc.allocate_id()
            now = datetime.now(UTC)
            metadata: dict[str, Any] = {}
            if gem_res.total_tokens is not None:
                metadata["total_tokens"] = gem_res.total_tokens
            if gem_res.prompt_tokens is not None:
                metadata["prompt_tokens"] = gem_res.prompt_tokens
            if gem_res.completion_tokens is not None:
                metadata["completion_tokens"] = gem_res.completion_tokens

            entry = CacheEntry(
                entry_id=entry_id,
                faiss_id=faiss_id,
                original_query=prompt,
                normalized_query=normalized,
                response=gem_res.text,
                model_id=gem_res.model_id,
                namespace="benchmark",
                context=None,
                context_hash=ctx_hash,
                embedding=vec.tolist(),
                embedding_provider=embedder.provider_name,
                embedding_model=embedder.model_name,
                embedding_dim=int(vec.shape[0]),
                created_at=now.isoformat(),
                expires_at=None,
                ttl_seconds=3600,
                hit_count=0,
                metadata=metadata,
            )
            redis_svc.save_entry(entry)
            faiss_svc.add(entry_id, vec, faiss_id=faiss_id)
            miss_store_ms.append((time.perf_counter() - t_store0) * 1000.0)

            total_ms = (time.perf_counter() - t_start) * 1000.0
            miss_total_ms.append(total_ms)
            analytics.record_miss(total_ms, gemini_called=True)

            if pause_seconds > 0 and idx < samples - 1:
                time.sleep(pause_seconds)

        # 3. Semantic Cache HIT (instrumented per stage using paraphrased queries)
        hit_total_ms: list[float] = []
        hit_embed_ms: list[float] = []
        hit_faiss_lookup_ms: list[float] = []
        hit_redis_lookup_ms: list[float] = []
        hit_similarities: list[float] = []
        tokens_saved_samples: list[int] = []
        hit_count = 0
        unexpected_misses = 0

        for _, para_q in cache_pairs:
            prompt = f"Answer in one concise sentence: {para_q}"
            t_start = time.perf_counter()

            normalized = normalize_query(prompt)
            t_emb0 = time.perf_counter()
            vec = embedder.encode(normalized)
            hit_embed_ms.append((time.perf_counter() - t_emb0) * 1000.0)

            t_faiss0 = time.perf_counter()
            candidates = faiss_svc.search(vec, top_k=cfg.faiss_search_top_k)
            hit_faiss_lookup_ms.append((time.perf_counter() - t_faiss0) * 1000.0)

            t_redis0 = time.perf_counter()
            matched_entry: CacheEntry | None = None
            matched_score: float | None = None
            for c in candidates:
                if c.similarity_score < threshold:
                    break
                if c.entry_id is None:
                    continue
                candidate_entry = redis_svc.get_entry(c.entry_id)
                if candidate_entry is not None and candidate_entry.namespace == "benchmark":
                    matched_entry = candidate_entry
                    matched_score = c.similarity_score
                    redis_svc.increment_hit_count(candidate_entry.entry_id)
                    break
            hit_redis_lookup_ms.append((time.perf_counter() - t_redis0) * 1000.0)

            total_ms = (time.perf_counter() - t_start) * 1000.0
            if matched_entry is not None and matched_score is not None:
                hit_count += 1
                hit_total_ms.append(total_ms)
                hit_similarities.append(matched_score)
                tok = matched_entry.metadata.get("total_tokens")
                if isinstance(tok, int) and tok > 0:
                    tokens_saved_samples.append(tok)
                analytics.record_hit(
                    total_ms,
                    estimated_tokens_saved=tok if isinstance(tok, int) else None,
                )
            else:
                unexpected_misses += 1

        snapshot = analytics.snapshot()
        result: dict[str, Any] = {
            "benchmark_timestamp_utc": datetime.now(UTC).isoformat(),
            "environment": {
                "os": platform.platform(),
                "python_version": platform.python_version(),
                "machine": platform.machine(),
                "cpu_count": os.cpu_count(),
                "embedding_provider": embedder.provider_name,
                "embedding_model": embedder.model_name,
                "embedding_dimension": embedder.dimension,
                "gemini_model": cfg.gemini_model,
                "redis_version": redis_info.get("redis_version", "unknown"),
                "similarity_threshold": threshold,
            },
            "methodology": {
                "warmup_iterations": warmup,
                "direct_samples": samples,
                "miss_samples": samples,
                "hit_samples_attempted": samples,
                "pause_between_llm_calls_seconds": pause_seconds,
                "notes": (
                    "Direct Gemini calls bypass caching entirely. MISS samples measure "
                    "normalize + SentenceTransformer encoding + FAISS IndexFlatIP search + "
                    "Gemini generation + Redis/FAISS write. HIT samples query paraphrased "
                    "variants ('Tell me what ... is') against cached entries ('What is ...?')."
                ),
            },
            "direct_gemini_without_cache": {
                "total_latency": _summarize(direct_total_ms),
                "gemini_api_calls": samples,
            },
            "semantic_cache_miss": {
                "total_latency": _summarize(miss_total_ms),
                "embedding_generation_latency": _summarize(miss_embed_ms),
                "faiss_lookup_latency": _summarize(miss_faiss_lookup_ms),
                "gemini_network_and_llm_latency": _summarize(miss_llm_ms),
                "redis_and_faiss_store_latency": _summarize(miss_store_ms),
                "gemini_api_calls": gemini_calls_during_cache_phase,
            },
            "semantic_cache_hit": {
                "total_latency": _summarize(hit_total_ms),
                "embedding_generation_latency": _summarize(hit_embed_ms),
                "faiss_lookup_latency": _summarize(hit_faiss_lookup_ms),
                "redis_lookup_latency": _summarize(hit_redis_lookup_ms),
                "matched_similarity_scores": {
                    "min": round(min(hit_similarities), 6) if hit_similarities else None,
                    "avg": round(statistics.mean(hit_similarities), 6)
                    if hit_similarities
                    else None,
                    "max": round(max(hit_similarities), 6) if hit_similarities else None,
                },
                "gemini_api_calls": 0,
                "unexpected_misses": unexpected_misses,
            },
            "cache_summary": {
                "total_cache_pipeline_queries": snapshot.total_queries,
                "cache_hits": hit_count,
                "cache_misses": snapshot.cache_misses,
                "cache_hit_rate_on_replay": round(hit_count / samples, 4) if samples else 0.0,
                "overall_cache_hit_rate": snapshot.cache_hit_rate,
                "estimated_tokens_saved": (
                    sum(tokens_saved_samples) if tokens_saved_samples else None
                ),
            },
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        # Remove isolated benchmark keys from Redis so user cache stays clean
        cache_svc.clear_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CacheFlow AI real-service benchmark.")
    parser.add_argument("--samples", type=int, default=20, help="Samples per benchmark phase.")
    parser.add_argument("--warmup", type=int, default=2, help="Warm-up iterations before timing.")
    parser.add_argument("--threshold", type=float, default=0.85, help="Similarity threshold.")
    parser.add_argument("--pause", type=float, default=0.2, help="Seconds between LLM calls.")
    parser.add_argument(
        "--output",
        type=Path,
        default=_REPO_ROOT / "benchmarks" / "results.json",
        help="Path to write JSON benchmark results.",
    )
    args = parser.parse_args()

    result = run_benchmark(
        samples=args.samples,
        warmup=args.warmup,
        threshold=args.threshold,
        output_path=args.output,
        pause_seconds=args.pause,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
