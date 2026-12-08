# CacheFlow AI Benchmarks

This directory contains the reproducible real-service benchmark suite for **CacheFlow AI**.

## What Is Measured

The benchmark exercises the live stack (**Sentence Transformers `all-MiniLM-L6-v2`**, **FAISS `IndexFlatIP`**, **Docker Redis `redis:7-alpine`**, and **Google Gemini `gemini-3.5-flash-lite`**) across three execution paths:

1. **Direct Gemini (No Cache):** Calls `GeminiService.generate()` directly without normalization, embedding, FAISS, or Redis.
2. **Semantic Cache MISS:** Runs the full cache-miss pipeline and separates:
   - Embedding generation latency
   - FAISS `IndexFlatIP` lookup latency
   - Upstream Gemini network + LLM generation latency
   - Redis + FAISS persistence latency
3. **Semantic Cache HIT:** Sends paraphrased semantic queries (`"Answer in one concise sentence: Tell me what ... is"`) against cached entries (`"Answer in one concise sentence: What is ...?"`) at `similarity_threshold = 0.85`, separating:
   - Embedding generation latency
   - FAISS `IndexFlatIP` lookup latency
   - Redis entry fetch + `hit_count` update latency
   - Total HIT latency and cosine similarity distribution

## Prerequisites

1. Root `.env` configured with a valid `GEMINI_API_KEY`.
2. Redis running locally via Docker Compose:
   ```powershell
   docker compose up -d redis
   ```
3. Python virtual environment activated with `backend/requirements.txt` installed.

## How to Run

From the repository root:

```powershell
.venv\Scripts\python.exe benchmarks\benchmark.py --samples 20 --warmup 2 --threshold 0.85
```

Results are written to [results.json](file:///d:/CacheFlow_AI/benchmarks/results.json) using an isolated Redis key prefix (`cacheflow_bench`) that is cleaned up automatically after completion.

## Notes on Methodology

- Warm-up iterations are excluded from all timing summaries.
- No API keys or sensitive prompts are recorded in `results.json`.
- `estimated_tokens_saved` is summed strictly from real Gemini `usage_metadata.total_token_count` values stored on cache-miss entries and reused on verified hits.
