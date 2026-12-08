# CacheFlow AI

**CacheFlow AI** is a production-minded semantic caching backend and dashboard for Large Language Model (LLM) applications. Instead of caching only exact string matches, it embeds incoming queries via Google's hosted **Gemini Embeddings API (`gemini-embedding-001`, 768-d)**, performs cosine-similarity vector search in **FAISS (`IndexIDMap2(IndexFlatIP)`)**, stores responses and metadata with TTL in **Redis** (local Docker or Upstash TLS), and calls **Gemini LLM (`gemini-3.5-flash-lite`)** only on cache misses. Local PyTorch / Sentence Transformers are not required in production, keeping backend memory well within Render Free's 512 MB RAM budget.

---

## 1. What Is Semantic Caching?

Traditional key-value caching requires identical prompt strings to match (`"What is machine learning?"` vs `"Can you explain machine learning?"` would miss). **Semantic caching** converts queries into dense vector embeddings so that semantically equivalent phrasings map close together in vector space. When a new query's cosine similarity to a cached query meets or exceeds a configurable threshold (default `0.85`), the stored LLM response is reused immediately without another upstream LLM API call.

---

## 2. Why CacheFlow AI Exists

LLM API calls are often the highest-latency and highest-cost component in AI applications. Many user questions repeat the same intent using slightly different wording. CacheFlow AI provides:

- **Lower response latency** on recurring or paraphrased queries
- **Reduced LLM API calls** and predictable cost control
- **Configurable similarity tuning** (`0.0` to `1.0`) and **TTL lifecycle management**
- **Strict cache isolation** across `model`, `namespace` (user/session/tenant), and `context`
- **Transparent analytics** separating directly measured counters from grounded estimates

---

## 3. Architecture & Request Flow

```mermaid
flowchart TD
    Client["Client Application"] -->|"POST /api/query"| API["FastAPI REST Layer"]
    API --> Norm["Query Normalization & Context Hashing"]
    Norm --> VecCache{"Exact Normalized Query Vector Cached?"}
    VecCache -->|"Yes (0 API calls)"| FAISS["FAISS IndexIDMap2(IndexFlatIP)"]
    VecCache -->|"No"| Embed["Gemini Embeddings API (gemini-embedding-001)"]
    Embed -->|"L2-Normalized 768-d Vector"| FAISS

    FAISS -->|"Top-K Cosine Candidates"| Check{"Similarity >= Threshold?"}
    Check -->|"No"| MissFlow["Cache MISS"]
    Check -->|"Yes"| RedisLookup["Redis GET Entry & Compatibility Check"]

    RedisLookup -->|"Expired / Missing (Stale ID)"| CleanStale["Remove Stale ID from FAISS"] --> Check
    RedisLookup -->|"Model / Namespace / Context Mismatch"| Check
    RedisLookup -->|"Valid & Compatible"| HitFlow["Cache HIT"]

    HitFlow -->|"Increment hit_count & Record Analytics"| API

    MissFlow --> Gemini["Google Gemini API (gemini-3.5-flash-lite)"]
    Gemini -->|"Generated Answer + Usage Metadata"| StoreRedis["Redis SET Entry with TTL"]
    StoreRedis --> AddFaiss["FAISS add_with_ids"]
    AddFaiss -->|"Record Analytics"| API
```

### How HIT and MISS Work

#### Cache MISS Flow
1. Receive `POST /api/query` with `query`, optional `model`, `namespace`, `context`, and `similarity_threshold`.
2. Normalize the query (Unicode NFKC, collapse whitespace, trim, lowercase) and compute a deterministic SHA-256 `context_hash`.
3. Reuse the L2-normalized 768-d vector from the bounded exact normalized-query cache if present, or call **Gemini Embeddings API (`gemini-embedding-001`, `output_dimensionality=768`, `SEMANTIC_SIMILARITY`)** and L2-normalize client-side.
4. Search FAISS `IndexFlatIP` for the top-k nearest vectors.
5. When no valid, compatible cached entry meets the similarity threshold:
   - Call the Google Gemini API (`gemini-3.5-flash-lite` by default).
   - Store the entry (query, normalized query, response, embedding, model ID, namespace, context hash, timestamps, TTL, and token usage metadata if returned) in Redis.
   - Insert the embedding and allocated `faiss_id` into FAISS.
   - Return the answer with `cache_status: "MISS"`.

#### Cache HIT Flow
1. Normalize and embed the incoming query.
2. Search FAISS `IndexFlatIP` (inner product of L2-normalized vectors equals cosine similarity).
3. Iterate candidates above the configured similarity threshold (`0.85` default):
   - Fetch the entry from Redis. If missing (expired via TTL), remove the stale `faiss_id` from FAISS and continue.
   - Verify compatibility (`model_id`, `namespace`, and `context_hash` must match).
4. On the first valid compatible match:
   - Increment `hit_count` in Redis while preserving remaining TTL.
   - Record measured HIT latency and grounded `estimated_tokens_saved` (if token usage was recorded on the original MISS).
   - Return the stored response immediately with `cache_status: "HIT"`, `similarity_score`, and `matched_query` without calling Gemini.

---

## 4. FAISS vs. Redis Responsibilities

| Responsibility | FAISS (`IndexIDMap2(IndexFlatIP)`) | Redis |
|---|---|---|
| **Primary Role** | High-speed in-memory vector similarity search | Durable key-value storage & TTL expiration |
| **Stored Data** | L2-normalized 768-d float32 vectors + `int64` IDs | Full entry JSON (query, answer, model, namespace, context, embedding metadata, timestamps) |
| **Expiration** | No native TTL; stale IDs pruned lazily or on startup | Automatic key expiration via `EX` TTL (`3600s` default) |
| **Startup Recovery** | Rebuilt from all active Redis entries via `SCAN` | Source of truth across backend restarts |
| **Concurrency** | Protected by `threading.RLock` around reads & mutations | Atomic per-key commands + generation guard on `clear_cache` |

---

## 5. Project Structure

```text
CacheFlow_AI/
├── .env.example
├── .gitignore
├── .github/
│   └── workflows/
│       └── ci.yml
├── benchmarks/
│   ├── README.md
│   ├── benchmark.py
│   └── results.json
├── docker-compose.yml
├── README.md
├── render.yaml
├── backend/
│   ├── .env.example
│   ├── Dockerfile
│   ├── pyproject.toml
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── main.py
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   ├── dependencies.py
│   │   │   └── routes.py
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   └── cache.py
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   └── cache.py
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── analytics_service.py
│   │   │   ├── cache_service.py
│   │   │   ├── embedding_service.py
│   │   │   ├── exceptions.py
│   │   │   ├── faiss_service.py
│   │   │   ├── gemini_service.py
│   │   │   └── redis_service.py
│   │   └── utils/
│   │       ├── __init__.py
│   │       └── text.py
│   └── tests/
│       ├── __init__.py
│       ├── conftest.py
│       ├── test_api_errors_and_concurrency.py
│       ├── test_gemini_integration.py
│       ├── test_real_services_integration.py
│       └── test_semantic_cache.py
└── frontend/
    ├── .env.example
    ├── eslint.config.js
    ├── index.html
    ├── package.json
    ├── tsconfig.json
    ├── vercel.json
    ├── vite.config.ts
    └── src/
        ├── App.tsx
        ├── index.css
        ├── main.tsx
        ├── api/
        │   └── client.ts
        ├── components/
        │   ├── Layout.tsx
        │   └── ui/
        ├── pages/
        │   ├── AnalyticsPage.tsx
        │   ├── CacheEntriesPage.tsx
        │   ├── OverviewPage.tsx
        │   ├── QueryPlaygroundPage.tsx
        │   └── SettingsPage.tsx
        ├── test/
        │   ├── dashboard.test.tsx
        │   └── setup.ts
        └── types/
            └── api.ts
```

---

## 6. Windows, WSL / Docker Desktop & Local Setup

### Prerequisites
- Windows 10/11 (or Linux/macOS)
- **WSL 2 + Docker Desktop** (running with Linux containers enabled)
- **Python 3.11+**
- **Node.js 20+** and **npm**
- **Google Gemini API key** (configured in root `.env`; not required for deterministic unit tests)

### 1. Environment Variables (PowerShell)

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY` (never commit `.env` to Git):

```env
APP_NAME=CacheFlow AI
APP_ENV=development
LOG_LEVEL=INFO

GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TIMEOUT_SECONDS=30
GEMINI_MAX_RETRIES=2

EMBEDDING_MODEL=all-MiniLM-L6-v2
SIMILARITY_THRESHOLD=0.85

REDIS_URL=redis://localhost:6379/0
CACHE_TTL_SECONDS=3600
REDIS_KEY_PREFIX=cacheflow
```

### 2. Start Redis with Docker Compose (PowerShell)

```powershell
docker compose up -d redis
docker compose ps
docker compose exec redis redis-cli ping
# Expected output: PONG
```

### 3. Install & Run the FastAPI Backend (Terminal 1 — PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend\requirements-dev.txt
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

### 4. Frontend Environment & Startup (Terminal 2 — PowerShell)

```powershell
Copy-Item frontend\.env.example frontend\.env
cd frontend
npm install
npm run dev
```

The dashboard is served at `http://localhost:5173` and communicates with `http://localhost:8000`.

### Frontend Pages
- **Overview (`/`)**: Measured vs. estimated KPI cards, HIT vs. MISS distribution chart, HIT vs. MISS latency comparison, and backend connection status.
- **Query Playground (`/playground`)**: Interactive query testing against `POST /api/query` showing live HIT/MISS badges, similarity score, matched cached query, latency, LLM model, and estimated tokens saved.
- **Cache Entries (`/entries`)**: Paginated Redis entry inspection, namespace filtering, individual entry deletion, and cache clear with confirmation.
- **Analytics (`/analytics`)**: Aggregate metrics and Recharts visualizations with explicit separation between measured and estimated fields (and transparent handling when historical time-series data is not exposed).
- **Settings (`/settings`)**: Runtime updates to similarity threshold and cache TTL via `PUT /api/cache/settings`, plus read-only model/namespace metadata.

---

## 7. API Endpoints

### `GET /health`
Checks application, Redis connectivity, and FAISS index size. Returns `200 OK` when Redis is reachable, or `503 Service Unavailable` if Redis is down.

### `POST /api/query`
Executes the semantic caching pipeline.

**Request:**
```json
{
  "query": "What is machine learning?",
  "model": "gemini-3.5-flash-lite",
  "namespace": "default",
  "context": {"audience": "general"},
  "similarity_threshold": 0.85
}
```
Only `query` is required; `model`, `namespace`, `context`, and `similarity_threshold` are optional.

**Response (`MISS` example):**
```json
{
  "answer": "...",
  "cache_status": "MISS",
  "similarity_score": null,
  "matched_query": null,
  "response_latency_ms": 482.14,
  "llm_model": "gemini-3.5-flash-lite",
  "estimated_tokens_saved": null,
  "entry_id": "9f1e...",
  "namespace": "default",
  "normalized_query": "what is machine learning?"
}
```

**Response (`HIT` example):**
```json
{
  "answer": "...",
  "cache_status": "HIT",
  "similarity_score": 0.9142,
  "matched_query": "What is machine learning?",
  "response_latency_ms": 14.32,
  "llm_model": "gemini-3.5-flash-lite",
  "estimated_tokens_saved": 142,
  "entry_id": "9f1e...",
  "namespace": "default",
  "normalized_query": "can you explain machine learning?"
}
```

### `GET /api/cache/stats`
Returns measured metrics (`total_queries`, `cache_hits`, `cache_misses`, `cache_hit_rate`, `gemini_api_calls`, `avg_hit_latency_ms`, `avg_miss_latency_ms`, `current_cache_entries`, `faiss_index_size`) separately identified from estimated metrics (`estimated_llm_calls_avoided`, `estimated_tokens_saved`).

### `GET /api/cache/entries`
Lists active cached entries in Redis (supports optional `namespace`, `limit`, and `offset` query parameters).

### `DELETE /api/cache/entries/{entry_id}`
Deletes a specific entry from Redis and removes its vector from FAISS. Returns `404` if not found.

### `DELETE /api/cache/clear`
Clears all CacheFlow entries from Redis and resets the in-memory FAISS index.

### `GET /api/cache/settings`
Returns current `similarity_threshold`, `ttl_seconds`, `default_model`, `embedding_model`, and `default_namespace`.

### `PUT /api/cache/settings`
Updates `similarity_threshold` (`0.0` to `1.0`) and/or `ttl_seconds` (`>= 1`) at runtime.

---

## 8. Running Tests & Lint

### Deterministic Test Suite (No Gemini API Key or Redis Server Required)

```bash
cd backend
pytest -m "not integration"
```

### Optional Real-Service Integration Tests (Docker Redis + Gemini)

Skipped automatically when Redis or `GEMINI_API_KEY` is unavailable:

```powershell
cd backend
pytest -c pyproject.toml tests -m integration -v
```

### Linting & Formatting Check

```powershell
ruff check --config backend\pyproject.toml backend\app backend\tests benchmarks
ruff format --check --config backend\pyproject.toml backend\app backend\tests benchmarks
```

### Frontend Tests, Lint & Production Build

```powershell
cd frontend
npm test
npm run lint
npm run build
```

---

## 9. Benchmarks

See [benchmarks/README.md](file:///d:/CacheFlow_AI/benchmarks/README.md) and [benchmarks/benchmark.py](file:///d:/CacheFlow_AI/benchmarks/benchmark.py).

### Methodology
- **Hardware/OS:** Windows 10/11 AMD64 (12 CPUs), Python 3.11.9, Redis `7.4.12` (Docker), `all-MiniLM-L6-v2` (384-d CPU), `gemini-3.5-flash-lite`, `similarity_threshold = 0.85`.
- **Warm-up:** 2 warm-up iterations excluded from timings.
- **Sample count:** 20 samples per phase (`direct_gemini_without_cache`, `semantic_cache_miss`, `semantic_cache_hit` using paraphrased queries `"Answer in one concise sentence: Tell me what ... is"` against cached `"Answer in one concise sentence: What is ...?"`).

```powershell
.venv\Scripts\python.exe benchmarks\benchmark.py --samples 20 --warmup 2 --threshold 0.85
```

### Actual Measured Results ([results.json](file:///d:/CacheFlow_AI/benchmarks/results.json))

| Path (n = 20) | Avg Latency (ms) | Median (ms) | P95 (ms) | Min (ms) | Max (ms) | Gemini Calls |
|---|---:|---:|---:|---:|---:|---:|
| **Direct Gemini (No Cache)** | 3897.283 | 3898.941 | 9742.730 | 549.668 | 12311.642 | 20 |
| **Semantic Cache MISS** | 4334.083 | 3559.321 | 11649.721 | 864.310 | 12602.747 | 20 |
| **Semantic Cache HIT** | 66.453 | 67.713 | 68.093 | 63.870 | 68.345 | 0 |

**Stage Breakdown (Measured Averages):**
- **MISS embedding (`all-MiniLM-L6-v2`):** `17.586 ms` | **FAISS search:** `3.481 ms` | **Gemini LLM/network:** `4266.432 ms` | **Redis + FAISS store:** `46.547 ms`
- **HIT embedding (`all-MiniLM-L6-v2`):** `16.782 ms` | **FAISS search:** `3.455 ms` | **Redis lookup + hit update:** `46.198 ms`
- **HIT cosine similarity:** min `0.930319`, avg `0.967797`, max `0.984250` (`cache_hit_rate_on_replay = 1.0`, `estimated_tokens_saved = 933` from recorded `usage_metadata`).

---

## 10. Cloud Deployment Guide (Upstash Redis + Render + Vercel)

CacheFlow AI deploys cleanly across managed services without local Docker Redis:

```text
Browser ──HTTPS──▶ Vercel (React/Vite SPA) ──HTTPS + CORS──▶ Render Free (FastAPI + FAISS, 1 worker)
                                                                  │           │
                                                           rediss:// TLS     HTTPS
                                                                  ▼           ▼
                                                           Upstash Redis   Google Gemini API
                                                                           (Embeddings + LLM)
```

### Step 1 — Create Upstash Redis (TLS)
1. Sign in to [Upstash Console](https://console.upstash.com/) and create a new **Redis** database in the region closest to your Render service (TLS enabled by default).
2. Copy the **TLS Redis URL** (`rediss://default:<password>@<endpoint>.upstash.io:6379`).
3. Keep credentials strictly in Render Environment Variables; never commit `.env` or expose `REDIS_URL`.

### Step 2 — Deploy FastAPI Backend on Render
1. In [Render Dashboard](https://dashboard.render.com/), choose **New + → Blueprint** (uses [render.yaml](file:///d:/CacheFlow_AI/render.yaml)) or **New + → Web Service** connected to `Kushmeshand/CacheFlow-AI` (`main` branch).
2. Configure:
   - **Root Directory:** `backend`
   - **Runtime:** Python `3.11.9`
   - **Build Command:**
     ```bash
     pip install --upgrade pip && pip install -r requirements.txt
     ```
   - **Start Command (strictly 1 worker for in-memory FAISS/analytics):**
     ```bash
     uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1
     ```
   - **Health Check Path:** `/health`
3. Add Environment Variables:
   - `APP_ENV=production`
   - `GEMINI_API_KEY=<your-gemini-key>`
   - `GEMINI_MODEL=gemini-3.5-flash-lite`
   - `EMBEDDING_PROVIDER=gemini`
   - `EMBEDDING_MODEL=gemini-embedding-001`
   - `EMBEDDING_DIMENSION=768`
   - `REDIS_URL=rediss://default:<password>@<endpoint>.upstash.io:6379`
   - `CORS_ORIGINS=https://your-vercel-domain.vercel.app` (update right after Step 3)
4. **Free-Tier Quotas, Costs & Memory Transparency:**
   - **Render Free (512 MB RAM):** Without PyTorch / Sentence Transformers, the backend fits comfortably within 512 MB RAM. However, Render Free instances sleep after 15 minutes of inactivity (causing ~15–30s cold starts) and have monthly free-hour limits.
   - **Upstash Redis Free:** Subject to monthly command and storage limits; exceeding free allowances or upgrading requires pay-as-you-go billing.
   - **Vercel Hobby (Free):** Free for personal/non-commercial projects within Hobby bandwidth and build quotas.
   - **Google Gemini API (Embeddings + Generation):** Both `gemini-embedding-001` and `gemini-3.5-flash-lite` share your Google AI Studio / Gemini API project quotas (RPM, TPM, RPD). Exact repeated normalized queries reuse the cached query vector locally (`0` embedding calls), while new/paraphrased queries call the Embeddings API. If billing is enabled on your Google Cloud/AI Studio project, usage beyond free quotas incurs standard per-token/per-request charges.
   - **Redis Migration Note (from `all-MiniLM-L6-v2` 384-d):** Cache entries generated under older embedding models or dimensions are incompatible with `gemini-embedding-001` (768-d). On startup, CacheFlow AI checks `{prefix}:index_meta`, skips incompatible legacy entries during FAISS rebuild, and prevents cross-model/cross-dimension comparisons. Clear legacy entries via `DELETE /api/cache/clear` or let them expire via TTL.

### Step 3 — Deploy React Frontend on Vercel
1. In [Vercel Dashboard](https://vercel.com/), click **Add New → Project** and import `Kushmeshand/CacheFlow-AI`.
2. Configure:
   - **Root Directory:** `frontend`
   - **Framework Preset:** Vite
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
   - SPA route refreshes (`/playground`, `/entries`, `/analytics`, `/settings`) are handled by [frontend/vercel.json](file:///d:/CacheFlow_AI/frontend/vercel.json).
3. Add Environment Variable:
   - `VITE_API_BASE_URL=https://<your-render-backend>.onrender.com` (no trailing slash).
4. Deploy and copy your production Vercel URL (`https://<your-app>.vercel.app`), then set `CORS_ORIGINS=https://<your-app>.vercel.app` on Render so cross-origin browser requests succeed without `localhost` origins enabled.

---

## 11. Known Limitations & Future Improvements

- **Single-process in-memory FAISS & analytics**: FAISS vectors and analytics counters live in-memory per backend worker. Multi-worker deployments require externalizing vector search (e.g., Redis Vector Search / Qdrant) and analytics counters into Redis.
- **Cosine threshold sensitivity**: `all-MiniLM-L6-v2` produces embedding similarities that depend on phrasing, length, and specificity (for example, `"What is machine learning?"` vs. `"Can you explain machine learning?"` measured `0.846826`, an honest miss at `0.85`). Tuning `SIMILARITY_THRESHOLD` via `PUT /api/cache/settings` is recommended per workload.
- **Exact context matching**: `context` dictionaries require an exact canonical match (`context_hash`) to prevent leaking answers across incompatible contexts.
- **No historical time-series endpoint**: `/api/cache/stats` reports aggregate counters only; adding Redis time-bucketed metrics would enable historical trend charts in the dashboard.
- **Token savings estimation**: `estimated_tokens_saved` is reported only when the original Gemini response returned `usage_metadata.total_token_count`; otherwise it is `null`.
