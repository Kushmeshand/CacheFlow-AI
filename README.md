# CacheFlow AI

**CacheFlow AI** is a production-minded semantic caching backend for Large Language Model (LLM) applications. Instead of caching only exact string matches, it embeds incoming queries with Sentence Transformers, performs cosine-similarity vector search in FAISS, stores responses and metadata with TTL in Redis, and falls back to the Google Gemini API (`gemini-3.5-flash-lite` by default) only on cache misses.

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
    Norm --> Embed["Sentence Transformers (all-MiniLM-L6-v2)"]
    Embed -->|"L2-Normalized 384-d Vector"| FAISS["FAISS IndexIDMap2(IndexFlatIP)"]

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
3. Generate an L2-normalized 384-dimensional embedding via `all-MiniLM-L6-v2`.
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
| **Stored Data** | L2-normalized 384-d float32 vectors + `int64` IDs | Full entry JSON (query, answer, model, namespace, context, embedding, timestamps, metadata) |
| **Expiration** | No native TTL; stale IDs pruned lazily or on startup | Automatic key expiration via `EX` TTL (`3600s` default) |
| **Startup Recovery** | Rebuilt from all active Redis entries via `SCAN` | Source of truth across backend restarts |
| **Concurrency** | Protected by `threading.RLock` around reads & mutations | Atomic per-key commands + generation guard on `clear_cache` |

---

## 5. Project Structure

```text
CacheFlow_AI/
├── .env.example
├── .gitignore
├── docker-compose.yml
├── README.md
├── backend/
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
│       └── test_semantic_cache.py
└── frontend/
    ├── .env.example
    ├── eslint.config.js
    ├── index.html
    ├── package.json
    ├── tsconfig.json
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

## 6. Setup & Local Execution

### Prerequisites
- Python 3.11+
- Docker & Docker Compose (for local Redis)
- Google Gemini API key (for live `MISS` generation; not required for deterministic unit tests)

### Environment Variables

Copy `.env.example` to `.env` at the repository root (or inside `backend/`):

```env
APP_NAME=CacheFlow AI
APP_ENV=development
LOG_LEVEL=INFO

GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TIMEOUT_SECONDS=30

EMBEDDING_MODEL=all-MiniLM-L6-v2
SIMILARITY_THRESHOLD=0.85

REDIS_URL=redis://localhost:6379/0
CACHE_TTL_SECONDS=3600
REDIS_KEY_PREFIX=cacheflow
```

### Start Redis with Docker Compose

```bash
docker compose up -d redis
```

Verify Redis is healthy:

```bash
docker compose ps
```

### Install Backend Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r backend/requirements-dev.txt
```

### Run the FastAPI Backend (Terminal 1)

```bash
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

---

## 7. Frontend Dashboard Setup (React + Vite)

### Prerequisites
- Node.js 20+ and npm

### Frontend Environment Variables

Copy `frontend/.env.example` to `frontend/.env`:

```env
VITE_API_BASE_URL=http://localhost:8000
```

### Install & Run Frontend (Terminal 2)

```bash
cd frontend
npm install
npm run dev
```

The dashboard will be available at `http://localhost:5173` and connects to the backend at `http://localhost:8000`.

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

### Optional Real Gemini Integration Test

Skipped automatically when `GEMINI_API_KEY` is unset or a placeholder:

```bash
cd backend
GEMINI_API_KEY=your_real_key pytest -m integration
```

### Linting & Formatting Check

```bash
cd backend
ruff check app tests
```

### Frontend Tests, Lint & Production Build

```bash
cd frontend
npm test
npm run lint
npm run build
```

---

## 9. Known Limitations

- **Single-process in-memory FAISS & analytics**: FAISS vectors and analytics counters live in-memory per backend worker. Multi-worker deployments would require externalizing vector search (e.g., Redis Vector Search / Qdrant) and analytics counters into Redis.
- **Cosine threshold sensitivity**: `all-MiniLM-L6-v2` produces embedding similarities that depend heavily on phrasing, length, and specificity. Short questions with different syntactic structure can sometimes score below `0.85`, so tuning `SIMILARITY_THRESHOLD` via `PUT /api/cache/settings` is recommended for domain workloads.
- **Exact context matching**: `context` dictionaries require an exact canonical match (`context_hash`) to prevent leaking answers across incompatible contexts.
- **Token savings estimation**: `estimated_tokens_saved` is reported only when the original Gemini response returned `usage_metadata.total_token_count`; otherwise it is `null`.
