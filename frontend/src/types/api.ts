export type CacheStatus = 'HIT' | 'MISS';

export interface HealthResponse {
  status: 'healthy' | 'unhealthy';
  service: string;
  version: string;
  redis_connected: boolean;
  redis_error: string | null;
  faiss_index_size: number;
  default_model: string;
  embedding_provider?: string;
  embedding_model: string;
  embedding_dimension?: number;
  timestamp: string;
}

export interface QueryRequest {
  query: string;
  model?: string | null;
  namespace?: string;
  context?: Record<string, string> | null;
  similarity_threshold?: number | null;
}

export interface QueryResponse {
  answer: string;
  cache_status: CacheStatus;
  similarity_score: number | null;
  matched_query: string | null;
  response_latency_ms: number;
  cache_lookup_latency_ms?: number | null;
  llm_model: string;
  estimated_tokens_saved: number | null;
  embedding_reused?: boolean;
  entry_id: string;
  namespace: string;
  normalized_query: string;
}

export interface CacheEntrySummary {
  entry_id: string;
  faiss_id: number;
  original_query: string;
  normalized_query: string;
  response: string;
  model_id: string;
  namespace: string;
  context: Record<string, string> | null;
  context_hash: string;
  embedding_provider?: string;
  embedding_model: string;
  embedding_dim: number;
  created_at: string;
  expires_at: string | null;
  ttl_seconds: number;
  remaining_ttl_seconds: number | null;
  hit_count: number;
  metadata: Record<string, unknown>;
}

export interface CacheEntriesResponse {
  total: number;
  entries: CacheEntrySummary[];
}

export interface DeleteEntryResponse {
  deleted: boolean;
  entry_id: string;
  message: string;
}

export interface ClearCacheResponse {
  cleared_entries: number;
  faiss_index_size: number;
  message: string;
}

export interface CacheSettingsResponse {
  similarity_threshold: number;
  ttl_seconds: number;
  default_model: string;
  embedding_provider?: string;
  embedding_model: string;
  embedding_dimension?: number;
  default_namespace: string;
}

export interface CacheSettingsUpdateRequest {
  similarity_threshold?: number | null;
  ttl_seconds?: number | null;
}

export interface CacheStatsResponse {
  total_queries: number;
  cache_hits: number;
  cache_misses: number;
  cache_hit_rate: number;
  gemini_api_calls: number;
  embedding_api_calls: number;
  avg_hit_latency_ms: number;
  avg_miss_latency_ms: number;
  avg_cache_lookup_latency_ms: number;
  current_cache_entries: number;
  faiss_index_size: number;
  estimated_llm_calls_avoided: number;
  estimated_tokens_saved: number | null;
  measured_fields: string[];
  estimated_fields: string[];
  methodology: string;
}
