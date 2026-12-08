import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AppRoutes } from '../App';
import { cacheFlowApi, resolveApiBaseUrl } from '../api/client';
import type {
  CacheEntriesResponse,
  CacheSettingsResponse,
  CacheStatsResponse,
  HealthResponse,
  QueryResponse,
} from '../types/api';

vi.mock('../api/client', async () => {
  const actual = await vi.importActual<typeof import('../api/client')>('../api/client');
  return {
    ...actual,
    cacheFlowApi: {
      getHealth: vi.fn(),
      runQuery: vi.fn(),
      getCacheStats: vi.fn(),
      getCacheEntries: vi.fn(),
      deleteCacheEntry: vi.fn(),
      clearCache: vi.fn(),
      getCacheSettings: vi.fn(),
      updateCacheSettings: vi.fn(),
    },
  };
});

const mockedApi = vi.mocked(cacheFlowApi);

const HEALTH_OK: HealthResponse = {
  status: 'healthy',
  service: 'CacheFlow AI',
  version: '0.1.0',
  redis_connected: true,
  redis_error: null,
  faiss_index_size: 2,
  default_model: 'gemini-3.5-flash-lite',
  embedding_provider: 'gemini',
  embedding_model: 'gemini-embedding-001',
  embedding_dimension: 768,
  timestamp: '2026-12-08T13:00:00Z',
};

const STATS_SAMPLE: CacheStatsResponse = {
  total_queries: 10,
  cache_hits: 6,
  cache_misses: 4,
  cache_hit_rate: 0.6,
  gemini_api_calls: 4,
  embedding_api_calls: 7,
  avg_hit_latency_ms: 14.2,
  avg_miss_latency_ms: 420.5,
  avg_cache_lookup_latency_ms: 45.8,
  current_cache_entries: 4,
  faiss_index_size: 4,
  estimated_llm_calls_avoided: 6,
  estimated_tokens_saved: 420,
  measured_fields: ['total_queries', 'cache_hits', 'cache_misses'],
  estimated_fields: ['estimated_llm_calls_avoided', 'estimated_tokens_saved'],
  methodology: 'Measured counters vs grounded usage_metadata estimates.',
};

const ENTRIES_SAMPLE: CacheEntriesResponse = {
  total: 2,
  entries: [
    {
      entry_id: 'entry-1',
      faiss_id: 1,
      original_query: 'What is machine learning?',
      normalized_query: 'what is machine learning?',
      response: 'Machine learning is a subset of AI focused on learning from data.',
      model_id: 'gemini-3.5-flash-lite',
      namespace: 'default',
      context: null,
      context_hash: 'none',
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dim: 384,
      created_at: '2026-12-08T12:00:00Z',
      expires_at: '2026-12-08T13:00:00Z',
      ttl_seconds: 3600,
      remaining_ttl_seconds: 3400,
      hit_count: 3,
      metadata: { total_tokens: 45 },
    },
    {
      entry_id: 'entry-2',
      faiss_id: 2,
      original_query: 'What is the capital of Japan?',
      normalized_query: 'what is the capital of japan?',
      response: 'Tokyo is the capital of Japan.',
      model_id: 'gemini-3.5-flash-lite',
      namespace: 'default',
      context: null,
      context_hash: 'none',
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dim: 384,
      created_at: '2026-12-08T12:05:00Z',
      expires_at: '2026-12-08T13:05:00Z',
      ttl_seconds: 3600,
      remaining_ttl_seconds: 3500,
      hit_count: 0,
      metadata: {},
    },
  ],
};

const SETTINGS_SAMPLE: CacheSettingsResponse = {
  similarity_threshold: 0.85,
  ttl_seconds: 3600,
  default_model: 'gemini-3.5-flash-lite',
  embedding_provider: 'gemini',
  embedding_model: 'gemini-embedding-001',
  embedding_dimension: 768,
  default_namespace: 'default',
};

function renderApp(initialPath = '/') {
  return render(
    <MemoryRouter initialEntries={[initialPath]}>
      <AppRoutes />
    </MemoryRouter>,
  );
}

describe('CacheFlow AI Dashboard', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockedApi.getHealth.mockResolvedValue(HEALTH_OK);
    mockedApi.getCacheStats.mockResolvedValue(STATS_SAMPLE);
    mockedApi.getCacheEntries.mockResolvedValue(ENTRIES_SAMPLE);
    mockedApi.getCacheSettings.mockResolvedValue(SETTINGS_SAMPLE);
  });

  it('renders overview dashboard with KPI cards and backend connection status', async () => {
    renderApp('/');

    expect(await screen.findByText('10')).toBeInTheDocument();
    expect(screen.getByText('60.0%')).toBeInTheDocument();
    expect(screen.getByText('420')).toBeInTheDocument();
    expect(screen.getByText('7')).toBeInTheDocument();
    expect(screen.getAllByText('Backend & Redis Online').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Measured').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Estimated').length).toBeGreaterThan(0);
  });

  it('shows loading state and handles API error state with retry', async () => {
    let rejectStats!: (reason?: unknown) => void;
    mockedApi.getCacheStats.mockImplementationOnce(
      () =>
        new Promise((_resolve, reject) => {
          rejectStats = reject;
        }),
    );

    const user = userEvent.setup();
    renderApp('/');

    // Loading skeletons appear before promise settles
    expect(document.querySelectorAll('.animate-pulse').length).toBeGreaterThan(0);

    rejectStats(new Error('Unable to reach CacheFlow backend'));

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Unable to reach CacheFlow backend',
    );

    mockedApi.getCacheStats.mockResolvedValueOnce(STATS_SAMPLE);
    await user.click(screen.getByRole('button', { name: /retry/i }));
    expect(await screen.findByText('60.0%')).toBeInTheDocument();
  });

  it('submits queries in Query Playground and displays MISS then HIT details', async () => {
    const missResp: QueryResponse = {
      answer: 'Machine learning enables systems to learn patterns from data.',
      cache_status: 'MISS',
      similarity_score: null,
      matched_query: null,
      response_latency_ms: 380.4,
      llm_model: 'gemini-3.5-flash-lite',
      estimated_tokens_saved: null,
      entry_id: 'abc123',
      namespace: 'default',
      normalized_query: 'what is machine learning?',
    };
    const hitResp: QueryResponse = {
      answer: 'Machine learning enables systems to learn patterns from data.',
      cache_status: 'HIT',
      similarity_score: 0.9425,
      matched_query: 'What is machine learning?',
      response_latency_ms: 11.8,
      llm_model: 'gemini-3.5-flash-lite',
      estimated_tokens_saved: 48,
      entry_id: 'abc123',
      namespace: 'default',
      normalized_query: 'tell me what machine learning is',
    };

    mockedApi.runQuery.mockResolvedValueOnce(missResp).mockResolvedValueOnce(hitResp);

    const user = userEvent.setup();
    renderApp('/playground');

    const input = screen.getByLabelText(/prompt \/ user query/i);
    await user.type(input, 'What is machine learning?');
    await user.click(screen.getByRole('button', { name: /run query/i }));

    expect(await screen.findByTestId('cache-status-badge')).toHaveTextContent('Cache MISS');
    expect(screen.getByText(missResp.answer)).toBeInTheDocument();
    expect(screen.getByText('N/A (Cache MISS)')).toBeInTheDocument();

    await user.clear(input);
    await user.type(input, 'Tell me what machine learning is');
    await user.click(screen.getByRole('button', { name: /run query/i }));

    expect(await screen.findByTestId('cache-status-badge')).toHaveTextContent('Cache HIT');
    expect(screen.getByText(/0\.9425/)).toBeInTheDocument();
    expect(screen.getByText('48')).toBeInTheDocument();
    expect(screen.getByTestId('matched-query-value')).toHaveTextContent(
      'What is machine learning?',
    );
  });

  it('renders analytics page with measured vs estimated metrics and historical notice', async () => {
    renderApp('/analytics');

    expect(await screen.findByText('60.0%')).toBeInTheDocument();
    expect(screen.getByText('40.0%')).toBeInTheDocument();
    expect(screen.getByText('45.80 ms')).toBeInTheDocument();
    expect(screen.getByText('14.20 ms')).toBeInTheDocument();
    expect(screen.getByText('420.50 ms')).toBeInTheDocument();
    expect(
      screen.getByText(/does not yet expose historical time-series buckets/i),
    ).toBeInTheDocument();
  });

  it('lists cache entries, deletes individual entry, and clears cache with confirmation', async () => {
    mockedApi.deleteCacheEntry.mockResolvedValue({
      deleted: true,
      entry_id: 'entry-1',
      message: "Cache entry 'entry-1' deleted from Redis and FAISS.",
    });
    mockedApi.clearCache.mockResolvedValue({
      cleared_entries: 1,
      faiss_index_size: 0,
      message: 'Cleared 1 entries from Redis and reset FAISS index.',
    });

    const user = userEvent.setup();
    renderApp('/entries');

    expect(await screen.findByText('What is machine learning?')).toBeInTheDocument();
    expect(screen.getByText('What is the capital of Japan?')).toBeInTheDocument();

    // Delete single entry -> refreshes list
    mockedApi.getCacheEntries.mockResolvedValueOnce({
      total: 1,
      entries: [ENTRIES_SAMPLE.entries[1]],
    });
    await user.click(screen.getByRole('button', { name: 'Delete entry entry-1' }));

    await waitFor(() => {
      expect(mockedApi.deleteCacheEntry).toHaveBeenCalledWith('entry-1');
    });
    expect(
      await screen.findByText("Cache entry 'entry-1' deleted from Redis and FAISS."),
    ).toBeInTheDocument();

    // Clear cache -> confirmation modal -> clears and refreshes
    mockedApi.getCacheEntries.mockResolvedValueOnce({ total: 0, entries: [] });
    await user.click(screen.getByRole('button', { name: /clear cache/i }));

    const dialog = await screen.findByRole('dialog');
    await user.click(within(dialog).getByRole('button', { name: /clear all entries/i }));

    await waitFor(() => {
      expect(mockedApi.clearCache).toHaveBeenCalledTimes(1);
    });
    expect(await screen.findByText('No cached entries found')).toBeInTheDocument();
  });

  it('loads and updates settings with validation', async () => {
    mockedApi.updateCacheSettings.mockResolvedValue({
      ...SETTINGS_SAMPLE,
      similarity_threshold: 0.9,
      ttl_seconds: 1800,
    });

    const user = userEvent.setup();
    renderApp('/settings');

    const thresholdInput = await screen.findByLabelText(/cosine similarity threshold/i);
    const ttlInput = screen.getByLabelText(/default cache ttl/i);

    expect(thresholdInput).toHaveValue(0.85);
    expect(ttlInput).toHaveValue(3600);
    expect(screen.getByText(/gemini \/ gemini-embedding-001 \(768-d\)/i)).toBeInTheDocument();
    expect(screen.getByText('gemini-3.5-flash-lite')).toBeInTheDocument();

    await user.clear(thresholdInput);
    await user.type(thresholdInput, '0.9');
    await user.clear(ttlInput);
    await user.type(ttlInput, '1800');
    await user.click(screen.getByRole('button', { name: /save settings/i }));

    await waitFor(() => {
      expect(mockedApi.updateCacheSettings).toHaveBeenCalledWith({
        similarity_threshold: 0.9,
        ttl_seconds: 1800,
      });
    });
    expect(
      await screen.findByText(/cache settings updated and active/i),
    ).toBeInTheDocument();
  });

  it('resolves API base URL without localhost fallback in production', () => {
    expect(resolveApiBaseUrl(undefined, true)).toBe('');
    expect(resolveApiBaseUrl('  ', true)).toBe('');
    expect(resolveApiBaseUrl('https://cacheflow-api.onrender.com/', true)).toBe(
      'https://cacheflow-api.onrender.com',
    );
    expect(resolveApiBaseUrl(undefined, false)).toBe('http://localhost:8000');
  });
});
