import { useCallback, useEffect, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Database,
  RefreshCw,
  Trash2,
} from 'lucide-react';
import { cacheFlowApi } from '../api/client';
import { ConfirmModal } from '../components/ui/ConfirmModal';
import { EmptyState } from '../components/ui/EmptyState';
import { StatusBanner } from '../components/ui/StatusBanner';
import type { CacheEntrySummary } from '../types/api';

const PAGE_SIZE = 10;

function formatTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleString();
}

function formatTtl(entry: CacheEntrySummary): string {
  if (entry.remaining_ttl_seconds !== null) {
    return `${entry.remaining_ttl_seconds}s left (of ${entry.ttl_seconds}s)`;
  }
  return `${entry.ttl_seconds}s configured`;
}

export function CacheEntriesPage() {
  const [entries, setEntries] = useState<CacheEntrySummary[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [namespaceFilter, setNamespaceFilter] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [clearModalOpen, setClearModalOpen] = useState(false);
  const [clearingAll, setClearingAll] = useState(false);
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const loadEntries = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await cacheFlowApi.getCacheEntries({
        namespace: namespaceFilter.trim() || undefined,
        limit: PAGE_SIZE,
        offset,
      });
      setEntries(data.entries);
      setTotal(data.total);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch cache entries.');
    } finally {
      setLoading(false);
    }
  }, [namespaceFilter, offset]);

  useEffect(() => {
    void loadEntries();
  }, [loadEntries]);

  async function handleDeleteEntry(entryId: string) {
    setDeletingId(entryId);
    setError(null);
    setFeedback(null);
    try {
      const res = await cacheFlowApi.deleteCacheEntry(entryId);
      setFeedback(res.message);
      if (entries.length === 1 && offset > 0) {
        setOffset(Math.max(0, offset - PAGE_SIZE));
      } else {
        await loadEntries();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete cache entry.');
    } finally {
      setDeletingId(null);
    }
  }

  async function handleConfirmClearAll() {
    setClearingAll(true);
    setError(null);
    setFeedback(null);
    try {
      const res = await cacheFlowApi.clearCache();
      setFeedback(res.message);
      setClearModalOpen(false);
      setOffset(0);
      await loadEntries();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to clear cache.');
      setClearModalOpen(false);
    } finally {
      setClearingAll(false);
    }
  }

  const currentPage = Math.floor(offset / PAGE_SIZE) + 1;
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Cache Entries</h1>
          <p className="mt-1 text-sm text-slate-400">
            Inspect active Redis entries synchronized with FAISS ({total} total).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <input
            type="text"
            value={namespaceFilter}
            onChange={(e) => {
              setOffset(0);
              setNamespaceFilter(e.target.value);
            }}
            placeholder="Filter by namespace..."
            aria-label="Filter by namespace"
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none"
          />
          <button
            type="button"
            onClick={() => void loadEntries()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          <button
            type="button"
            onClick={() => setClearModalOpen(true)}
            disabled={total === 0 || clearingAll}
            className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-1.5 text-xs font-semibold text-rose-300 transition hover:bg-rose-500/20 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear Cache
          </button>
        </div>
      </div>

      {error && (
        <StatusBanner
          variant="error"
          title="Cache entries error"
          message={error}
          onRetry={() => void loadEntries()}
        />
      )}

      {feedback && (
        <StatusBanner variant="success" title="Cache updated" message={feedback} />
      )}

      {loading && entries.length === 0 ? (
        <div className="space-y-3">
          {Array.from({ length: 4 }).map((_, idx) => (
            <div
              key={idx}
              className="h-24 animate-pulse rounded-xl border border-slate-800/80 bg-slate-900/50"
            />
          ))}
        </div>
      ) : entries.length === 0 ? (
        <EmptyState
          icon={<Database className="h-5 w-5" />}
          title="No cached entries found"
          description={
            namespaceFilter.trim()
              ? `No entries match namespace "${namespaceFilter.trim()}".`
              : 'Execute queries in the Query Playground to populate Redis and FAISS.'
          }
        />
      ) : (
        <div className="space-y-3">
          {entries.map((entry) => {
            const isExpanded = expandedId === entry.entry_id;
            return (
              <div
                key={entry.entry_id}
                className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4 transition-colors hover:border-slate-700/90"
              >
                <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                  <div className="min-w-0 flex-1 space-y-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="rounded-md border border-indigo-500/30 bg-indigo-500/10 px-2 py-0.5 font-mono text-[11px] text-indigo-300">
                        {entry.model_id}
                      </span>
                      <span className="rounded-md border border-slate-700 bg-slate-950 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                        ns: {entry.namespace}
                      </span>
                      <span className="rounded-md border border-emerald-500/25 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
                        Hits: {entry.hit_count}
                      </span>
                      <span className="text-[11px] text-slate-400">
                        TTL: {formatTtl(entry)}
                      </span>
                    </div>

                    <div>
                      <p className="text-sm font-semibold text-slate-100">{entry.original_query}</p>
                      <p className="mt-0.5 font-mono text-xs text-slate-400">
                        normalized: {entry.normalized_query}
                      </p>
                    </div>

                    <div className="rounded-lg border border-slate-800/80 bg-slate-950/75 p-3">
                      <p
                        className={`text-xs leading-relaxed text-slate-300 ${
                          isExpanded ? 'whitespace-pre-wrap' : 'line-clamp-2'
                        }`}
                      >
                        {entry.response}
                      </p>
                      {entry.response.length > 140 && (
                        <button
                          type="button"
                          onClick={() =>
                            setExpandedId(isExpanded ? null : entry.entry_id)
                          }
                          className="mt-1.5 text-[11px] font-medium text-indigo-400 hover:text-indigo-300"
                        >
                          {isExpanded ? 'Show less' : 'Show full response'}
                        </button>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-slate-500">
                      <span>Created: {formatTimestamp(entry.created_at)}</span>
                      {entry.expires_at && (
                        <span>Expires: {formatTimestamp(entry.expires_at)}</span>
                      )}
                      <span className="font-mono">ID: {entry.entry_id}</span>
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={() => void handleDeleteEntry(entry.entry_id)}
                    disabled={deletingId === entry.entry_id}
                    aria-label={`Delete entry ${entry.entry_id}`}
                    className="inline-flex shrink-0 items-center gap-1.5 self-start rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs font-medium text-rose-300 transition hover:border-rose-500/40 hover:bg-rose-500/10 disabled:opacity-50"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    {deletingId === entry.entry_id ? 'Deleting...' : 'Delete'}
                  </button>
                </div>
              </div>
            );
          })}

          {/* Pagination Controls */}
          <div className="flex items-center justify-between rounded-xl border border-slate-800/80 bg-slate-900/60 px-4 py-3 text-xs text-slate-400">
            <span>
              Page {currentPage} of {totalPages} · Showing {entries.length} of {total} entries
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                disabled={offset === 0 || loading}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
                Previous
              </button>
              <button
                type="button"
                onClick={() => setOffset(offset + PAGE_SIZE)}
                disabled={offset + PAGE_SIZE >= total || loading}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-40"
              >
                Next
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}

      <ConfirmModal
        open={clearModalOpen}
        title="Clear all cached entries?"
        description={`This will permanently remove all ${total} entries from Redis and reset the FAISS vector index. Subsequent queries will miss until the cache is populated again.`}
        confirmLabel="Clear All Entries"
        loading={clearingAll}
        onConfirm={() => void handleConfirmClearAll()}
        onCancel={() => setClearModalOpen(false)}
      />
    </div>
  );
}
