import { type FormEvent, useState } from 'react';
import {
  CheckCircle2,
  Clock,
  Cpu,
  History,
  Send,
  SlidersHorizontal,
  Sparkles,
  Zap,
} from 'lucide-react';
import { cacheFlowApi } from '../api/client';
import { StatusBanner } from '../components/ui/StatusBanner';
import type { QueryResponse } from '../types/api';

const SAMPLE_QUERIES = [
  'What is machine learning?',
  'Can you explain machine learning?',
  'What is machine learning',
  'What is the capital of Japan?',
];

export function QueryPlaygroundPage() {
  const [query, setQuery] = useState('');
  const [namespace, setNamespace] = useState('default');
  const [modelOverride, setModelOverride] = useState('');
  const [thresholdOverride, setThresholdOverride] = useState('');
  const [showAdvanced, setShowAdvanced] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [latestResult, setLatestResult] = useState<QueryResponse | null>(null);
  const [history, setHistory] = useState<Array<{ prompt: string; result: QueryResponse }>>([]);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = query.trim();
    if (!trimmed) {
      setError('Please enter a non-empty query before submitting.');
      return;
    }

    let parsedThreshold: number | null = null;
    if (thresholdOverride.trim() !== '') {
      const val = Number(thresholdOverride);
      if (Number.isNaN(val) || val < 0 || val > 1) {
        setError('Similarity threshold override must be a number between 0.0 and 1.0.');
        return;
      }
      parsedThreshold = val;
    }

    setSubmitting(true);
    setError(null);

    try {
      const response = await cacheFlowApi.runQuery({
        query: trimmed,
        namespace: namespace.trim() || 'default',
        model: modelOverride.trim() || null,
        similarity_threshold: parsedThreshold,
      });
      setLatestResult(response);
      setHistory((prev) => [{ prompt: trimmed, result: response }, ...prev]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Query execution failed.');
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Query Playground</h1>
        <p className="mt-1 text-sm text-slate-400">
          Submit real prompts to <code className="text-indigo-300">POST /api/query</code> to observe
          semantic FAISS + Redis cache HIT/MISS behavior in real time.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Left: Query Form */}
        <div className="space-y-4 xl:col-span-5">
          <form
            onSubmit={handleSubmit}
            className="space-y-4 rounded-xl border border-slate-800/90 bg-slate-900/75 p-5"
          >
            <div className="space-y-2">
              <label htmlFor="query-input" className="block text-xs font-medium text-slate-300">
                Prompt / User Query
              </label>
              <textarea
                id="query-input"
                rows={4}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ask a question (e.g., What is machine learning?)"
                className="w-full rounded-xl border border-slate-700/90 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none"
              />
            </div>

            {/* Quick Sample Queries */}
            <div className="space-y-1.5">
              <span className="block text-[11px] font-medium text-slate-400">
                Sample test prompts:
              </span>
              <div className="flex flex-wrap gap-1.5">
                {SAMPLE_QUERIES.map((sample) => (
                  <button
                    key={sample}
                    type="button"
                    onClick={() => setQuery(sample)}
                    className="rounded-md border border-slate-800 bg-slate-950/80 px-2.5 py-1 text-[11px] text-slate-300 transition hover:border-indigo-500/40 hover:text-indigo-200"
                  >
                    {sample}
                  </button>
                ))}
              </div>
            </div>

            {/* Optional Parameters Toggle */}
            <div className="border-t border-slate-800/80 pt-3">
              <button
                type="button"
                onClick={() => setShowAdvanced((v) => !v)}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-400 hover:text-slate-200"
              >
                <SlidersHorizontal className="h-3.5 w-3.5" />
                {showAdvanced ? 'Hide request options' : 'Show namespace, model & threshold options'}
              </button>

              {showAdvanced && (
                <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div>
                    <label
                      htmlFor="namespace-input"
                      className="mb-1 block text-[11px] font-medium text-slate-400"
                    >
                      Namespace
                    </label>
                    <input
                      id="namespace-input"
                      type="text"
                      value={namespace}
                      onChange={(e) => setNamespace(e.target.value)}
                      placeholder="default"
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="threshold-override-input"
                      className="mb-1 block text-[11px] font-medium text-slate-400"
                    >
                      Threshold Override (0–1)
                    </label>
                    <input
                      id="threshold-override-input"
                      type="number"
                      step="0.01"
                      min="0"
                      max="1"
                      value={thresholdOverride}
                      onChange={(e) => setThresholdOverride(e.target.value)}
                      placeholder="Use configured default"
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
                    />
                  </div>
                  <div className="sm:col-span-2">
                    <label
                      htmlFor="model-override-input"
                      className="mb-1 block text-[11px] font-medium text-slate-400"
                    >
                      Model Override (optional)
                    </label>
                    <input
                      id="model-override-input"
                      type="text"
                      value={modelOverride}
                      onChange={(e) => setModelOverride(e.target.value)}
                      placeholder="gemini-3.5-flash-lite"
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
                    />
                  </div>
                </div>
              )}
            </div>

            {error && (
              <StatusBanner variant="error" title="Query failed" message={error} />
            )}

            <button
              type="submit"
              disabled={submitting}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-60"
            >
              <Send className="h-4 w-4" />
              {submitting ? 'Executing Semantic Lookup...' : 'Run Query'}
            </button>
          </form>
        </div>

        {/* Right: Result Panel */}
        <div className="space-y-4 xl:col-span-7">
          {latestResult ? (
            <div className="space-y-4 rounded-xl border border-slate-800/90 bg-slate-900/75 p-5">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
                <div className="flex items-center gap-2.5">
                  <span
                    data-testid="cache-status-badge"
                    className={
                      latestResult.cache_status === 'HIT'
                        ? 'inline-flex items-center gap-1.5 rounded-full border border-emerald-500/35 bg-emerald-500/15 px-3 py-1 text-xs font-semibold text-emerald-300'
                        : 'inline-flex items-center gap-1.5 rounded-full border border-amber-500/35 bg-amber-500/15 px-3 py-1 text-xs font-semibold text-amber-300'
                    }
                  >
                    {latestResult.cache_status === 'HIT' ? (
                      <CheckCircle2 className="h-3.5 w-3.5" />
                    ) : (
                      <Zap className="h-3.5 w-3.5" />
                    )}
                    Cache {latestResult.cache_status}
                  </span>
                  <span className="rounded-md border border-slate-800 bg-slate-950 px-2.5 py-1 font-mono text-xs text-slate-300">
                    {latestResult.llm_model}
                  </span>
                </div>

                <div className="flex items-center gap-3 text-xs text-slate-400">
                  {typeof latestResult.cache_lookup_latency_ms === 'number' && (
                    <span className="hidden sm:inline text-slate-400">
                      Lookup {latestResult.cache_lookup_latency_ms.toFixed(2)} ms
                    </span>
                  )}
                  <span className="inline-flex items-center gap-1.5">
                    <Clock className="h-3.5 w-3.5 text-cyan-400" />
                    <span>{latestResult.response_latency_ms.toFixed(2)} ms total</span>
                  </span>
                </div>
              </div>

              {/* Answer */}
              <div className="space-y-1.5">
                <h2 className="text-xs font-medium uppercase tracking-wider text-slate-400">
                  Response
                </h2>
                <div className="whitespace-pre-wrap rounded-xl border border-slate-800/80 bg-slate-950/90 p-4 text-sm leading-relaxed text-slate-100">
                  {latestResult.answer}
                </div>
              </div>

              {/* Metadata Grid */}
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div className="rounded-lg border border-slate-800/80 bg-slate-950/60 p-3">
                  <span className="block text-[11px] text-slate-400">Similarity Score</span>
                  <span className="mt-0.5 block font-mono text-sm font-medium text-slate-100">
                    {latestResult.similarity_score !== null
                      ? `${latestResult.similarity_score.toFixed(4)} (${(latestResult.similarity_score * 100).toFixed(1)}%)`
                      : 'N/A (Cache MISS)'}
                  </span>
                </div>

                <div className="rounded-lg border border-slate-800/80 bg-slate-950/60 p-3">
                  <span className="block text-[11px] text-slate-400">Estimated Tokens Saved</span>
                  <span className="mt-0.5 block font-mono text-sm font-medium text-slate-100">
                    {latestResult.estimated_tokens_saved !== null
                      ? latestResult.estimated_tokens_saved.toLocaleString()
                      : 'Not reported'}
                  </span>
                </div>

                <div className="rounded-lg border border-slate-800/80 bg-slate-950/60 p-3 sm:col-span-2">
                  <span className="block text-[11px] text-slate-400">Matched Cached Query</span>
                  <span
                    data-testid="matched-query-value"
                    className="mt-0.5 block text-xs text-slate-200"
                  >
                    {latestResult.matched_query ?? 'None (new entry generated and stored)'}
                  </span>
                </div>

                <div className="rounded-lg border border-slate-800/80 bg-slate-950/60 p-3">
                  <span className="block text-[11px] text-slate-400">Normalized Query</span>
                  <span className="mt-0.5 block truncate font-mono text-xs text-slate-300">
                    {latestResult.normalized_query}
                  </span>
                </div>

                <div className="rounded-lg border border-slate-800/80 bg-slate-950/60 p-3">
                  <span className="block text-[11px] text-slate-400">
                    Query Vector Source · Namespace
                  </span>
                  <span className="mt-0.5 block truncate font-mono text-xs text-slate-300">
                    {latestResult.embedding_reused ? 'Reused local vector' : 'Embedding API'} ·{' '}
                    {latestResult.namespace}
                  </span>
                </div>
              </div>
            </div>
          ) : (
            <div className="flex h-full min-h-72 flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-900/40 p-8 text-center">
              <div className="mb-3 rounded-full border border-indigo-500/30 bg-indigo-500/10 p-3 text-indigo-300">
                <Sparkles className="h-6 w-6" />
              </div>
              <h2 className="text-sm font-semibold text-slate-200">
                Ready to test semantic caching
              </h2>
              <p className="mt-1.5 max-w-md text-xs leading-relaxed text-slate-400">
                Submit a query to generate and cache a response (MISS), then submit the same or a
                paraphrased query to inspect cosine similarity matching and latency savings (HIT).
              </p>
            </div>
          )}

          {/* Session History */}
          {history.length > 0 && (
            <div className="rounded-xl border border-slate-800/90 bg-slate-900/60 p-4">
              <div className="mb-3 flex items-center gap-2 text-xs font-semibold text-slate-300">
                <History className="h-4 w-4 text-indigo-400" />
                <span>Session Execution Log ({history.length})</span>
              </div>
              <div className="space-y-2">
                {history.map((item, idx) => (
                  <div
                    key={`${item.result.entry_id}-${idx}`}
                    className="flex flex-col gap-1.5 rounded-lg border border-slate-800/80 bg-slate-950/70 px-3 py-2 text-xs sm:flex-row sm:items-center sm:justify-between"
                  >
                    <div className="flex items-center gap-2 truncate">
                      <span
                        className={
                          item.result.cache_status === 'HIT'
                            ? 'rounded bg-emerald-500/15 px-1.5 py-0.5 font-semibold text-emerald-300'
                            : 'rounded bg-amber-500/15 px-1.5 py-0.5 font-semibold text-amber-300'
                        }
                      >
                        {item.result.cache_status}
                      </span>
                      <span className="truncate text-slate-200">{item.prompt}</span>
                    </div>
                    <div className="flex shrink-0 items-center gap-3 font-mono text-[11px] text-slate-400">
                      {item.result.similarity_score !== null && (
                        <span>sim {item.result.similarity_score.toFixed(3)}</span>
                      )}
                      <span>{item.result.response_latency_ms.toFixed(1)} ms</span>
                      <span className="inline-flex items-center gap-1">
                        <Cpu className="h-3 w-3" />
                        {item.result.llm_model}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
