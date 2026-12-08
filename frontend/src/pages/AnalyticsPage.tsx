import { useCallback, useEffect, useState } from 'react';
import { BarChart3, Clock, Info, RefreshCw } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { cacheFlowApi } from '../api/client';
import { EmptyState } from '../components/ui/EmptyState';
import { KpiCard } from '../components/ui/KpiCard';
import { StatusBanner } from '../components/ui/StatusBanner';
import type { CacheStatsResponse } from '../types/api';

export function AnalyticsPage() {
  const [stats, setStats] = useState<CacheStatsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadStats = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await cacheFlowApi.getCacheStats();
      setStats(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load analytics.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStats();
  }, [loadStats]);

  const hitRatePct = stats ? `${(stats.cache_hit_rate * 100).toFixed(1)}%` : '—';
  const missRatePct =
    stats && stats.total_queries > 0
      ? `${((stats.cache_misses / stats.total_queries) * 100).toFixed(1)}%`
      : '0.0%';

  const requestBreakdownData = stats
    ? [
        { name: 'Total Requests', count: stats.total_queries, fill: '#38bdf8' },
        { name: 'Cache Hits', count: stats.cache_hits, fill: '#10b981' },
        { name: 'Cache Misses', count: stats.cache_misses, fill: '#f59e0b' },
        { name: 'Gemini LLM Calls', count: stats.gemini_api_calls, fill: '#818cf8' },
        { name: 'Embedding Calls', count: stats.embedding_api_calls, fill: '#22d3ee' },
      ]
    : [];

  const latencyComparisonData = stats
    ? [
        { name: 'Avg Cache Lookup', ms: stats.avg_cache_lookup_latency_ms, fill: '#22d3ee' },
        { name: 'Average HIT', ms: stats.avg_hit_latency_ms, fill: '#10b981' },
        { name: 'Average MISS', ms: stats.avg_miss_latency_ms, fill: '#6366f1' },
      ]
    : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Analytics</h1>
          <p className="mt-1 text-sm text-slate-400">
            Detailed breakdown of measured cache throughput, latencies, and estimated LLM savings.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadStats()}
          disabled={loading}
          className="inline-flex items-center gap-2 self-start rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {error && (
        <StatusBanner
          variant="error"
          title="Could not load analytics"
          message={error}
          onRetry={() => void loadStats()}
        />
      )}

      {stats && (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <KpiCard
              label="Total Requests"
              value={stats.total_queries.toLocaleString()}
              kind="measured"
            />
            <KpiCard
              label="HIT Rate"
              value={hitRatePct}
              subtitle={`${stats.cache_hits} cache hits`}
              kind="measured"
              accent="emerald"
            />
            <KpiCard
              label="MISS Rate"
              value={missRatePct}
              subtitle={`${stats.cache_misses} cache misses`}
              kind="measured"
              accent="amber"
            />
            <KpiCard
              label="Gemini LLM Calls"
              value={stats.gemini_api_calls.toLocaleString()}
              kind="measured"
              accent="indigo"
            />
            <KpiCard
              label="Embedding API Calls"
              value={stats.embedding_api_calls.toLocaleString()}
              subtitle="Excludes exact-query vector reuses"
              kind="measured"
              accent="cyan"
            />
            <KpiCard
              label="Avg Cache Lookup Latency"
              value={`${stats.avg_cache_lookup_latency_ms.toFixed(2)} ms`}
              kind="measured"
              accent="cyan"
            />
            <KpiCard
              label="Avg HIT Latency"
              value={`${stats.avg_hit_latency_ms.toFixed(2)} ms`}
              kind="measured"
              accent="emerald"
            />
            <KpiCard
              label="Avg MISS Latency"
              value={`${stats.avg_miss_latency_ms.toFixed(2)} ms`}
              kind="measured"
              accent="indigo"
            />
            <KpiCard
              label="Estimated LLM Calls Avoided"
              value={stats.estimated_llm_calls_avoided.toLocaleString()}
              kind="estimated"
              accent="emerald"
            />
            <KpiCard
              label="Estimated Tokens Saved"
              value={
                stats.estimated_tokens_saved !== null
                  ? stats.estimated_tokens_saved.toLocaleString()
                  : 'Unavailable'
              }
              subtitle={
                stats.estimated_tokens_saved === null
                  ? 'Pending Gemini usage_metadata'
                  : 'Grounded in usage_metadata'
              }
              kind="estimated"
              accent="indigo"
            />
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {/* Request & LLM Call Breakdown */}
            <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-5">
              <div className="mb-4">
                <h2 className="text-sm font-semibold text-slate-100">
                  Request &amp; LLM Call Breakdown
                </h2>
                <p className="text-xs text-slate-400">
                  Measured request counts vs. upstream Gemini calls
                </p>
              </div>
              {stats.total_queries === 0 ? (
                <EmptyState
                  icon={<BarChart3 className="h-5 w-5" />}
                  title="No requests recorded"
                  description="Submit queries to populate request and Gemini call volume."
                />
              ) : (
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={requestBreakdownData}
                      margin={{ top: 10, right: 16, left: 0, bottom: 8 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                      <YAxis stroke="#94a3b8" fontSize={12} allowDecimals={false} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          borderColor: '#334155',
                          borderRadius: '0.5rem',
                          color: '#f8fafc',
                          fontSize: '12px',
                        }}
                      />
                      <Bar dataKey="count" radius={[6, 6, 0, 0]} maxBarSize={56}>
                        {requestBreakdownData.map((item) => (
                          <Cell key={item.name} fill={item.fill} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            {/* Latency Comparison */}
            <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-5">
              <div className="mb-4">
                <h2 className="text-sm font-semibold text-slate-100">
                  Average HIT vs MISS Latency
                </h2>
                <p className="text-xs text-slate-400">Milliseconds per request</p>
              </div>
              {stats.total_queries === 0 ? (
                <EmptyState
                  icon={<Clock className="h-5 w-5" />}
                  title="No latency metrics yet"
                  description="Latency charts require at least one recorded query."
                />
              ) : (
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={latencyComparisonData}
                      margin={{ top: 10, right: 16, left: 0, bottom: 8 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                      <YAxis stroke="#94a3b8" fontSize={12} unit=" ms" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          borderColor: '#334155',
                          borderRadius: '0.5rem',
                          color: '#f8fafc',
                          fontSize: '12px',
                        }}
                        formatter={(value: number) => [`${value.toFixed(2)} ms`, 'Latency']}
                      />
                      <Bar dataKey="ms" radius={[6, 6, 0, 0]} maxBarSize={72}>
                        {latencyComparisonData.map((item) => (
                          <Cell key={item.name} fill={item.fill} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </div>

          {/* Historical Time-Series Explanation & Methodology */}
          <div className="rounded-xl border border-slate-800/90 bg-slate-900/60 p-5">
            <div className="flex items-start gap-3">
              <Info className="mt-0.5 h-5 w-5 shrink-0 text-indigo-400" />
              <div className="space-y-2 text-xs leading-relaxed text-slate-300">
                <p className="font-semibold text-slate-100">
                  Historical Time-Series Notice &amp; Metric Provenance
                </p>
                <p className="text-slate-400">
                  The backend currently tracks aggregate runtime counters in memory and Redis/FAISS
                  entry totals via <code className="text-indigo-300">GET /api/cache/stats</code>;
                  it does not yet expose historical time-series buckets. Accordingly, CacheFlow AI
                  does not render fabricated time-series trend lines.
                </p>
                <p className="text-slate-400">
                  <strong className="text-slate-200">Methodology:</strong> {stats.methodology}
                </p>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
