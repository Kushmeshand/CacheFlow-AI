import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  CheckCircle2,
  Clock,
  Coins,
  Cpu,
  Database,
  Gauge,
  RefreshCw,
  Sparkles,
  Zap,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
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

export function OverviewPage() {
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
      setError(err instanceof Error ? err.message : 'Failed to load cache statistics.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStats();
  }, [loadStats]);

  const hitRatePct = stats ? `${(stats.cache_hit_rate * 100).toFixed(1)}%` : '—';
  const tokensSavedLabel =
    stats && stats.estimated_tokens_saved !== null
      ? stats.estimated_tokens_saved.toLocaleString()
      : 'Unavailable';

  const hitMissData = stats
    ? [
        { name: 'Cache HIT', value: stats.cache_hits, color: '#10b981' },
        { name: 'Cache MISS', value: stats.cache_misses, color: '#f59e0b' },
      ]
    : [];

  const latencyData = stats
    ? [
        { name: 'Avg HIT Latency', ms: stats.avg_hit_latency_ms, fill: '#10b981' },
        { name: 'Avg MISS Latency', ms: stats.avg_miss_latency_ms, fill: '#6366f1' },
      ]
    : [];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Overview</h1>
          <p className="mt-1 text-sm text-slate-400">
            Live semantic cache performance, measured backend counters, and grounded savings estimates.
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={() => void loadStats()}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-800 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          <Link
            to="/playground"
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500"
          >
            <Sparkles className="h-3.5 w-3.5" />
            Test Query
          </Link>
        </div>
      </div>

      {error && (
        <StatusBanner
          variant="error"
          title="Could not load cache overview"
          message={error}
          onRetry={() => void loadStats()}
        />
      )}

      {/* KPI Grid */}
      {loading && !stats ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {Array.from({ length: 8 }).map((_, idx) => (
            <div
              key={idx}
              className="h-28 animate-pulse rounded-xl border border-slate-800/80 bg-slate-900/50"
            />
          ))}
        </div>
      ) : stats ? (
        <>
          <section aria-label="Key Performance Indicators" className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <KpiCard
              label="Total Queries"
              value={stats.total_queries.toLocaleString()}
              subtitle="Processed by POST /api/query"
              kind="measured"
              icon={<Activity className="h-4 w-4" />}
            />
            <KpiCard
              label="Cache Hits"
              value={stats.cache_hits.toLocaleString()}
              subtitle="Served directly from FAISS + Redis"
              kind="measured"
              accent="emerald"
              icon={<CheckCircle2 className="h-4 w-4" />}
            />
            <KpiCard
              label="Cache Misses"
              value={stats.cache_misses.toLocaleString()}
              subtitle="Routed to Gemini LLM backend"
              kind="measured"
              accent="amber"
              icon={<Zap className="h-4 w-4" />}
            />
            <KpiCard
              label="Cache Hit Rate"
              value={hitRatePct}
              subtitle="Measured cache_hits / total_queries"
              kind="measured"
              accent="cyan"
              icon={<Gauge className="h-4 w-4" />}
            />
            <KpiCard
              label="Gemini LLM Calls"
              value={stats.gemini_api_calls.toLocaleString()}
              subtitle="Upstream LLM generation requests"
              kind="measured"
              accent="indigo"
              icon={<Cpu className="h-4 w-4" />}
            />
            <KpiCard
              label="Embedding API Calls"
              value={stats.embedding_api_calls.toLocaleString()}
              subtitle={`Avg cache lookup: ${stats.avg_cache_lookup_latency_ms.toFixed(1)} ms`}
              kind="measured"
              accent="cyan"
              icon={<Zap className="h-4 w-4" />}
            />
            <KpiCard
              label="Active Cache Entries"
              value={stats.current_cache_entries.toLocaleString()}
              subtitle={`FAISS vectors indexed: ${stats.faiss_index_size}`}
              kind="measured"
              icon={<Database className="h-4 w-4" />}
            />
            <KpiCard
              label="Estimated LLM Calls Avoided"
              value={stats.estimated_llm_calls_avoided.toLocaleString()}
              subtitle="Assumes 1 upstream call avoided per HIT"
              kind="estimated"
              accent="emerald"
              icon={<Sparkles className="h-4 w-4" />}
            />
            <KpiCard
              label="Estimated Tokens Saved"
              value={tokensSavedLabel}
              subtitle={
                stats.estimated_tokens_saved !== null
                  ? 'Sum of recorded Gemini usage_metadata'
                  : 'No Gemini usage_metadata recorded yet'
              }
              kind="estimated"
              accent="indigo"
              icon={<Coins className="h-4 w-4" />}
            />
          </section>

          {/* Charts */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {/* HIT vs MISS Distribution */}
            <div className="rounded-xl border border-slate-800/90 bg-slate-900/70 p-5">
              <div className="mb-4 flex items-center justify-between">
                <div>
                  <h2 className="text-sm font-semibold text-slate-100">
                    Cache HIT vs MISS Distribution
                  </h2>
                  <p className="text-xs text-slate-400">Measured query outcomes</p>
                </div>
              </div>

              {stats.total_queries === 0 ? (
                <EmptyState
                  icon={<Activity className="h-5 w-5" />}
                  title="No query traffic recorded yet"
                  description="Run queries in the Query Playground to observe live HIT and MISS distribution."
                  action={
                    <Link
                      to="/playground"
                      className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
                    >
                      Open Query Playground
                    </Link>
                  }
                />
              ) : (
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={hitMissData}
                        dataKey="value"
                        nameKey="name"
                        cx="50%"
                        cy="50%"
                        innerRadius={56}
                        outerRadius={88}
                        paddingAngle={3}
                      >
                        {hitMissData.map((entry) => (
                          <Cell key={entry.name} fill={entry.color} />
                        ))}
                      </Pie>
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          borderColor: '#334155',
                          borderRadius: '0.5rem',
                          color: '#f8fafc',
                          fontSize: '12px',
                        }}
                      />
                    </PieChart>
                  </ResponsiveContainer>
                  <div className="-mt-3 flex items-center justify-center gap-6 text-xs text-slate-300">
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-full bg-emerald-500" />
                      HIT: {stats.cache_hits}
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-full bg-amber-500" />
                      MISS: {stats.cache_misses}
                    </span>
                  </div>
                </div>
              )}
            </div>

            {/* HIT vs MISS Latency Comparison */}
            <div className="rounded-xl border border-slate-800/90 bg-slate-900/70 p-5">
              <div className="mb-4">
                <h2 className="text-sm font-semibold text-slate-100">
                  HIT vs MISS Latency Comparison
                </h2>
                <p className="text-xs text-slate-400">Measured average response latency (ms)</p>
              </div>

              {stats.total_queries === 0 ? (
                <EmptyState
                  icon={<Clock className="h-5 w-5" />}
                  title="No latency measurements yet"
                  description="Average HIT and MISS latencies will appear after queries are processed."
                />
              ) : (
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={latencyData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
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
                        {latencyData.map((entry) => (
                          <Cell key={entry.name} fill={entry.fill} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </div>

          {/* Time-series notice (no fabricated data) */}
          <div className="rounded-xl border border-slate-800/90 bg-slate-900/60 p-5">
            <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h2 className="text-sm font-semibold text-slate-200">
                  Query Activity Over Time
                </h2>
                <p className="mt-1 text-xs text-slate-400">
                  The backend <code className="text-indigo-300">/api/cache/stats</code> endpoint
                  exposes aggregate session counters and does not currently store historical
                  time-series buckets. No synthetic timeline data is generated.
                </p>
              </div>
              <Link
                to="/analytics"
                className="shrink-0 text-xs font-medium text-indigo-400 hover:text-indigo-300"
              >
                View full analytics →
              </Link>
            </div>
            <p className="mt-3 border-t border-slate-800/80 pt-3 text-[11px] text-slate-500">
              {stats.methodology}
            </p>
          </div>
        </>
      ) : null}
    </div>
  );
}
