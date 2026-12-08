import { useCallback, useEffect, useState } from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import {
  BarChart3,
  Cpu,
  Database,
  LayoutDashboard,
  Menu,
  RefreshCw,
  Settings as SettingsIcon,
  Sparkles,
  X,
} from 'lucide-react';
import { API_BASE_URL, cacheFlowApi } from '../api/client';
import type { HealthResponse } from '../types/api';

export interface AppOutletContext {
  health: HealthResponse | null;
  healthError: string | null;
  refreshHealth: () => Promise<void>;
}

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard, end: true },
  { to: '/playground', label: 'Query Playground', icon: Sparkles, end: false },
  { to: '/entries', label: 'Cache Entries', icon: Database, end: false },
  { to: '/analytics', label: 'Analytics', icon: BarChart3, end: false },
  { to: '/settings', label: 'Settings', icon: SettingsIcon, end: false },
];

export function Layout() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [checkingHealth, setCheckingHealth] = useState(false);

  const refreshHealth = useCallback(async () => {
    setCheckingHealth(true);
    try {
      const data = await cacheFlowApi.getHealth();
      setHealth(data);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : 'Backend unreachable');
    } finally {
      setCheckingHealth(false);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
    const timer = window.setInterval(() => {
      void refreshHealth();
    }, 15000);
    return () => window.clearInterval(timer);
  }, [refreshHealth]);

  const statusMeta = (() => {
    if (health && health.redis_connected) {
      return {
        dot: 'bg-emerald-400',
        badge: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300',
        label: 'Backend & Redis Online',
        detail: `${health.default_model} · ${health.faiss_index_size} FAISS vectors`,
      };
    }
    if (health && !health.redis_connected) {
      return {
        dot: 'bg-amber-400',
        badge: 'border-amber-500/30 bg-amber-500/10 text-amber-200',
        label: 'Redis Disconnected',
        detail: health.redis_error ?? 'Backend online, Redis unavailable',
      };
    }
    return {
      dot: 'bg-rose-400',
      badge: 'border-rose-500/30 bg-rose-500/10 text-rose-200',
      label: 'Backend Unreachable',
      detail: healthError ?? API_BASE_URL,
    };
  })();

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between bg-slate-950 px-4 py-5">
      <div className="space-y-6">
        {/* Brand */}
        <div className="flex items-center justify-between px-1">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-indigo-500/30 bg-gradient-to-br from-indigo-500/25 via-indigo-600/15 to-cyan-500/20 text-indigo-300 shadow-sm">
              <Cpu className="h-5 w-5" />
            </div>
            <div>
              <span className="block text-sm font-semibold tracking-tight text-slate-100">
                CacheFlow AI
              </span>
              <span className="block text-[11px] text-slate-400">
                Semantic Caching &amp; LLM Optimization
              </span>
            </div>
          </div>
          <button
            type="button"
            aria-label="Close navigation menu"
            onClick={() => setMobileMenuOpen(false)}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 lg:hidden"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Navigation */}
        <nav aria-label="Primary Navigation" className="space-y-1">
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              onClick={() => setMobileMenuOpen(false)}
              className={({ isActive }) =>
                [
                  'flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors',
                  isActive
                    ? 'border border-indigo-500/30 bg-indigo-500/15 text-indigo-200'
                    : 'border border-transparent text-slate-400 hover:bg-slate-900 hover:text-slate-200',
                ].join(' ')
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
      </div>

      {/* Backend Connection Status */}
      <div className="space-y-3 rounded-xl border border-slate-800/90 bg-slate-900/70 p-3.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
            Backend Status
          </span>
          <button
            type="button"
            onClick={() => void refreshHealth()}
            disabled={checkingHealth}
            aria-label="Refresh backend status"
            className="rounded-md p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-200 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${checkingHealth ? 'animate-spin' : ''}`} />
          </button>
        </div>
        <div
          className={`inline-flex w-full items-center gap-2 rounded-lg border px-2.5 py-1.5 text-xs font-medium ${statusMeta.badge}`}
        >
          <span className={`h-2 w-2 shrink-0 rounded-full ${statusMeta.dot}`} />
          <span className="truncate">{statusMeta.label}</span>
        </div>
        <p className="truncate text-[11px] text-slate-500" title={statusMeta.detail}>
          {statusMeta.detail}
        </p>
        <p className="truncate font-mono text-[10px] text-slate-600">{API_BASE_URL}</p>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[#060a13] text-slate-100">
      {/* Desktop Fixed Sidebar */}
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-68 border-r border-slate-800/80 lg:block">
        {sidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-950/75 backdrop-blur-xs"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative z-50 w-72 border-r border-slate-800 bg-slate-950">
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main Content Wrapper */}
      <div className="flex min-h-screen flex-col lg:pl-68">
        {/* Top Mobile/Context Header */}
        <header className="sticky top-0 z-20 flex items-center justify-between border-b border-slate-800/80 bg-slate-950/90 px-4 py-3 backdrop-blur-md lg:px-8">
          <div className="flex items-center gap-3">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileMenuOpen(true)}
              className="rounded-lg border border-slate-800 bg-slate-900 p-2 text-slate-300 hover:bg-slate-800 lg:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="lg:hidden">
              <span className="text-sm font-semibold text-slate-100">CacheFlow AI</span>
            </div>
            <div className="hidden items-center gap-2 text-xs text-slate-400 lg:flex">
              <span className="font-medium text-slate-300">Semantic Cache Engine</span>
              <span>·</span>
              <span>FAISS IndexFlatIP + Redis TTL + Gemini</span>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <div
              className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium ${statusMeta.badge}`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${statusMeta.dot}`} />
              <span className="hidden sm:inline">{statusMeta.label}</span>
              <span className="sm:hidden">{health?.redis_connected ? 'Online' : 'Offline'}</span>
            </div>
          </div>
        </header>

        <main className="flex-1 px-4 py-6 lg:px-8">
          <div className="mx-auto max-w-7xl">
            <Outlet context={{ health, healthError, refreshHealth } satisfies AppOutletContext} />
          </div>
        </main>
      </div>
    </div>
  );
}
