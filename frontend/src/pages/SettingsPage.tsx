import { type FormEvent, useCallback, useEffect, useState } from 'react';
import { Cpu, Layers, Save, Sliders } from 'lucide-react';
import { cacheFlowApi } from '../api/client';
import { StatusBanner } from '../components/ui/StatusBanner';
import type { CacheSettingsResponse } from '../types/api';

export function SettingsPage() {
  const [settings, setSettings] = useState<CacheSettingsResponse | null>(null);
  const [thresholdInput, setThresholdInput] = useState('0.85');
  const [ttlInput, setTtlInput] = useState('3600');
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const loadSettings = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await cacheFlowApi.getCacheSettings();
      setSettings(data);
      setThresholdInput(String(data.similarity_threshold));
      setTtlInput(String(data.ttl_seconds));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load cache settings.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadSettings();
  }, [loadSettings]);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setSuccess(null);

    const parsedThreshold = Number(thresholdInput);
    const parsedTtl = Number(ttlInput);

    if (Number.isNaN(parsedThreshold) || parsedThreshold < 0 || parsedThreshold > 1) {
      setError('Similarity threshold must be between 0.0 and 1.0.');
      return;
    }
    if (!Number.isInteger(parsedTtl) || parsedTtl < 1) {
      setError('Cache TTL must be a positive whole number of seconds (>= 1).');
      return;
    }

    setSaving(true);
    try {
      const updated = await cacheFlowApi.updateCacheSettings({
        similarity_threshold: parsedThreshold,
        ttl_seconds: parsedTtl,
      });
      setSettings(updated);
      setThresholdInput(String(updated.similarity_threshold));
      setTtlInput(String(updated.ttl_seconds));
      setSuccess('Cache settings updated and active for subsequent queries.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update cache settings.');
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Settings</h1>
        <p className="mt-1 text-sm text-slate-400">
          Tune semantic matching strictness and Redis expiration TTL without restarting the backend.
        </p>
      </div>

      {error && <StatusBanner variant="error" title="Settings error" message={error} />}
      {success && <StatusBanner variant="success" title="Settings saved" message={success} />}

      {loading && !settings ? (
        <div className="h-64 animate-pulse rounded-xl border border-slate-800/80 bg-slate-900/50" />
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Mutable Configuration Form */}
          <form
            onSubmit={handleSubmit}
            className="space-y-5 rounded-xl border border-slate-800/90 bg-slate-900/75 p-5 lg:col-span-7"
          >
            <div className="flex items-center gap-2 border-b border-slate-800 pb-3">
              <Sliders className="h-4 w-4 text-indigo-400" />
              <h2 className="text-sm font-semibold text-slate-100">Runtime Cache Parameters</h2>
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <label
                  htmlFor="similarity-threshold-input"
                  className="text-xs font-medium text-slate-300"
                >
                  Cosine Similarity Threshold
                </label>
                <span className="font-mono text-xs text-indigo-300">
                  {Number.isNaN(Number(thresholdInput))
                    ? '—'
                    : Number(thresholdInput).toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min="0"
                max="1"
                step="0.01"
                aria-label="Similarity threshold slider"
                value={Number.isNaN(Number(thresholdInput)) ? 0.85 : Number(thresholdInput)}
                onChange={(e) => setThresholdInput(e.target.value)}
                className="w-full accent-indigo-500"
              />
              <input
                id="similarity-threshold-input"
                type="number"
                min="0"
                max="1"
                step="0.01"
                value={thresholdInput}
                onChange={(e) => setThresholdInput(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-indigo-500 focus:outline-none"
              />
              <p className="text-[11px] text-slate-400">
                Higher values (e.g. 0.85–0.95) enforce stricter semantic matches; lower values allow
                broader paraphrased hits.
              </p>
            </div>

            <div className="space-y-2">
              <label htmlFor="ttl-seconds-input" className="block text-xs font-medium text-slate-300">
                Default Cache TTL (seconds)
              </label>
              <input
                id="ttl-seconds-input"
                type="number"
                min="1"
                step="1"
                value={ttlInput}
                onChange={(e) => setTtlInput(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-indigo-500 focus:outline-none"
              />
              <div className="flex flex-wrap gap-2">
                {[
                  { label: '5 min (300s)', value: '300' },
                  { label: '1 hour (3600s)', value: '3600' },
                  { label: '24 hours (86400s)', value: '86400' },
                ].map((preset) => (
                  <button
                    key={preset.value}
                    type="button"
                    onClick={() => setTtlInput(preset.value)}
                    className="rounded-md border border-slate-800 bg-slate-950 px-2.5 py-1 text-[11px] text-slate-300 hover:border-indigo-500/40 hover:text-indigo-200"
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>

            <button
              type="submit"
              disabled={saving}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-60"
            >
              <Save className="h-4 w-4" />
              {saving ? 'Saving Settings...' : 'Save Settings'}
            </button>
          </form>

          {/* Read-only System Configuration */}
          <div className="space-y-4 rounded-xl border border-slate-800/90 bg-slate-900/75 p-5 lg:col-span-5">
            <div className="flex items-center gap-2 border-b border-slate-800 pb-3">
              <Cpu className="h-4 w-4 text-cyan-400" />
              <h2 className="text-sm font-semibold text-slate-100">Active Engine Configuration</h2>
            </div>

            {settings && (
              <div className="space-y-3">
                <div className="rounded-lg border border-slate-800/80 bg-slate-950/70 p-3">
                  <span className="block text-[11px] text-slate-400">Embedding Provider &amp; Model</span>
                  <span className="mt-0.5 block font-mono text-sm text-slate-100">
                    {settings.embedding_provider ?? 'gemini'} / {settings.embedding_model} (
                    {settings.embedding_dimension ?? 768}-d)
                  </span>
                </div>
                <div className="rounded-lg border border-slate-800/80 bg-slate-950/70 p-3">
                  <span className="block text-[11px] text-slate-400">Default Gemini Model</span>
                  <span className="mt-0.5 block font-mono text-sm text-slate-100">
                    {settings.default_model}
                  </span>
                </div>
                <div className="rounded-lg border border-slate-800/80 bg-slate-950/70 p-3">
                  <span className="block text-[11px] text-slate-400">Default Namespace</span>
                  <span className="mt-0.5 flex items-center gap-1.5 font-mono text-sm text-slate-100">
                    <Layers className="h-3.5 w-3.5 text-indigo-400" />
                    {settings.default_namespace}
                  </span>
                </div>
              </div>
            )}

            <p className="text-[11px] leading-relaxed text-slate-500">
              API keys and Redis credentials remain strictly server-side in backend environment
              variables and are never exposed to browser clients.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
