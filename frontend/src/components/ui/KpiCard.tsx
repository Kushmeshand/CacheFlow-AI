import type { ReactNode } from 'react';

interface KpiCardProps {
  label: string;
  value: string | number;
  subtitle?: string;
  kind: 'measured' | 'estimated';
  icon?: ReactNode;
  accent?: 'default' | 'emerald' | 'amber' | 'indigo' | 'cyan';
}

const ACCENT_MAP: Record<NonNullable<KpiCardProps['accent']>, string> = {
  default: 'text-slate-100',
  emerald: 'text-emerald-400',
  amber: 'text-amber-300',
  indigo: 'text-indigo-300',
  cyan: 'text-cyan-300',
};

export function KpiCard({
  label,
  value,
  subtitle,
  kind,
  icon,
  accent = 'default',
}: KpiCardProps) {
  return (
    <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4 transition-colors hover:border-slate-700/90">
      <div className="flex items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <span className="text-xs font-medium tracking-wide text-slate-400">{label}</span>
            <span
              className={
                kind === 'measured'
                  ? 'rounded-full border border-cyan-500/25 bg-cyan-500/10 px-2 py-0.5 text-[10px] font-medium text-cyan-300'
                  : 'rounded-full border border-violet-500/25 bg-violet-500/10 px-2 py-0.5 text-[10px] font-medium text-violet-300'
              }
            >
              {kind === 'measured' ? 'Measured' : 'Estimated'}
            </span>
          </div>
          <p className={`text-2xl font-semibold tracking-tight ${ACCENT_MAP[accent]}`}>{value}</p>
        </div>
        {icon && (
          <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-2 text-slate-400">
            {icon}
          </div>
        )}
      </div>
      {subtitle && <p className="mt-2 text-xs text-slate-500">{subtitle}</p>}
    </div>
  );
}
