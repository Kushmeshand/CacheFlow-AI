import { AlertCircle, CheckCircle2, Info, RefreshCw } from 'lucide-react';

interface StatusBannerProps {
  variant: 'error' | 'warning' | 'success' | 'info';
  title: string;
  message: string;
  onRetry?: () => void;
  retryLabel?: string;
}

const STYLES = {
  error: {
    container: 'border-rose-500/30 bg-rose-950/35 text-rose-200',
    icon: AlertCircle,
    iconColor: 'text-rose-400',
  },
  warning: {
    container: 'border-amber-500/30 bg-amber-950/30 text-amber-100',
    icon: AlertCircle,
    iconColor: 'text-amber-400',
  },
  success: {
    container: 'border-emerald-500/30 bg-emerald-950/30 text-emerald-100',
    icon: CheckCircle2,
    iconColor: 'text-emerald-400',
  },
  info: {
    container: 'border-indigo-500/30 bg-indigo-950/30 text-indigo-100',
    icon: Info,
    iconColor: 'text-indigo-400',
  },
};

export function StatusBanner({
  variant,
  title,
  message,
  onRetry,
  retryLabel = 'Retry',
}: StatusBannerProps) {
  const style = STYLES[variant];
  const Icon = style.icon;

  return (
    <div
      role={variant === 'error' ? 'alert' : 'status'}
      className={`flex flex-col gap-3 rounded-xl border p-4 sm:flex-row sm:items-center sm:justify-between ${style.container}`}
    >
      <div className="flex items-start gap-3">
        <Icon className={`mt-0.5 h-5 w-5 shrink-0 ${style.iconColor}`} />
        <div className="space-y-0.5 text-sm">
          <p className="font-medium">{title}</p>
          <p className="text-xs opacity-85">{message}</p>
        </div>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-white/10"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          {retryLabel}
        </button>
      )}
    </div>
  );
}
