import { AlertCircle, Check, Copy, Database, Inbox, RefreshCw } from "lucide-react";
import { useState } from "react";
import { copyToClipboard } from "../lib/api";
import type { OptimizationDecision, ProvenanceTag, QualityStatus } from "../lib/types";

const PROVENANCE_STYLES: Record<ProvenanceTag, { cls: string; tip: string }> = {
  MEASURED: {
    cls: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
    tip: "Directly observed from a real workload run, hardware API, or live server endpoint.",
  },
  SIMULATED: {
    cls: "border-amber-500/30 bg-amber-500/10 text-amber-300",
    tip: "Produced by synthetic generators, mocks, or deterministic test fixtures.",
  },
  ESTIMATED: {
    cls: "border-sky-500/30 bg-sky-500/10 text-sky-300",
    tip: "Derived via analytical formulas or approximations from measured or known inputs.",
  },
  THEORETICAL: {
    cls: "border-indigo-400/30 bg-indigo-400/10 text-indigo-300",
    tip: "Hardware specification sheet or theoretical limit value.",
  },
  UNAVAILABLE: {
    cls: "border-slate-600/50 bg-slate-800/70 text-slate-400",
    tip: "Required signal could not be collected, verified, or safely attributed.",
  },
};

export function ProvenanceBadge({ tag }: { tag: ProvenanceTag }) {
  const style = PROVENANCE_STYLES[tag] ?? PROVENANCE_STYLES.UNAVAILABLE;
  return (
    <span
      title={style.tip}
      aria-label={`Provenance: ${tag}`}
      className={`inline-flex shrink-0 items-center rounded border px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-wider ${style.cls}`}
    >
      {tag}
    </span>
  );
}

export function UnavailableMetric({
  label,
  unit,
  reason,
}: {
  label: string;
  unit?: string;
  reason?: string;
}) {
  return (
    <div className="flex flex-col justify-between rounded-lg border border-border bg-panel p-4">
      <div className="flex items-start justify-between gap-2">
        <span className="text-xs font-medium text-slate-400">{label}</span>
        <ProvenanceBadge tag="UNAVAILABLE" />
      </div>
      <div className="mt-3 flex items-baseline gap-1.5">
        <span className="font-mono text-lg font-medium text-slate-500">UNAVAILABLE</span>
        {unit && <span className="text-xs text-slate-500">{unit}</span>}
      </div>
      {reason && <p className="mt-1.5 text-[11px] leading-snug text-slate-500">{reason}</p>}
    </div>
  );
}

export function MetricCard({
  label,
  value,
  unit,
  provenance,
  subtitle,
  tooltip,
}: {
  label: string;
  value: string | number | null | undefined;
  unit?: string;
  provenance: ProvenanceTag;
  subtitle?: string;
  tooltip?: string;
}) {
  if (provenance === "UNAVAILABLE" || value === null || value === undefined) {
    return <UnavailableMetric label={label} unit={unit} reason={subtitle ?? tooltip} />;
  }
  return (
    <div
      title={tooltip}
      className="flex flex-col justify-between rounded-lg border border-border bg-panel p-4"
    >
      <div className="flex items-start justify-between gap-2">
        <span className="text-xs font-medium text-slate-400">{label}</span>
        <ProvenanceBadge tag={provenance} />
      </div>
      <div className="mt-3 flex items-baseline gap-1.5">
        <span className="tabular-nums font-mono text-2xl font-semibold text-slate-100">
          {value}
        </span>
        {unit && <span className="font-mono text-xs text-slate-400">{unit}</span>}
      </div>
      {subtitle && <p className="mt-1.5 text-[11px] leading-snug text-slate-500">{subtitle}</p>}
    </div>
  );
}

const DECISION_STYLES: Record<OptimizationDecision, string> = {
  OPTIMIZATION_ACCEPTED: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
  QUALITY_REJECTED: "border-rose-500/40 bg-rose-500/15 text-rose-300",
  QUALITY_UNVERIFIED: "border-amber-500/40 bg-amber-500/15 text-amber-300",
  PERFORMANCE_REGRESSED: "border-rose-500/30 bg-rose-500/10 text-rose-300",
  CONFIG_MISMATCH: "border-orange-500/40 bg-orange-500/15 text-orange-300",
  EXPERIMENT_FAILED: "border-rose-600/40 bg-rose-600/15 text-rose-200",
  INCONCLUSIVE: "border-slate-500/40 bg-slate-700/40 text-slate-200",
  NEUTRAL: "border-slate-600/40 bg-slate-800/60 text-slate-300",
};

const QUALITY_STYLES: Record<QualityStatus, string> = {
  VERIFIED: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
  DEGRADED: "border-rose-500/30 bg-rose-500/10 text-rose-300",
  INCONCLUSIVE: "border-slate-500/30 bg-slate-700/40 text-slate-300",
  UNVERIFIED: "border-amber-500/30 bg-amber-500/10 text-amber-300",
};

export function ExperimentStatus({
  decision,
  qualityStatus,
}: {
  decision?: OptimizationDecision | string;
  qualityStatus?: QualityStatus;
}) {
  const dStyle =
    decision && decision in DECISION_STYLES
      ? DECISION_STYLES[decision as OptimizationDecision]
      : "border-slate-600/40 bg-slate-800/60 text-slate-300";

  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {decision && (
        <span
          className={`inline-flex items-center rounded border px-2 py-0.5 font-mono text-[11px] font-medium ${dStyle}`}
        >
          {decision}
        </span>
      )}
      {qualityStatus && (
        <span
          className={`inline-flex items-center rounded border px-1.5 py-0.5 font-mono text-[10px] font-medium ${QUALITY_STYLES[qualityStatus]}`}
        >
          QUALITY: {qualityStatus}
        </span>
      )}
    </div>
  );
}

export function LoadingSkeleton({ rows = 3 }: { rows?: number }) {
  return (
    <div className="space-y-3" role="status" aria-label="Loading">
      {Array.from({ length: rows }).map((_, i) => (
        <div
          key={i}
          className="h-12 w-full animate-pulse rounded-lg border border-border bg-slate-800/40"
        />
      ))}
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-start gap-2 rounded-lg border border-dashed border-border bg-panel p-6">
      <div className="flex items-center gap-2 text-slate-200">
        <Inbox className="h-4 w-4 text-slate-500" aria-hidden="true" />
        <h3 className="text-sm font-medium">{title}</h3>
      </div>
      <p className="max-w-2xl text-xs leading-relaxed text-slate-400">{description}</p>
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}

export function ErrorState({
  title = "Failed to load data",
  message,
  onRetry,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex flex-col items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-500/5 p-5"
    >
      <div className="flex items-center gap-2 text-rose-300">
        <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
        <h3 className="text-sm font-medium">{title}</h3>
      </div>
      <p className="text-xs text-rose-200/80">{message}</p>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="mt-1 inline-flex items-center gap-1.5 rounded border border-border bg-panel px-2.5 py-1 text-xs font-medium text-slate-200 hover:bg-slate-800"
        >
          <RefreshCw className="h-3 w-3" aria-hidden="true" />
          Retry
        </button>
      )}
    </div>
  );
}

export function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);

  async function handleClick() {
    const ok = await copyToClipboard(text);
    if (ok) {
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    }
  }

  return (
    <button
      type="button"
      onClick={() => void handleClick()}
      aria-label={label}
      className="inline-flex items-center gap-1.5 rounded border border-border bg-slate-900 px-2.5 py-1 font-mono text-[11px] text-slate-300 transition-colors hover:border-slate-500 hover:text-slate-100"
    >
      {copied ? (
        <>
          <Check className="h-3 w-3 text-emerald-400" aria-hidden="true" />
          Copied
        </>
      ) : (
        <>
          <Copy className="h-3 w-3" aria-hidden="true" />
          {label}
        </>
      )}
    </button>
  );
}

export function SectionHeader({
  title,
  subtitle,
  right,
}: {
  title: string;
  subtitle?: string;
  right?: React.ReactNode;
}) {
  return (
    <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
      <div>
        <h2 className="text-xl font-semibold tracking-tight text-slate-100">{title}</h2>
        {subtitle && <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>}
      </div>
      {right && <div className="flex flex-wrap items-center gap-2">{right}</div>}
    </div>
  );
}

export function Panel({
  title,
  subtitle,
  right,
  children,
  className = "",
}: {
  title?: string;
  subtitle?: string;
  right?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section className={`rounded-lg border border-border bg-panel p-4 ${className}`}>
      {(title || right) && (
        <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
          <div>
            {title && (
              <h3 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                <Database className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
                {title}
              </h3>
            )}
            {subtitle && <p className="mt-0.5 text-[11px] text-slate-500">{subtitle}</p>}
          </div>
          {right}
        </div>
      )}
      {children}
    </section>
  );
}
