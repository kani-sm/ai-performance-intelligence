import { useQuery } from "@tanstack/react-query";
import { ArrowRight, RefreshCw } from "lucide-react";
import {
  EmptyState,
  ErrorState,
  ExperimentStatus,
  LoadingSkeleton,
  MetricCard,
  Panel,
  ProvenanceBadge,
  SectionHeader,
} from "../components/primitives";
import { DiagnosticEvidence } from "../components/data-views";
import {
  fetchBenchmarkDiagnostics,
  fetchBenchmarkMetrics,
  fetchBenchmarks,
  fetchHardware,
  fetchHealth,
  fetchOutcomes,
  fetchReadiness,
  formatNumeric,
  latestMetric,
} from "../lib/api";

export function OverviewPage({
  onOpenBenchmark,
  onOpenExperiments,
}: {
  onOpenBenchmark: (benchmarkId: string) => void;
  onOpenExperiments: () => void;
}) {
  const healthQ = useQuery({ queryKey: ["health"], queryFn: fetchHealth });
  const readyQ = useQuery({ queryKey: ["ready"], queryFn: fetchReadiness });
  const hardwareQ = useQuery({ queryKey: ["hardware"], queryFn: fetchHardware });
  const benchmarksQ = useQuery({
    queryKey: ["benchmarks", "overview"],
    queryFn: () => fetchBenchmarks({ limit: 10, offset: 0 }),
  });
  const outcomesQ = useQuery({ queryKey: ["outcomes"], queryFn: fetchOutcomes });

  const latestRun = benchmarksQ.data?.items[0] ?? null;

  const ttftQ = useQuery({
    queryKey: ["metric-latest", latestRun?.id, "client_ttft_mean_ms"],
    queryFn: () => fetchBenchmarkMetrics(latestRun!.id, { metric_name: "client_ttft_mean_ms", limit: 5 }),
    enabled: Boolean(latestRun?.id),
  });
  const tpotQ = useQuery({
    queryKey: ["metric-latest", latestRun?.id, "client_tpot_mean_ms"],
    queryFn: () => fetchBenchmarkMetrics(latestRun!.id, { metric_name: "client_tpot_mean_ms", limit: 5 }),
    enabled: Boolean(latestRun?.id),
  });
  const tpsQ = useQuery({
    queryKey: ["metric-latest", latestRun?.id, "output_tokens_per_sec"],
    queryFn: () => fetchBenchmarkMetrics(latestRun!.id, { metric_name: "output_tokens_per_sec", limit: 5 }),
    enabled: Boolean(latestRun?.id),
  });
  const p95Q = useQuery({
    queryKey: ["metric-latest", latestRun?.id, "request_latency_seconds.p95"],
    queryFn: () => fetchBenchmarkMetrics(latestRun!.id, { metric_name: "request_latency_seconds.p95", limit: 5 }),
    enabled: Boolean(latestRun?.id),
  });
  const smQ = useQuery({
    queryKey: ["metric-latest", latestRun?.id, "gpu_sm_utilization_pct"],
    queryFn: () => fetchBenchmarkMetrics(latestRun!.id, { metric_name: "gpu_sm_utilization_pct", limit: 20 }),
    enabled: Boolean(latestRun?.id),
  });
  const vramQ = useQuery({
    queryKey: ["metric-latest", latestRun?.id, "gpu_vram_used_mib"],
    queryFn: () => fetchBenchmarkMetrics(latestRun!.id, { metric_name: "gpu_vram_used_mib", limit: 20 }),
    enabled: Boolean(latestRun?.id),
  });
  const diagQ = useQuery({
    queryKey: ["benchmark-diagnostics", latestRun?.id],
    queryFn: () => fetchBenchmarkDiagnostics(latestRun!.id),
    enabled: Boolean(latestRun?.id),
  });

  const ttft = latestMetric(ttftQ.data?.items, "client_ttft_mean_ms");
  const tpot = latestMetric(tpotQ.data?.items, "client_tpot_mean_ms");
  const tps = latestMetric(tpsQ.data?.items, "output_tokens_per_sec");
  const p95 = latestMetric(p95Q.data?.items, "request_latency_seconds.p95");
  const smUtil = latestMetric(smQ.data?.items, "gpu_sm_utilization_pct");
  const vram = latestMetric(vramQ.data?.items, "gpu_vram_used_mib");
  const metricsQ = tpsQ;

  const hw = hardwareQ.data?.items[0] ?? null;
  const latestOutcome = outcomesQ.data?.items[0] ?? null;
  const detectedFindings = (diagQ.data?.assessments ?? []).filter(
    (a) => a.finding.status === "DETECTED",
  );
  const insufficientFindings = (diagQ.data?.assessments ?? []).filter(
    (a) => a.finding.status === "INSUFFICIENT_EVIDENCE",
  );

  function refreshAll() {
    void healthQ.refetch();
    void readyQ.refetch();
    void hardwareQ.refetch();
    void benchmarksQ.refetch();
    void outcomesQ.refetch();
    if (latestRun) {
      void ttftQ.refetch();
      void tpotQ.refetch();
      void tpsQ.refetch();
      void p95Q.refetch();
      void smQ.refetch();
      void vramQ.refetch();
      void diagQ.refetch();
    }
  }

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Overview"
        subtitle="System readiness, latest real benchmark evidence, active diagnostics, and latest optimization outcome."
        right={
          <button
            type="button"
            onClick={refreshAll}
            className="inline-flex items-center gap-1.5 rounded border border-border bg-panel px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            Refresh
          </button>
        }
      />

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-lg border border-border bg-panel p-4">
          <div className="text-xs font-medium text-slate-400">API / Database</div>
          {healthQ.isLoading ? (
            <div className="mt-2 h-6 w-24 animate-pulse rounded bg-slate-800" />
          ) : healthQ.isError ? (
            <p className="mt-2 text-xs font-medium text-rose-300">Backend API unreachable</p>
          ) : (
            <div className="mt-2 space-y-1">
              <div className="flex items-center gap-2">
                <span className="h-2 w-2 rounded-full bg-emerald-400" aria-hidden="true" />
                <span className="font-mono text-sm font-semibold text-slate-100">
                  {healthQ.data?.version}
                </span>
              </div>
              <div className="font-mono text-[11px] text-slate-400">
                DB: {healthQ.data?.database_status} · Ready:{" "}
                {readyQ.data?.status ?? (readyQ.isError ? "not_ready" : "checking")}
              </div>
            </div>
          )}
        </div>

        <div className="rounded-lg border border-border bg-panel p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-slate-400">Hardware Environment</span>
            {hw && <ProvenanceBadge tag={hw.hardware_spec_provenance} />}
          </div>
          {hw ? (
            <div className="mt-2">
              <div className="font-mono text-sm font-semibold text-slate-100">{hw.gpu_model}</div>
              <div className="mt-0.5 truncate font-mono text-[11px] text-slate-500">
                {hw.gpu_uuid ?? "UUID unavailable"}
              </div>
            </div>
          ) : (
            <div className="mt-2 font-mono text-sm text-slate-500">UNAVAILABLE</div>
          )}
        </div>

        <div className="rounded-lg border border-border bg-panel p-4">
          <div className="text-xs font-medium text-slate-400">Captured Benchmarks</div>
          <div className="tabular-nums mt-2 font-mono text-2xl font-semibold text-slate-100">
            {benchmarksQ.data?.total ?? "—"}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">Persisted runs in database</div>
        </div>

        <div className="rounded-lg border border-border bg-panel p-4">
          <div className="text-xs font-medium text-slate-400">Latest Benchmark</div>
          {latestRun ? (
            <div className="mt-2">
              <button
                type="button"
                onClick={() => onOpenBenchmark(latestRun.id)}
                className="inline-flex max-w-full items-center gap-1 font-mono text-xs font-semibold text-sky-300 hover:underline"
              >
                <span className="truncate">{latestRun.id}</span>
                <ArrowRight className="h-3 w-3 shrink-0" aria-hidden="true" />
              </button>
              <div className="mt-0.5 truncate text-[11px] text-slate-500">
                {latestRun.model_name ?? "—"} · vLLM {latestRun.vllm_version ?? "unknown"}
              </div>
            </div>
          ) : (
            <div className="mt-2 text-xs text-slate-500">None yet</div>
          )}
        </div>
      </div>

      {benchmarksQ.isError && (
        <ErrorState
          title="Could not load benchmarks"
          message={benchmarksQ.error instanceof Error ? benchmarksQ.error.message : "Request failed"}
          onRetry={() => void benchmarksQ.refetch()}
        />
      )}

      <Panel
        title="Latest Benchmark Telemetry Snapshot"
        subtitle={
          latestRun
            ? `Derived strictly from persisted MetricSamples for ${latestRun.id}`
            : "No benchmark selected"
        }
      >
        {metricsQ.isLoading ? (
          <LoadingSkeleton rows={2} />
        ) : (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            <MetricCard
              label="Client TTFT (mean)"
              value={ttft?.value !== null && ttft?.value !== undefined ? formatNumeric(ttft.value) : null}
              unit={ttft?.unit ?? "ms"}
              provenance={ttft?.provenance ?? "UNAVAILABLE"}
              subtitle={
                ttft?.provenance === "UNAVAILABLE"
                  ? "Not captured (non-streaming benchmark)"
                  : undefined
              }
            />
            <MetricCard
              label="Client TPOT (mean)"
              value={tpot?.value !== null && tpot?.value !== undefined ? formatNumeric(tpot.value) : null}
              unit={tpot?.unit ?? "ms"}
              provenance={tpot?.provenance ?? "UNAVAILABLE"}
              subtitle={
                tpot?.provenance === "UNAVAILABLE"
                  ? "Not captured (non-streaming benchmark)"
                  : undefined
              }
            />
            <MetricCard
              label="Output Throughput"
              value={tps?.value !== null && tps?.value !== undefined ? formatNumeric(tps.value) : null}
              unit={tps?.unit ?? "tokens/s"}
              provenance={tps?.provenance ?? "UNAVAILABLE"}
            />
            <MetricCard
              label="End-to-End Latency P95"
              value={p95?.value !== null && p95?.value !== undefined ? formatNumeric(p95.value) : null}
              unit={p95?.unit ?? "seconds"}
              provenance={p95?.provenance ?? "UNAVAILABLE"}
            />
            <MetricCard
              label="GPU SM Utilization"
              value={
                smUtil?.value !== null && smUtil?.value !== undefined ? formatNumeric(smUtil.value, 1) : null
              }
              unit={smUtil?.unit ?? "%"}
              provenance={smUtil?.provenance ?? "UNAVAILABLE"}
              subtitle="Compute engine activity %"
            />
            <MetricCard
              label="VRAM Allocated"
              value={
                vram?.value !== null && vram?.value !== undefined ? formatNumeric(vram.value, 0) : null
              }
              unit={vram?.unit ?? "MiB"}
              provenance={vram?.provenance ?? "UNAVAILABLE"}
              subtitle="Capacity usage, not bandwidth"
            />
          </div>
        )}
      </Panel>

      <div className="grid gap-4 lg:grid-cols-2">
        <Panel
          title="Active Diagnostic Findings"
          subtitle={`${detectedFindings.length} detected on latest benchmark`}
        >
          {diagQ.isLoading ? (
            <LoadingSkeleton rows={2} />
          ) : detectedFindings.length === 0 ? (
            <EmptyState
              title="No active detected findings"
              description="Either no benchmark is selected or no diagnostic rule triggered on the latest run."
            />
          ) : (
            <div className="space-y-3">
              {detectedFindings.map((a) => (
                <DiagnosticEvidence
                  key={a.rule_id}
                  finding={a.finding}
                  confidence={a.categorical_confidence}
                  onInspectRun={onOpenBenchmark}
                />
              ))}
            </div>
          )}
        </Panel>

        <div className="space-y-4">
          <Panel
            title="INSUFFICIENT_EVIDENCE Alerts"
            subtitle={`${insufficientFindings.length} rules cannot conclude without additional signals`}
          >
            {diagQ.isLoading ? (
              <LoadingSkeleton rows={2} />
            ) : insufficientFindings.length === 0 ? (
              <p className="text-xs text-slate-400">All diagnostic rules had required signals.</p>
            ) : (
              <ul className="space-y-2">
                {insufficientFindings.map((a) => (
                  <li
                    key={a.rule_id}
                    className="rounded border border-border bg-canvas/60 px-3 py-2 text-xs"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono font-medium text-slate-200">
                        {a.finding.category}
                      </span>
                      <ProvenanceBadge tag="UNAVAILABLE" />
                    </div>
                    <p className="mt-1 text-[11px] text-slate-400">
                      {a.finding.suggested_next_measurement ?? a.finding.explanation}
                    </p>
                  </li>
                ))}
              </ul>
            )}
          </Panel>

          <Panel
            title="Latest Optimization Comparison"
            right={
              <button
                type="button"
                onClick={onOpenExperiments}
                className="inline-flex items-center gap-1 rounded border border-border px-2 py-0.5 text-[11px] text-sky-300 hover:bg-slate-800"
              >
                Open Experiments
                <ArrowRight className="h-3 w-3" aria-hidden="true" />
              </button>
            }
          >
            {latestOutcome ? (
              <div className="space-y-2">
                <ExperimentStatus
                  decision={latestOutcome.final_decision}
                  qualityStatus={latestOutcome.quality_status}
                />
                <p className="font-mono text-[11px] text-slate-400">
                  Outcome {latestOutcome.id.slice(0, 12)}… · Perf:{" "}
                  {latestOutcome.statistical_comparison_json.performance_summary ?? "UNKNOWN"}
                </p>
              </div>
            ) : (
              <EmptyState
                title="No optimization outcome recorded"
                description="Run a controlled baseline vs. candidate experiment with quality gating to populate outcomes."
              />
            )}
          </Panel>
        </div>
      </div>
    </div>
  );
}
