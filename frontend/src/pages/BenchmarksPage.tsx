import { useQuery } from "@tanstack/react-query";
import { Download, RefreshCw } from "lucide-react";
import { useEffect, useState } from "react";
import { BenchmarkTable, DiagnosticEvidence, MetricChart } from "../components/data-views";
import {
  CopyButton,
  EmptyState,
  ErrorState,
  LoadingSkeleton,
  Panel,
  ProvenanceBadge,
  SectionHeader,
} from "../components/primitives";
import {
  downloadJsonFile,
  fetchBenchmarkDetail,
  fetchBenchmarkDiagnostics,
  fetchBenchmarkFindings,
  fetchBenchmarkMetrics,
  fetchBenchmarks,
  formatNumeric,
  latestMetric,
} from "../lib/api";

export function BenchmarksPage({ initialRunId }: { initialRunId?: string | null }) {
  const [configFilter, setConfigFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(initialRunId ?? null);
  const [metricsFilter, setMetricsFilter] = useState("");
  const [metricsProvFilter, setMetricsProvFilter] = useState("");
  const [metricsPage, setMetricsPage] = useState(0);

  useEffect(() => {
    if (initialRunId) setSelectedId(initialRunId);
  }, [initialRunId]);

  const listQ = useQuery({
    queryKey: ["benchmarks", configFilter, statusFilter],
    queryFn: () =>
      fetchBenchmarks({
        configuration_label: configFilter || undefined,
        status: statusFilter || undefined,
        limit: 100,
      }),
  });

  useEffect(() => {
    const first = listQ.data?.items[0];
    if (!selectedId && first) {
      setSelectedId(first.id);
    }
  }, [selectedId, listQ.data]);

  const detailQ = useQuery({
    queryKey: ["benchmark-detail", selectedId],
    queryFn: () => fetchBenchmarkDetail(selectedId!),
    enabled: Boolean(selectedId),
  });
  const metricsQ = useQuery({
    queryKey: ["benchmark-metrics", selectedId, metricsFilter, metricsProvFilter, metricsPage],
    queryFn: () =>
      fetchBenchmarkMetrics(selectedId!, {
        metric_name: metricsFilter || undefined,
        provenance: metricsProvFilter || undefined,
        limit: 25,
        offset: metricsPage * 25,
      }),
    enabled: Boolean(selectedId),
  });
  const summaryMetricsQ = useQuery({
    queryKey: ["benchmark-metrics-summary", selectedId],
    queryFn: async () => {
      const names = [
        "request_latency_seconds.p50",
        "request_latency_seconds.p95",
        "request_latency_seconds.p99",
        "request_latency_seconds.mean",
        "request_latency_seconds.median",
      ];
      const pages = await Promise.all(
        names.map((metric_name) => fetchBenchmarkMetrics(selectedId!, { metric_name, limit: 5 })),
      );
      return { items: pages.flatMap((p) => p.items) };
    },
    enabled: Boolean(selectedId),
  });
  const findingsQ = useQuery({
    queryKey: ["benchmark-findings", selectedId],
    queryFn: () => fetchBenchmarkFindings(selectedId!),
    enabled: Boolean(selectedId),
  });
  const diagQ = useQuery({
    queryKey: ["benchmark-diagnostics", selectedId],
    queryFn: () => fetchBenchmarkDiagnostics(selectedId!),
    enabled: Boolean(selectedId),
  });

  const detail = detailQ.data;
  const allSamples = summaryMetricsQ.data?.items ?? [];
  const latencyDist = (["p50", "p95", "p99", "mean", "median"] as const)
    .map((k) => {
      const s = latestMetric(allSamples, `request_latency_seconds.${k}`);
      return s && s.value !== null ? { label: k.toUpperCase(), value: Number(s.value.toFixed(2)) } : null;
    })
    .filter((x): x is { label: string; value: number } => x !== null);

  function handleDownloadReport() {
    if (!detail) return;
    downloadJsonFile(`${detail.id}_report.json`, {
      benchmark: detail,
      persisted_findings: findingsQ.data?.items ?? [],
      diagnostic_suite: diagQ.data ?? null,
    });
  }

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Benchmarks"
        subtitle="Inspect persisted benchmark trials, raw MetricSamples, latency distributions, environment snapshots, and evidence-linked findings."
        right={
          <button
            type="button"
            onClick={() => {
              void listQ.refetch();
              if (selectedId) {
                void detailQ.refetch();
                void metricsQ.refetch();
                void findingsQ.refetch();
              }
            }}
            className="inline-flex items-center gap-1.5 rounded border border-border bg-panel px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            Refresh
          </button>
        }
      />

      <div className="flex flex-wrap items-center gap-2">
        <label className="text-[11px] text-slate-400">
          Config
          <input
            type="text"
            value={configFilter}
            onChange={(e) => setConfigFilter(e.target.value)}
            placeholder="BASELINE / CANDIDATE"
            className="ml-1.5 rounded border border-border bg-panel px-2 py-1 font-mono text-xs text-slate-200 placeholder:text-slate-600 focus:border-accent focus:outline-none"
          />
        </label>
        <label className="text-[11px] text-slate-400">
          Status
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="ml-1.5 rounded border border-border bg-panel px-2 py-1 font-mono text-xs text-slate-200 focus:border-accent focus:outline-none"
          >
            <option value="">All</option>
            <option value="COMPLETED">COMPLETED</option>
            <option value="RUNNING">RUNNING</option>
            <option value="FAILED">FAILED</option>
            <option value="CANCELLED">CANCELLED</option>
          </select>
        </label>
      </div>

      {listQ.isLoading ? (
        <LoadingSkeleton rows={4} />
      ) : listQ.isError ? (
        <ErrorState
          message={listQ.error instanceof Error ? listQ.error.message : "Failed to load benchmarks"}
          onRetry={() => void listQ.refetch()}
        />
      ) : (
        <BenchmarkTable
          runs={listQ.data?.items ?? []}
          selectedId={selectedId}
          onSelect={(id) => {
            setSelectedId(id);
            setMetricsPage(0);
          }}
        />
      )}

      {selectedId && detailQ.isLoading && <LoadingSkeleton rows={4} />}

      {detail && (
        <div className="space-y-4">
          <Panel
            title={`Benchmark Detail — ${detail.id}`}
            subtitle={`Experiment: ${detail.experiment_id ?? "—"} · vLLM: ${detail.vllm_version ?? "UNAVAILABLE"} · Samples: ${detail.metric_sample_count} (${detail.unavailable_sample_count} UNAVAILABLE)`}
            right={
              <button
                type="button"
                onClick={handleDownloadReport}
                className="inline-flex items-center gap-1.5 rounded border border-border bg-slate-900 px-2.5 py-1 font-mono text-[11px] text-slate-200 hover:bg-slate-800"
              >
                <Download className="h-3 w-3" aria-hidden="true" />
                Export JSON Report
              </button>
            }
          >
            <div className="grid gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded border border-border bg-canvas/60 p-3">
                <div className="text-[10px] uppercase tracking-wider text-slate-500">Model</div>
                <div className="mt-1 font-mono text-slate-200">
                  {detail.model_spec?.model_name ?? "—"}
                </div>
                <div className="mt-0.5 font-mono text-[10px] text-slate-500">
                  Rev: {detail.model_revision ?? "UNAVAILABLE"}
                </div>
              </div>
              <div className="rounded border border-border bg-canvas/60 p-3">
                <div className="text-[10px] uppercase tracking-wider text-slate-500">Hardware</div>
                <div className="mt-1 font-mono text-slate-200">
                  {detail.hardware_profile?.gpu_model ?? "—"}
                </div>
                <div className="mt-0.5 truncate font-mono text-[10px] text-slate-500">
                  Host: {detail.collector_host_id ?? "UNAVAILABLE"}
                </div>
              </div>
              <div className="rounded border border-border bg-canvas/60 p-3">
                <div className="text-[10px] uppercase tracking-wider text-slate-500">Workload</div>
                <div className="mt-1 font-mono text-slate-200">
                  P={detail.workload?.prompt_length ?? "—"} / O={detail.workload?.output_length ?? "—"}
                </div>
                <div className="mt-0.5 font-mono text-[10px] text-slate-500">
                  Cache: {detail.workload?.cache_control ?? "UNAVAILABLE"} · Conc:{" "}
                  {detail.concurrency ?? "—"}
                </div>
              </div>
              <div className="rounded border border-border bg-canvas/60 p-3">
                <div className="text-[10px] uppercase tracking-wider text-slate-500">Artifact</div>
                <div className="mt-1 truncate font-mono text-slate-200">
                  {detail.artifact_filename ?? "—"}
                </div>
                <div className="mt-0.5 truncate font-mono text-[10px] text-slate-500">
                  SHA: {detail.artifact_sha256 ? `${detail.artifact_sha256.slice(0, 12)}…` : "—"}
                </div>
              </div>
            </div>

            <div className="mt-3 rounded border border-border bg-canvas/60 p-3">
              <div className="mb-1.5 flex items-center justify-between gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                  Full vLLM Launch Command
                </span>
                {detail.full_vllm_launch_command && (
                  <CopyButton text={detail.full_vllm_launch_command} label="Copy Command" />
                )}
              </div>
              {detail.full_vllm_launch_command ? (
                <pre className="overflow-x-auto font-mono text-[11px] text-slate-300">
                  {detail.full_vllm_launch_command}
                </pre>
              ) : (
                <p className="font-mono text-[11px] text-slate-500">
                  UNAVAILABLE — Launch command was not recorded for this run.
                </p>
              )}
            </div>
          </Panel>

          <div className="grid gap-4 lg:grid-cols-2">
            <MetricChart
              title="Request Latency Distribution"
              subtitle="End-to-end summary percentiles"
              unit="seconds"
              provenance={latencyDist.length ? "MEASURED" : "UNAVAILABLE"}
              kind="bar"
              data={latencyDist}
              color="#38bdf8"
              emptyReason="No request_latency_seconds.* summary samples recorded."
            />

            <Panel title="Environment & Availability Snapshot">
              <pre className="max-h-[210px] overflow-auto rounded border border-border bg-canvas p-3 font-mono text-[10px] text-slate-300">
                {JSON.stringify(
                  {
                    missing_evidence_summary: detail.missing_evidence_summary,
                    environment_snapshot: detail.environment_snapshot_json,
                  },
                  null,
                  2,
                )}
              </pre>
            </Panel>
          </div>

          <Panel
            title="Raw Metric Samples"
            subtitle={`Showing ${metricsQ.data?.items.length ?? 0} of ${metricsQ.data?.total ?? 0}`}
            right={
              <div className="flex flex-wrap items-center gap-2">
                <input
                  type="text"
                  value={metricsFilter}
                  onChange={(e) => {
                    setMetricsFilter(e.target.value);
                    setMetricsPage(0);
                  }}
                  placeholder="Exact metric_name"
                  className="rounded border border-border bg-canvas px-2 py-1 font-mono text-[11px] text-slate-200 placeholder:text-slate-600 focus:border-accent focus:outline-none"
                />
                <select
                  value={metricsProvFilter}
                  onChange={(e) => {
                    setMetricsProvFilter(e.target.value);
                    setMetricsPage(0);
                  }}
                  className="rounded border border-border bg-canvas px-2 py-1 font-mono text-[11px] text-slate-200 focus:border-accent focus:outline-none"
                >
                  <option value="">All provenance</option>
                  <option value="MEASURED">MEASURED</option>
                  <option value="SIMULATED">SIMULATED</option>
                  <option value="ESTIMATED">ESTIMATED</option>
                  <option value="THEORETICAL">THEORETICAL</option>
                  <option value="UNAVAILABLE">UNAVAILABLE</option>
                </select>
              </div>
            }
          >
            {metricsQ.isLoading ? (
              <LoadingSkeleton rows={3} />
            ) : !metricsQ.data?.items.length ? (
              <EmptyState
                title="No matching metric samples"
                description="Adjust the metric name or provenance filter."
              />
            ) : (
              <>
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-[11px]">
                    <thead className="border-b border-border text-[10px] uppercase text-slate-500">
                      <tr>
                        <th className="py-1.5 pr-3">Timestamp</th>
                        <th className="py-1.5 pr-3">Metric</th>
                        <th className="py-1.5 pr-3 text-right">Value</th>
                        <th className="py-1.5 pr-3">Unit</th>
                        <th className="py-1.5 pr-3">Source</th>
                        <th className="py-1.5">Provenance</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-border/50">
                      {metricsQ.data.items.map((m) => (
                        <tr key={m.id}>
                          <td className="whitespace-nowrap py-1.5 pr-3 text-slate-500">
                            {new Date(m.timestamp).toLocaleTimeString()}
                          </td>
                          <td className="whitespace-nowrap py-1.5 pr-3 text-slate-200">
                            {m.metric_name}
                          </td>
                          <td className="tabular-nums whitespace-nowrap py-1.5 pr-3 text-right text-slate-200">
                            {m.value !== null ? formatNumeric(m.value, 4) : "NULL"}
                          </td>
                          <td className="whitespace-nowrap py-1.5 pr-3 text-slate-400">{m.unit}</td>
                          <td className="whitespace-nowrap py-1.5 pr-3 text-slate-400">
                            {m.source}
                          </td>
                          <td className="py-1.5">
                            <ProvenanceBadge tag={m.provenance} />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="mt-3 flex items-center justify-between text-xs text-slate-400">
                  <span>Page {metricsPage + 1}</span>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      disabled={metricsPage === 0}
                      onClick={() => setMetricsPage((p) => Math.max(0, p - 1))}
                      className="rounded border border-border px-2.5 py-1 disabled:opacity-40 hover:bg-slate-800"
                    >
                      Previous
                    </button>
                    <button
                      type="button"
                      disabled={(metricsPage + 1) * 25 >= (metricsQ.data?.total ?? 0)}
                      onClick={() => setMetricsPage((p) => p + 1)}
                      className="rounded border border-border px-2.5 py-1 disabled:opacity-40 hover:bg-slate-800"
                    >
                      Next
                    </button>
                  </div>
                </div>
              </>
            )}
          </Panel>

          <Panel
            title="Persisted Bottleneck Findings"
            subtitle={`${findingsQ.data?.total ?? 0} stored findings linked to MetricSample IDs`}
          >
            {!findingsQ.data?.items.length ? (
              <p className="text-xs text-slate-400">No persisted findings for this benchmark.</p>
            ) : (
              <div className="space-y-3">
                {findingsQ.data.items.map((f, idx) => (
                  <DiagnosticEvidence key={f.id ?? idx} finding={f} />
                ))}
              </div>
            )}
          </Panel>
        </div>
      )}
    </div>
  );
}
