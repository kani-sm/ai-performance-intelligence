import { useQuery } from "@tanstack/react-query";
import { RefreshCw } from "lucide-react";
import { useEffect, useState } from "react";
import { MetricChart, RooflineChart, type ChartPoint } from "../components/data-views";
import {
  EmptyState,
  ErrorState,
  LoadingSkeleton,
  SectionHeader,
} from "../components/primitives";
import {
  fetchBenchmarkMetrics,
  fetchBenchmarkRoofline,
  fetchBenchmarks,
} from "../lib/api";
import type { MetricSample, ProvenanceTag } from "../lib/types";

function buildSeries(
  samples: MetricSample[],
  metricName: string,
  reasonFilter?: string,
): { points: ChartPoint[]; provenance: ProvenanceTag } {
  const filtered = samples.filter(
    (s) =>
      s.metric_name === metricName &&
      s.provenance !== "UNAVAILABLE" &&
      s.value !== null &&
      Number.isFinite(s.value) &&
      (!reasonFilter || s.labels_json?.reason === reasonFilter),
  );
  const prov: ProvenanceTag = filtered.some((s) => s.provenance === "SIMULATED")
    ? "SIMULATED"
    : filtered.some((s) => s.provenance === "MEASURED")
      ? "MEASURED"
      : filtered[0]?.provenance ?? "UNAVAILABLE";

  const step = Math.max(1, Math.floor(filtered.length / 80));
  const points = filtered
    .filter((_, idx) => idx % step === 0)
    .map((s) => ({
      label: new Date(s.timestamp).toLocaleTimeString(),
      value: Number(s.value!.toFixed(4)),
    }));
  return { points, provenance: prov };
}

export function ProfilerPage({ initialRunId }: { initialRunId?: string | null }) {
  const [selectedId, setSelectedId] = useState<string | null>(initialRunId ?? null);
  const [phase, setPhase] = useState<"decode" | "prefill">("decode");

  useEffect(() => {
    if (initialRunId) setSelectedId(initialRunId);
  }, [initialRunId]);

  const benchmarksQ = useQuery({
    queryKey: ["benchmarks", "profiler"],
    queryFn: () => fetchBenchmarks({ limit: 100 }),
  });

  useEffect(() => {
    const first = benchmarksQ.data?.items[0];
    if (!selectedId && first) {
      setSelectedId(first.id);
    }
  }, [selectedId, benchmarksQ.data]);

  const metricsQ = useQuery({
    queryKey: ["profiler-metrics", selectedId],
    queryFn: () => fetchBenchmarkMetrics(selectedId!, { limit: 1000 }),
    enabled: Boolean(selectedId),
  });
  const rooflineQ = useQuery({
    queryKey: ["profiler-roofline", selectedId, phase],
    queryFn: () => fetchBenchmarkRoofline(selectedId!, phase),
    enabled: Boolean(selectedId),
  });

  const summaryQ = useQuery({
    queryKey: ["profiler-summary", selectedId],
    queryFn: async () => {
      const names = [
        "output_tokens_per_sec",
        "request_latency_seconds.p50",
        "request_latency_seconds.p95",
        "request_latency_seconds.p99",
        "request_latency_seconds.mean",
      ];
      const pages = await Promise.all(
        names.map((metric_name) => fetchBenchmarkMetrics(selectedId!, { metric_name, limit: 5 })),
      );
      return pages.flatMap((p) => p.items);
    },
    enabled: Boolean(selectedId),
  });
  const samples = metricsQ.data?.items ?? [];
  const summarySamples = summaryQ.data ?? [];

  const ttft = buildSeries(samples, "client_ttft_mean_ms");
  const tpot = buildSeries(samples, "client_tpot_mean_ms");
  const tps = buildSeries(summarySamples.length ? summarySamples : samples, "output_tokens_per_sec");
  const smUtil = buildSeries(samples, "gpu_sm_utilization_pct");
  const nvmlMem = buildSeries(samples, "gpu_nvml_memory_controller_utilization_pct");
  const vram = buildSeries(samples, "gpu_vram_used_mib");
  const power = buildSeries(samples, "gpu_power_watts");
  const temp = buildSeries(samples, "gpu_temperature_c");
  const cpu = buildSeries(samples, "cpu_utilization_pct");
  const kvCache = buildSeries(samples, "vllm_kv_cache_usage_ratio");
  const running = buildSeries(samples, "vllm_requests_running");
  const waitCap = buildSeries(samples, "vllm_requests_waiting_by_reason", "capacity");
  const waitAll = buildSeries(samples, "vllm_requests_waiting");
  const preempt = buildSeries(samples, "vllm_preemptions_total");

  const latBars: ChartPoint[] = (["p50", "p95", "p99", "mean"] as const)
    .map((k) => {
      const m = (summarySamples.length ? summarySamples : samples).find(
        (s) => s.metric_name === `request_latency_seconds.${k}` && s.value !== null,
      );
      return m && m.value !== null ? { label: k.toUpperCase(), value: Number(m.value.toFixed(2)) } : null;
    })
    .filter((x): x is ChartPoint => x !== null);

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Profiler"
        subtitle="Time-series hardware telemetry, vLLM scheduler state, and backend-generated analytical roofline."
        right={
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Select benchmark run"
              value={selectedId ?? ""}
              onChange={(e) => setSelectedId(e.target.value || null)}
              className="max-w-xs rounded border border-border bg-panel px-2.5 py-1.5 font-mono text-xs text-slate-200 focus:border-accent focus:outline-none"
            >
              {(benchmarksQ.data?.items ?? []).map((r) => (
                <option key={r.id} value={r.id}>
                  {r.id}
                </option>
              ))}
            </select>
            <div className="inline-flex overflow-hidden rounded border border-border bg-panel text-xs">
              {(["decode", "prefill"] as const).map((p) => (
                <button
                  key={p}
                  type="button"
                  onClick={() => setPhase(p)}
                  className={`px-2.5 py-1.5 font-mono capitalize ${
                    phase === p ? "bg-slate-800 text-accent" : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {p}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => {
                void metricsQ.refetch();
                void rooflineQ.refetch();
              }}
              className="inline-flex items-center gap-1.5 rounded border border-border bg-panel px-2.5 py-1.5 text-xs text-slate-200 hover:bg-slate-800"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              Refresh
            </button>
          </div>
        }
      />

      {benchmarksQ.isLoading ? (
        <LoadingSkeleton rows={3} />
      ) : benchmarksQ.isError ? (
        <ErrorState
          message={benchmarksQ.error instanceof Error ? benchmarksQ.error.message : "Request failed"}
          onRetry={() => void benchmarksQ.refetch()}
        />
      ) : !selectedId ? (
        <EmptyState
          title="No profiler telemetry captured"
          description="Select or import a benchmark run to inspect GPU, host, and vLLM time-series metrics."
        />
      ) : (
        <div className="space-y-4">
          {rooflineQ.data && <RooflineChart roofline={rooflineQ.data} />}

          <div className="grid min-w-0 grid-cols-1 gap-4 lg:grid-cols-2">
            <MetricChart
              title="GPU SM Utilization"
              subtitle="Compute engine occupancy / activity %"
              unit="%"
              provenance={smUtil.provenance}
              data={smUtil.points}
              color="#38bdf8"
            />
            <MetricChart
              title="NVML Memory-Controller Utilization"
              subtitle="Activity % during sample period — NOT achieved bandwidth in GB/s"
              unit="%"
              provenance={nvmlMem.provenance}
              data={nvmlMem.points}
              color="#a78bfa"
            />
            <MetricChart
              title="VRAM Allocated"
              subtitle="GPU memory capacity allocated"
              unit="MiB"
              provenance={vram.provenance}
              data={vram.points}
              color="#34d399"
            />
            <MetricChart
              title="GPU Power Draw"
              unit="W"
              provenance={power.provenance}
              data={power.points}
              color="#fbbf24"
            />
            <MetricChart
              title="vLLM KV-Cache Usage Ratio"
              subtitle="Fraction of KV-cache blocks occupied"
              unit="ratio"
              provenance={kvCache.provenance}
              data={kvCache.points}
              color="#f97316"
            />
            <MetricChart
              title="vLLM Waiting Requests (Capacity)"
              subtitle="Requests held in scheduler queue due to capacity"
              unit="requests"
              provenance={waitCap.points.length ? waitCap.provenance : waitAll.provenance}
              data={waitCap.points.length ? waitCap.points : waitAll.points}
              color="#fb7185"
            />
            <MetricChart
              title="vLLM Running Requests"
              unit="requests"
              provenance={running.provenance}
              data={running.points}
              color="#22d3ee"
            />
            <MetricChart
              title="vLLM Preemptions Total"
              subtitle="Cumulative preemption counter (0.0 means no eviction observed)"
              unit="count"
              provenance={preempt.provenance}
              data={preempt.points}
              color="#f43f5e"
            />
            <MetricChart
              title="Latency Distribution (P50 / P95 / P99 / Mean)"
              unit="seconds"
              provenance={latBars.length ? "MEASURED" : "UNAVAILABLE"}
              kind="bar"
              data={latBars}
              color="#38bdf8"
            />
            <MetricChart
              title="Output Throughput"
              unit="tokens/s"
              provenance={tps.provenance}
              data={tps.points}
              color="#34d399"
            />
            <MetricChart
              title="TTFT Over Time"
              unit="ms"
              provenance={ttft.provenance}
              data={ttft.points}
              emptyReason="Unavailable for non-streaming runs."
            />
            <MetricChart
              title="TPOT Over Time"
              unit="ms"
              provenance={tpot.provenance}
              data={tpot.points}
              emptyReason="Unavailable for non-streaming runs."
            />
            <MetricChart
              title="GPU Temperature"
              unit="°C"
              provenance={temp.provenance}
              data={temp.points}
              color="#fb923c"
              emptyReason="Temperature not captured in this telemetry stream."
            />
            <MetricChart
              title="Host CPU Utilization"
              unit="%"
              provenance={cpu.provenance}
              data={cpu.points}
              color="#94a3b8"
              emptyReason="CPU telemetry not captured in this session."
            />
          </div>
        </div>
      )}
    </div>
  );
}
