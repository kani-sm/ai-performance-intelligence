import { AlertTriangle, CheckCircle2, Info } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ReferenceDot,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatNumeric } from "../lib/api";
import type {
  BenchmarkRunSummary,
  BottleneckFinding,
  DiagnosticAssessment,
  OptimizationOutcome,
  ProvenanceTag,
  RooflineResult,
} from "../lib/types";
import { EmptyState, ExperimentStatus, ProvenanceBadge } from "./primitives";

export interface ChartPoint {
  label: string;
  value: number;
}

export function MetricChart({
  title,
  subtitle,
  unit,
  provenance,
  data,
  kind = "line",
  color = "#38bdf8",
  height = 210,
  emptyReason,
}: {
  title: string;
  subtitle?: string;
  unit: string;
  provenance: ProvenanceTag;
  data: ChartPoint[];
  kind?: "line" | "bar";
  color?: string;
  height?: number;
  emptyReason?: string;
}) {
  return (
    <section className="min-w-0 overflow-hidden rounded-lg border border-border bg-panel p-4">
      <div className="mb-3 flex min-w-0 items-start justify-between gap-2">
        <div className="min-w-0">
          <h3 className="truncate text-xs font-semibold text-slate-200">{title}</h3>
          {subtitle && <p className="mt-0.5 text-[11px] text-slate-500">{subtitle}</p>}
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          <span className="font-mono text-[10px] text-slate-400">{unit}</span>
          <ProvenanceBadge tag={data.length ? provenance : "UNAVAILABLE"} />
        </div>
      </div>

      {data.length === 0 ? (
        <div
          style={{ height }}
          className="flex flex-col items-center justify-center rounded border border-dashed border-border bg-canvas/50 px-4 text-center"
        >
          <span className="font-mono text-xs text-slate-500">UNAVAILABLE</span>
          <span className="mt-1 max-w-xs text-[11px] text-slate-500">
            {emptyReason ?? "No finite samples available for this metric."}
          </span>
        </div>
      ) : (
        <div className="min-w-0 w-full" style={{ height }}>
          <ResponsiveContainer width="100%" height="100%">
            {kind === "line" ? (
              <LineChart data={data} margin={{ top: 6, right: 8, left: 0, bottom: 4 }}>
                <CartesianGrid stroke="#202736" strokeDasharray="3 3" />
                <XAxis
                  dataKey="label"
                  stroke="#64748b"
                  tick={{ fontSize: 10, fill: "#64748b" }}
                  minTickGap={24}
                />
                <YAxis stroke="#64748b" tick={{ fontSize: 10, fill: "#64748b" }} width={52} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f131b",
                    borderColor: "#2c3547",
                    fontSize: 11,
                    color: "#e2e8f0",
                  }}
                  formatter={(v: unknown) => [`${formatNumeric(Number(v))} ${unit}`, title]}
                />
                <Line
                  type="monotone"
                  dataKey="value"
                  stroke={color}
                  strokeWidth={1.75}
                  dot={data.length <= 24 ? { r: 2.5, fill: color } : false}
                  isAnimationActive={false}
                />
              </LineChart>
            ) : (
              <BarChart data={data} margin={{ top: 6, right: 8, left: 0, bottom: 4 }}>
                <CartesianGrid stroke="#202736" strokeDasharray="3 3" />
                <XAxis dataKey="label" stroke="#64748b" tick={{ fontSize: 10, fill: "#64748b" }} />
                <YAxis stroke="#64748b" tick={{ fontSize: 10, fill: "#64748b" }} width={52} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f131b",
                    borderColor: "#2c3547",
                    fontSize: 11,
                    color: "#e2e8f0",
                  }}
                  formatter={(v: unknown) => [`${formatNumeric(Number(v))} ${unit}`, title]}
                />
                <Bar dataKey="value" fill={color} radius={[3, 3, 0, 0]} isAnimationActive={false} />
              </BarChart>
            )}
          </ResponsiveContainer>
        </div>
      )}
    </section>
  );
}

export function BenchmarkTable({
  runs,
  selectedId,
  onSelect,
}: {
  runs: BenchmarkRunSummary[];
  selectedId?: string | null;
  onSelect: (runId: string) => void;
}) {
  if (!runs.length) {
    return (
      <EmptyState
        title="No benchmark runs found"
        description="Run or import a benchmark session into the backend database to inspect normalized runs."
      />
    );
  }
  return (
    <div className="overflow-x-auto rounded-lg border border-border bg-panel">
      <table className="w-full border-collapse text-left text-xs">
        <thead className="border-b border-border bg-slate-900/70 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          <tr>
            <th className="px-3 py-2.5">Run ID</th>
            <th className="px-3 py-2.5">Model</th>
            <th className="px-3 py-2.5">Hardware</th>
            <th className="px-3 py-2.5">Workload</th>
            <th className="px-3 py-2.5">Config</th>
            <th className="px-3 py-2.5">Rep Group</th>
            <th className="px-3 py-2.5 text-right">Conc.</th>
            <th className="px-3 py-2.5 text-right">Rate (rps)</th>
            <th className="px-3 py-2.5">Status</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-border/70">
          {runs.map((run) => {
            const active = selectedId === run.id;
            return (
              <tr
                key={run.id}
                onClick={() => onSelect(run.id)}
                className={`cursor-pointer transition-colors ${
                  active ? "bg-sky-500/10" : "hover:bg-slate-800/40"
                }`}
              >
                <td className="whitespace-nowrap px-3 py-2.5 font-mono text-[11px] font-medium text-sky-300">
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelect(run.id);
                    }}
                    className="text-left hover:underline"
                  >
                    {run.id}
                  </button>
                </td>
                <td className="whitespace-nowrap px-3 py-2.5 text-slate-300">
                  {run.model_name ?? "—"}
                </td>
                <td className="whitespace-nowrap px-3 py-2.5 text-slate-300">
                  {run.gpu_model ?? "—"}
                </td>
                <td className="whitespace-nowrap px-3 py-2.5 text-slate-400">
                  {run.workload_name ?? "—"}
                </td>
                <td className="whitespace-nowrap px-3 py-2.5 font-mono text-[11px] text-slate-300">
                  {run.configuration_label ?? "—"}
                </td>
                <td className="whitespace-nowrap px-3 py-2.5 font-mono text-[11px] text-slate-400">
                  {run.repetition_group_id
                    ? `${run.repetition_group_id}${run.repetition_index !== null ? ` #${run.repetition_index}` : ""}`
                    : "—"}
                </td>
                <td className="tabular-nums whitespace-nowrap px-3 py-2.5 text-right font-mono text-slate-300">
                  {run.concurrency ?? "—"}
                </td>
                <td className="tabular-nums whitespace-nowrap px-3 py-2.5 text-right font-mono text-slate-300">
                  {run.target_arrival_rate_rps !== null
                    ? formatNumeric(run.target_arrival_rate_rps, 1)
                    : "closed"}
                </td>
                <td className="whitespace-nowrap px-3 py-2.5">
                  <span
                    className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${
                      run.status === "COMPLETED"
                        ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                        : run.status === "FAILED"
                          ? "border-rose-500/30 bg-rose-500/10 text-rose-300"
                          : "border-slate-600/50 bg-slate-800/70 text-slate-300"
                    }`}
                  >
                    {run.status}
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function ConfigurationDiff({
  diff,
}: {
  diff: {
    added?: Record<string, unknown>;
    removed?: Record<string, unknown>;
    changed?: Record<string, { baseline: unknown; candidate: unknown }>;
    changed_dimensions_count?: number;
    single_dimension_change?: boolean;
  } | null;
}) {
  const added = Object.entries(diff?.added ?? {});
  const removed = Object.entries(diff?.removed ?? {});
  const changed = Object.entries(diff?.changed ?? {});
  const total = added.length + removed.length + changed.length;

  if (!diff || total === 0) {
    return (
      <div className="rounded border border-dashed border-border px-3 py-2 font-mono text-[11px] text-slate-500">
        No flag differences recorded.
      </div>
    );
  }

  return (
    <div className="space-y-2">
      <div className="flex items-center gap-2 text-[11px] text-slate-400">
        <span>Changed dimensions: {diff.changed_dimensions_count ?? total}</span>
        {diff.single_dimension_change !== undefined && (
          <span
            className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${
              diff.single_dimension_change
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                : "border-amber-500/30 bg-amber-500/10 text-amber-300"
            }`}
          >
            {diff.single_dimension_change ? "SINGLE-DIMENSION" : "MULTI-DIMENSION"}
          </span>
        )}
      </div>
      <div className="divide-y divide-border/60 rounded border border-border bg-canvas font-mono text-[11px]">
        {added.map(([k, v]) => (
          <div key={`add-${k}`} className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 text-emerald-300">
            <span>+ --{k}</span>
            <span>{JSON.stringify(v)}</span>
          </div>
        ))}
        {removed.map(([k, v]) => (
          <div key={`rem-${k}`} className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 text-rose-300">
            <span>- --{k}</span>
            <span>{JSON.stringify(v)}</span>
          </div>
        ))}
        {changed.map(([k, pair]) => (
          <div key={`chg-${k}`} className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 text-sky-300">
            <span>~ --{k}</span>
            <span>
              <span className="text-rose-300">{JSON.stringify(pair.baseline)}</span>
              {" → "}
              <span className="text-emerald-300">{JSON.stringify(pair.candidate)}</span>
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function DiagnosticEvidence({
  finding,
  confidence,
  onInspectRun,
}: {
  finding: BottleneckFinding;
  confidence?: DiagnosticAssessment["categorical_confidence"];
  onInspectRun?: (benchmarkId: string) => void;
}) {
  const missing = Array.isArray(finding.missing_evidence_json)
    ? finding.missing_evidence_json
    : [];
  const limitations = Array.isArray(finding.limitations_json) ? finding.limitations_json : [];

  const statusIcon =
    finding.status === "DETECTED" ? (
      <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400" aria-hidden="true" />
    ) : finding.status === "INSUFFICIENT_EVIDENCE" ? (
      <Info className="h-3.5 w-3.5 shrink-0 text-slate-400" aria-hidden="true" />
    ) : (
      <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" aria-hidden="true" />
    );

  const statusCls =
    finding.status === "DETECTED"
      ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
      : finding.status === "INSUFFICIENT_EVIDENCE"
        ? "border-slate-600/50 bg-slate-800/70 text-slate-300"
        : "border-emerald-500/30 bg-emerald-500/10 text-emerald-300";

  return (
    <article className="space-y-2.5 rounded-lg border border-border bg-panel p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          {statusIcon}
          <span className="font-mono text-xs font-semibold text-slate-100">{finding.category}</span>
          <span className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${statusCls}`}>
            {finding.status}
          </span>
          <span className="rounded border border-border px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
            SEV: {finding.severity}
          </span>
          {confidence && (
            <span className="rounded border border-border px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
              CONF: {confidence}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          <ProvenanceBadge tag={finding.provenance} />
          {onInspectRun && (
            <button
              type="button"
              onClick={() => onInspectRun(finding.benchmark_id)}
              className="rounded border border-border px-2 py-0.5 font-mono text-[10px] text-sky-300 hover:bg-slate-800"
            >
              Open Run
            </button>
          )}
        </div>
      </div>

      <p className="text-xs leading-relaxed text-slate-300">{finding.explanation}</p>

      <div className="grid gap-2 text-[11px] sm:grid-cols-2">
        <div className="rounded border border-border/70 bg-canvas/60 p-2.5">
          <div className="font-semibold text-slate-400">
            Supporting MetricSample IDs ({finding.supporting_metric_ids.length})
          </div>
          {finding.supporting_metric_ids.length === 0 ? (
            <p className="mt-1 font-mono text-slate-500">None cited</p>
          ) : (
            <div className="mt-1 flex flex-wrap gap-1">
              {finding.supporting_metric_ids.slice(0, 6).map((sid) => (
                <span
                  key={sid}
                  title={sid}
                  className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-[10px] text-slate-300"
                >
                  {sid.slice(0, 8)}…
                </span>
              ))}
              {finding.supporting_metric_ids.length > 6 && (
                <span className="font-mono text-[10px] text-slate-500">
                  +{finding.supporting_metric_ids.length - 6} more
                </span>
              )}
            </div>
          )}
        </div>

        <div className="rounded border border-border/70 bg-canvas/60 p-2.5">
          <div className="font-semibold text-slate-400">Missing Evidence</div>
          {missing.length === 0 ? (
            <p className="mt-1 text-slate-500">None reported</p>
          ) : (
            <ul className="mt-1 list-disc space-y-0.5 pl-4 font-mono text-[10px] text-amber-300/90">
              {missing.map((m, idx) => (
                <li key={idx}>{String(m)}</li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {(limitations.length > 0 || finding.suggested_next_measurement) && (
        <div className="space-y-1 text-[11px] text-slate-400">
          {limitations.length > 0 && (
            <p>
              <span className="font-medium text-slate-300">Limitations:</span>{" "}
              {limitations.map(String).join(" · ")}
            </p>
          )}
          {finding.suggested_next_measurement && (
            <p>
              <span className="font-medium text-sky-300">Next measurement:</span>{" "}
              {finding.suggested_next_measurement}
            </p>
          )}
        </div>
      )}
    </article>
  );
}

export function RooflineChart({ roofline }: { roofline: RooflineResult }) {
  const canPlot =
    roofline.provenance !== "UNAVAILABLE" &&
    roofline.compute_roof_tflops !== null &&
    roofline.memory_bandwidth_roof_gbps !== null &&
    roofline.ridge_point_flops_per_byte !== null &&
    roofline.arithmetic_intensity_flops_per_byte !== null;

  const curveData: Array<{ ai: number; roof: number }> = [];
  if (canPlot) {
    const ridge = roofline.ridge_point_flops_per_byte!;
    const peakC = roofline.compute_roof_tflops!;
    const peakBw = roofline.memory_bandwidth_roof_gbps!;
    const maxAi = Math.max(ridge * 2.5, (roofline.arithmetic_intensity_flops_per_byte ?? 0) * 1.6, 10);
    const minAi = Math.max(0.5, Math.min(ridge / 16, (roofline.arithmetic_intensity_flops_per_byte ?? 1) / 4));
    for (let i = 0; i <= 24; i++) {
      const ratio = i / 24;
      const ai = minAi * Math.pow(maxAi / minAi, ratio);
      const roof = Math.min(peakC, (peakBw * 1e9 * ai) / 1e12);
      curveData.push({ ai: Number(ai.toFixed(2)), roof: Number(roof.toFixed(3)) });
    }
  }

  const operatingPts = canPlot && roofline.attainable_tflops !== null
    ? [
        {
          ai: Number(roofline.arithmetic_intensity_flops_per_byte!.toFixed(2)),
          y: Number(roofline.attainable_tflops.toFixed(3)),
          label: "Attainable (ESTIMATED)",
        },
      ]
    : [];
  const observedPts =
    canPlot && roofline.observed_tflops !== null
      ? [
          {
            ai: Number(roofline.arithmetic_intensity_flops_per_byte!.toFixed(2)),
            y: Number(roofline.observed_tflops.toFixed(3)),
            label: `Observed (${roofline.observed_tflops_provenance})`,
          },
        ]
      : [];

  return (
    <section className="space-y-3 rounded-lg border border-border bg-panel p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">
            Analytical Roofline ({roofline.phase})
          </h3>
          <p className="text-[11px] text-slate-400">
            {roofline.gpu_model ?? "Unknown GPU"} · {roofline.model_name ?? "Unknown Model"} ·{" "}
            {roofline.precision ?? "precision unknown"}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {roofline.bound_classification !== "UNAVAILABLE" && (
            <span className="rounded border border-border px-2 py-0.5 font-mono text-[10px] text-slate-300">
              {roofline.bound_classification}
            </span>
          )}
          <ProvenanceBadge tag={roofline.provenance} />
        </div>
      </div>

      {!canPlot ? (
        <div className="rounded-lg border border-dashed border-border bg-canvas/60 p-5">
          <div className="flex items-center gap-2 font-mono text-xs text-slate-300">
            <span>ROOFLINE PLOT UNAVAILABLE</span>
            <ProvenanceBadge tag="UNAVAILABLE" />
          </div>
          <p className="mt-1.5 text-xs text-slate-400">
            Required hardware or model specification inputs are missing. No operating point has been
            fabricated.
          </p>
          {roofline.missing_inputs.length > 0 && (
            <div className="mt-3">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                Missing Inputs ({roofline.missing_inputs.length})
              </div>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {roofline.missing_inputs.map((item) => (
                  <span
                    key={item}
                    className="rounded border border-amber-500/20 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[10px] text-amber-300"
                  >
                    {item}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      ) : (
        <div style={{ width: "100%", height: 260 }}>
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={curveData} margin={{ top: 10, right: 16, left: 4, bottom: 16 }}>
              <CartesianGrid stroke="#202736" strokeDasharray="3 3" />
              <XAxis
                dataKey="ai"
                type="number"
                scale="log"
                domain={["auto", "auto"]}
                stroke="#64748b"
                tick={{ fontSize: 10, fill: "#64748b" }}
                label={{
                  value: "Arithmetic Intensity (FLOP/byte, ESTIMATED)",
                  position: "insideBottom",
                  offset: -10,
                  fill: "#94a3b8",
                  fontSize: 10,
                }}
              />
              <YAxis
                stroke="#64748b"
                tick={{ fontSize: 10, fill: "#64748b" }}
                width={56}
                label={{
                  value: "TFLOP/s",
                  angle: -90,
                  position: "insideLeft",
                  fill: "#94a3b8",
                  fontSize: 10,
                }}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0f131b",
                  borderColor: "#2c3547",
                  fontSize: 11,
                  color: "#e2e8f0",
                }}
              />
              <Line
                type="linear"
                dataKey="roof"
                name="Roof (THEORETICAL)"
                stroke="#818cf8"
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
              />
              {operatingPts.length > 0 && (
                <Scatter
                  name="Attainable (ESTIMATED)"
                  data={operatingPts}
                  fill="#38bdf8"
                  isAnimationActive={false}
                />
              )}
              {observedPts.length > 0 && (
                <Scatter
                  name={`Observed (${roofline.observed_tflops_provenance})`}
                  data={observedPts}
                  fill="#34d399"
                  isAnimationActive={false}
                />
              )}
              {roofline.ridge_point_flops_per_byte !== null &&
                roofline.compute_roof_tflops !== null && (
                  <ReferenceDot
                    x={Number(roofline.ridge_point_flops_per_byte.toFixed(2))}
                    y={roofline.compute_roof_tflops}
                    r={4}
                    fill="#f59e0b"
                    stroke="#090b10"
                  />
                )}
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      )}

      <div className="grid gap-2 font-mono text-[11px] sm:grid-cols-4">
        <div className="rounded border border-border bg-canvas/60 p-2">
          <div className="text-[10px] text-slate-500">Compute Roof</div>
          <div className="mt-0.5 text-slate-200">
            {roofline.compute_roof_tflops !== null
              ? `${formatNumeric(roofline.compute_roof_tflops)} TFLOP/s`
              : "UNAVAILABLE"}
          </div>
        </div>
        <div
          className="rounded border border-border bg-canvas/60 p-2"
          title="Generic hardware specification field: peak_memory_bandwidth_gbps"
        >
          <div className="text-[10px] text-slate-500">Peak Memory Bandwidth</div>
          <div className="mt-0.5 text-slate-200">
            {roofline.memory_bandwidth_roof_gbps !== null
              ? `${formatNumeric(roofline.memory_bandwidth_roof_gbps)} GB/s`
              : "UNAVAILABLE"}
          </div>
        </div>
        <div className="rounded border border-border bg-canvas/60 p-2">
          <div className="text-[10px] text-slate-500">Ridge Point</div>
          <div className="mt-0.5 text-slate-200">
            {roofline.ridge_point_flops_per_byte !== null
              ? `${formatNumeric(roofline.ridge_point_flops_per_byte)} FLOP/B`
              : "UNAVAILABLE"}
          </div>
        </div>
        <div className="rounded border border-border bg-canvas/60 p-2">
          <div className="text-[10px] text-slate-500">Achieved DRAM BW</div>
          <div className="mt-0.5 text-slate-200">
            {roofline.achieved_dram_bandwidth_gbps !== null
              ? `${formatNumeric(roofline.achieved_dram_bandwidth_gbps)} GB/s`
              : "UNAVAILABLE"}
          </div>
        </div>
      </div>

      {roofline.assumptions.length > 0 && (
        <ul className="list-disc space-y-0.5 pl-4 text-[11px] text-slate-500">
          {roofline.assumptions.map((a, idx) => (
            <li key={idx}>{a}</li>
          ))}
        </ul>
      )}
    </section>
  );
}

export function QualityComparison({ outcome }: { outcome: OptimizationOutcome }) {
  const qc = outcome.quality_comparison_json;
  const bm = (qc?.baseline_metrics ?? {}) as Record<string, unknown>;
  const cm = (qc?.candidate_metrics ?? {}) as Record<string, unknown>;
  const deltas = (qc?.deltas ?? {}) as Record<string, unknown>;
  const rows = [
    ["task_accuracy", "Task Accuracy"],
    ["exact_match", "Exact Match"],
    ["token_f1", "Token F1"],
    ["json_validity", "JSON Validity"],
    ["completion_rate", "Completion Rate"],
    ["invalid_output_rate", "Invalid Output Rate"],
  ] as const;

  return (
    <div className="space-y-3 rounded-lg border border-border bg-canvas/60 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold text-slate-200">Quality Gate Evaluation</span>
        <ExperimentStatus decision={outcome.final_decision} qualityStatus={outcome.quality_status} />
      </div>
      {!qc || (!qc.baseline_metrics && !qc.candidate_metrics) ? (
        <p className="text-xs text-amber-300/90">
          No paired quality evaluation attached — optimization cannot be accepted while{" "}
          <span className="font-mono">QUALITY_UNVERIFIED</span>.
        </p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-[11px]">
            <thead className="border-b border-border text-[10px] text-slate-500">
              <tr>
                <th className="py-1.5 pr-3">Metric</th>
                <th className="py-1.5 pr-3 text-right">Baseline</th>
                <th className="py-1.5 pr-3 text-right">Candidate</th>
                <th className="py-1.5 text-right">Delta</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/50">
              {rows.map(([key, label]) => (
                <tr key={key}>
                  <td className="py-1.5 pr-3 text-slate-300">{label}</td>
                  <td className="py-1.5 pr-3 text-right text-slate-300">
                    {typeof bm[key] === "number" ? formatNumeric(bm[key] as number, 4) : "—"}
                  </td>
                  <td className="py-1.5 pr-3 text-right text-slate-300">
                    {typeof cm[key] === "number" ? formatNumeric(cm[key] as number, 4) : "—"}
                  </td>
                  <td className="py-1.5 text-right text-slate-200">
                    {typeof deltas[key] === "number"
                      ? `${(deltas[key] as number) >= 0 ? "+" : ""}${formatNumeric(deltas[key] as number, 4)}`
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {qc?.violations && qc.violations.length > 0 && (
        <ul className="list-disc space-y-0.5 pl-4 text-[11px] text-rose-300">
          {qc.violations.map((v, i) => (
            <li key={i}>{v}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
