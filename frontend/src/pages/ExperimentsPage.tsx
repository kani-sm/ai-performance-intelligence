import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { RefreshCw, Sparkles } from "lucide-react";
import { ConfigurationDiff, QualityComparison } from "../components/data-views";
import {
  CopyButton,
  EmptyState,
  ErrorState,
  ExperimentStatus,
  LoadingSkeleton,
  Panel,
  ProvenanceBadge,
  SectionHeader,
} from "../components/primitives";
import {
  fetchBenchmarks,
  fetchGroupedExperiments,
  fetchOptimizationExperiments,
  fetchOutcomes,
  fetchRecommendations,
  formatNumeric,
  generateRecommendations,
  fetchBenchmarkFindings,
} from "../lib/api";

export function ExperimentsPage({
  onOpenBenchmark,
}: {
  onOpenBenchmark: (benchmarkId: string) => void;
}) {
  const queryClient = useQueryClient();
  const groupedQ = useQuery({ queryKey: ["grouped-experiments"], queryFn: fetchGroupedExperiments });
  const optExpQ = useQuery({
    queryKey: ["optimization-experiments"],
    queryFn: fetchOptimizationExperiments,
  });
  const outcomesQ = useQuery({ queryKey: ["outcomes"], queryFn: fetchOutcomes });
  const recsQ = useQuery({ queryKey: ["recommendations"], queryFn: fetchRecommendations });
  const benchmarksQ = useQuery({
    queryKey: ["benchmarks", "experiments"],
    queryFn: () => fetchBenchmarks({ limit: 5 }),
  });
  const firstRunId = benchmarksQ.data?.items[0]?.id ?? null;
  const findingsQ = useQuery({
    queryKey: ["benchmark-findings", firstRunId, "exp"],
    queryFn: () => fetchBenchmarkFindings(firstRunId!),
    enabled: Boolean(firstRunId),
  });

  const genMutation = useMutation({
    mutationFn: (findingIds: string[]) => generateRecommendations(findingIds),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["recommendations"] });
    },
  });

  const firstDetectedFinding = findingsQ.data?.items.find((f) => f.status === "DETECTED" && f.id);

  function refreshAll() {
    void groupedQ.refetch();
    void optExpQ.refetch();
    void outcomesQ.refetch();
    void recsQ.refetch();
  }

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Experiments"
        subtitle="Hardware-aware recommendations, Export Mode launch commands, statistical comparisons, quality gates, and final optimization outcomes."
        right={
          <div className="flex flex-wrap items-center gap-2">
            {firstDetectedFinding?.id && (
              <button
                type="button"
                disabled={genMutation.isPending}
                onClick={() => genMutation.mutate([firstDetectedFinding.id!])}
                className="inline-flex items-center gap-1.5 rounded border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-50"
              >
                <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                {genMutation.isPending ? "Generating…" : "Generate Recommendations"}
              </button>
            )}
            <button
              type="button"
              onClick={refreshAll}
              className="inline-flex items-center gap-1.5 rounded border border-border bg-panel px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              Refresh
            </button>
          </div>
        }
      />

      {genMutation.isError && (
        <ErrorState
          title="Recommendation generation failed"
          message={genMutation.error instanceof Error ? genMutation.error.message : "Request failed"}
        />
      )}

      <Panel
        title="Persisted Optimization Outcomes"
        subtitle="Quality-gated decisions (QUALITY_REJECTED and QUALITY_UNVERIFIED are never accepted)"
      >
        {outcomesQ.isLoading ? (
          <LoadingSkeleton rows={2} />
        ) : !outcomesQ.data?.items.length ? (
          <EmptyState
            title="No optimization outcomes recorded"
            description="Run a controlled baseline vs. candidate experiment and attach paired quality evaluations to see statistical deltas and quality-gate outcomes."
          />
        ) : (
          <div className="space-y-4">
            {outcomesQ.data.items.map((o) => {
              const metrics = Object.values(o.statistical_comparison_json.metrics ?? {}).filter(
                (m) => m.provenance !== "UNAVAILABLE",
              );
              return (
                <article key={o.id} className="space-y-3 rounded-lg border border-border bg-canvas/50 p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="font-mono text-xs text-slate-200">Outcome {o.id}</div>
                    <div className="flex items-center gap-2">
                      <ExperimentStatus decision={o.final_decision} qualityStatus={o.quality_status} />
                      <ProvenanceBadge tag={o.provenance} />
                    </div>
                  </div>
                  <div className="grid gap-3 lg:grid-cols-2">
                    <QualityComparison outcome={o} />
                    <div className="rounded-lg border border-border bg-canvas/60 p-3">
                      <div className="mb-2 text-xs font-semibold text-slate-200">
                        Statistical Performance Deltas
                      </div>
                      {metrics.length === 0 ? (
                        <p className="text-xs text-slate-500">No comparable measured metrics.</p>
                      ) : (
                        <div className="overflow-x-auto">
                          <table className="w-full text-left font-mono text-[11px]">
                            <thead className="border-b border-border text-[10px] text-slate-500">
                              <tr>
                                <th className="py-1 pr-2">Metric</th>
                                <th className="py-1 pr-2 text-right">Base</th>
                                <th className="py-1 pr-2 text-right">Cand</th>
                                <th className="py-1 pr-2 text-right">Delta %</th>
                                <th className="py-1">Sig?</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-border/50">
                              {metrics.map((m) => (
                                <tr key={m.metric}>
                                  <td className="py-1 pr-2 text-slate-300">
                                    {m.metric} ({m.unit})
                                  </td>
                                  <td className="py-1 pr-2 text-right text-slate-300">
                                    {formatNumeric(m.baseline_mean)}
                                  </td>
                                  <td className="py-1 pr-2 text-right text-slate-300">
                                    {formatNumeric(m.candidate_mean)}
                                  </td>
                                  <td className="py-1 pr-2 text-right text-slate-200">
                                    {m.relative_delta_pct !== null
                                      ? `${m.relative_delta_pct >= 0 ? "+" : ""}${formatNumeric(m.relative_delta_pct, 1)}%`
                                      : "—"}
                                  </td>
                                  <td className="py-1 text-slate-400">
                                    {m.noisy_or_inconclusive
                                      ? "NOISY"
                                      : m.statistically_significant
                                        ? "YES"
                                        : "NO"}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </Panel>

      <Panel
        title="Optimization Experiments & Export Mode"
        subtitle="Proposed vs. actually applied flags, verification state, and reviewable launch commands"
      >
        {optExpQ.isLoading ? (
          <LoadingSkeleton rows={2} />
        ) : !optExpQ.data?.items.length ? (
          <EmptyState
            title="No optimization experiments created"
            description="Create an experiment from a persisted recommendation to generate an Export Mode command and configuration diff."
          />
        ) : (
          <div className="space-y-4">
            {optExpQ.data.items.map((exp) => {
              const cmd = exp.export_artifact_json?.candidate_launch_command;
              return (
                <article key={exp.id} className="space-y-3 rounded-lg border border-border bg-canvas/50 p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="font-mono text-xs font-semibold text-slate-100">
                        {exp.name}
                      </div>
                      <div className="mt-0.5 flex flex-wrap gap-2 font-mono text-[10px] text-slate-400">
                        <button
                          type="button"
                          onClick={() => onOpenBenchmark(exp.baseline_run_id)}
                          className="text-sky-300 hover:underline"
                        >
                          Baseline: {exp.baseline_run_id}
                        </button>
                        {exp.candidate_run_id && (
                          <button
                            type="button"
                            onClick={() => onOpenBenchmark(exp.candidate_run_id!)}
                            className="text-sky-300 hover:underline"
                          >
                            Candidate: {exp.candidate_run_id}
                          </button>
                        )}
                      </div>
                    </div>
                    <span className="rounded border border-border px-2 py-0.5 font-mono text-[10px] text-slate-300">
                      CONFIG: {exp.config_verification_status}
                    </span>
                  </div>
                  <ConfigurationDiff diff={exp.flag_diff_json} />
                  {typeof cmd === "string" && (
                    <div className="rounded border border-border bg-panel p-2.5">
                      <div className="mb-1 flex items-center justify-between">
                        <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                          Export Mode Launch Command (NOT_APPLIED_EXPORT_ONLY)
                        </span>
                        <CopyButton text={cmd} label="Copy CLI" />
                      </div>
                      <pre className="overflow-x-auto font-mono text-[11px] text-slate-300">
                        {cmd}
                      </pre>
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        )}
      </Panel>

      <Panel
        title="Hardware-Aware Recommendations"
        subtitle="Grounded in persisted DETECTED BottleneckFinding IDs"
      >
        {recsQ.isLoading ? (
          <LoadingSkeleton rows={2} />
        ) : !recsQ.data?.items.length ? (
          <EmptyState
            title="No persisted recommendations yet"
            description="Click 'Generate Recommendations' above when a detected finding exists to evaluate hardware-compatible options."
          />
        ) : (
          <div className="grid gap-3 lg:grid-cols-2">
            {recsQ.data.items.map((r) => (
              <article key={r.id} className="space-y-2 rounded-lg border border-border bg-canvas/50 p-4">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-100">{r.title}</span>
                  <div className="flex items-center gap-1.5">
                    <span
                      className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${
                        r.status === "BLOCKED"
                          ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
                          : "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                      }`}
                    >
                      {r.status}
                    </span>
                    <ProvenanceBadge tag={r.provenance} />
                  </div>
                </div>
                <p className="text-[11px] text-slate-400">{r.expected_direction}</p>
                <div className="font-mono text-[11px] text-slate-300">
                  Flag: {JSON.stringify(r.suggested_config_change_json)} · Impact:{" "}
                  {r.estimated_performance_impact}
                </div>
              </article>
            ))}
          </div>
        )}
      </Panel>

      <Panel
        title="Grouped Benchmark Experiments"
        subtitle="Imported and recorded experiment groups from /api/v1/experiments"
      >
        {groupedQ.isLoading ? (
          <LoadingSkeleton rows={2} />
        ) : !groupedQ.data?.items.length ? (
          <EmptyState
            title="No grouped benchmark experiments"
            description="No BenchmarkRun records carry an experiment_id yet."
          />
        ) : (
          <div className="grid gap-3 md:grid-cols-2">
            {groupedQ.data.items.map((g) => (
              <div key={g.experiment_id} className="rounded-lg border border-border bg-canvas/50 p-4">
                <div className="font-mono text-xs font-semibold text-sky-300">
                  {g.experiment_id}
                </div>
                <div className="mt-1 text-[11px] text-slate-400">
                  {g.run_count} {g.run_count === 1 ? "run" : "runs"} · Configs:{" "}
                  {g.configurations.join(", ") || "—"}
                </div>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {g.run_ids.map((rid) => (
                    <button
                      key={rid}
                      type="button"
                      onClick={() => onOpenBenchmark(rid)}
                      className="rounded border border-border bg-panel px-2 py-0.5 font-mono text-[10px] text-slate-300 hover:border-sky-500/50 hover:text-sky-300"
                    >
                      {rid}
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </Panel>
    </div>
  );
}
