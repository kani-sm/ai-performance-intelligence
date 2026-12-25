import { EmptyStatePanel } from "../components/EmptyStatePanel";

export function BenchmarksPage() {
  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <header>
        <h2 className="text-2xl font-semibold tracking-tight text-slate-100">Benchmarks</h2>
        <p className="mt-1 text-sm text-slate-400">
          Reproducible workload runs grouped by independent repetitions, adapter provenance, and
          verified host identity.
        </p>
      </header>

      <EmptyStatePanel
        title="No benchmark trials available"
        provenance="UNAVAILABLE"
        description="Benchmark runs require persisted workloads, model specifications, and hardware profiles. Zero synthetic or placeholder results are shown."
      />
    </div>
  );
}
