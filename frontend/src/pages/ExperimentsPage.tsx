import { EmptyStatePanel } from "../components/EmptyStatePanel";

export function ExperimentsPage() {
  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <header>
        <h2 className="text-2xl font-semibold tracking-tight text-slate-100">Experiments</h2>
        <p className="mt-1 text-sm text-slate-400">
          Baseline vs. candidate comparisons using export-mode launch diffs, independent
          repetitions, and quality-gated outcomes.
        </p>
      </header>

      <EmptyStatePanel
        title="No experiment comparisons recorded"
        provenance="UNAVAILABLE"
        description="Comparisons require distinct baseline and candidate runs with at least three independent repetitions for initial evaluation and explicit output quality status."
      />
    </div>
  );
}
