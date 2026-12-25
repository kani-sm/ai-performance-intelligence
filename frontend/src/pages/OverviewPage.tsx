import { useQuery } from "@tanstack/react-query";
import { Server } from "lucide-react";
import { EmptyStatePanel } from "../components/EmptyStatePanel";
import { fetchHealth } from "../lib/api";

export function OverviewPage() {
  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: fetchHealth,
  });

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <header>
        <h2 className="text-2xl font-semibold tracking-tight text-slate-100">Overview</h2>
        <p className="mt-1 text-sm text-slate-400">
          Evidence-backed inference performance workspace. All metrics and findings carry explicit
          provenance tags.
        </p>
      </header>

      <section
        aria-label="Backend status"
        className="rounded-xl border border-border bg-panel p-5"
      >
        <div className="flex items-center gap-2 text-sm font-medium text-slate-200">
          <Server className="h-4 w-4 text-accent" aria-hidden="true" />
          <span>Backend Service Status</span>
        </div>

        <div className="mt-3 text-sm text-slate-400">
          {healthQuery.isPending && <span>Checking /api/v1/health...</span>}
          {healthQuery.isError && (
            <span className="text-amber-300">
              Backend API unreachable. Start the FastAPI server to inspect live health status.
            </span>
          )}
          {healthQuery.isSuccess && (
            <dl className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div>
                <dt className="text-xs uppercase tracking-wide text-slate-500">Status</dt>
                <dd className="mt-0.5 font-mono text-slate-100">{healthQuery.data.status}</dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wide text-slate-500">Database</dt>
                <dd className="mt-0.5 font-mono text-slate-100">
                  {healthQuery.data.database_status}
                </dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wide text-slate-500">Version</dt>
                <dd className="mt-0.5 font-mono text-slate-100">{healthQuery.data.version}</dd>
              </div>
            </dl>
          )}
        </div>
      </section>

      <EmptyStatePanel
        title="No benchmark runs recorded"
        provenance="UNAVAILABLE"
        description="Measurements, provenance summaries, and diagnostic findings will appear here after persisted runs are created through the Measurement Engine."
      />
    </div>
  );
}
