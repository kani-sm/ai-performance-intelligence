import { EmptyStatePanel } from "../components/EmptyStatePanel";

export function ProfilerPage() {
  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <header>
        <h2 className="text-2xl font-semibold tracking-tight text-slate-100">Profiler</h2>
        <p className="mt-1 text-sm text-slate-400">
          Hardware telemetry separation: GPU SM utilization, VRAM capacity, NVML memory-controller
          activity, DCGM DRAM_ACTIVE, achieved DRAM bandwidth, and theoretical peak bandwidth.
        </p>
      </header>

      <EmptyStatePanel
        title="No profiler telemetry captured"
        provenance="UNAVAILABLE"
        description="Host-level GPU telemetry is only attached when collector co-location and GPU UUID attribution are verified. NVML memory utilization is never displayed as achieved GB/s."
      />
    </div>
  );
}
