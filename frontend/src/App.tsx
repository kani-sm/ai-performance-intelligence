import { QueryClient } from "@tanstack/react-query";
import { Activity, FlaskConical, Gauge, LayoutDashboard } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { useState } from "react";
import { BenchmarksPage } from "./pages/BenchmarksPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { OverviewPage } from "./pages/OverviewPage";
import { ProfilerPage } from "./pages/ProfilerPage";

export type NavSection = "overview" | "benchmarks" | "profiler" | "experiments";

interface NavItem {
  id: NavSection;
  label: string;
  icon: LucideIcon;
}

const NAV_ITEMS: NavItem[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "benchmarks", label: "Benchmarks", icon: Gauge },
  { id: "profiler", label: "Profiler", icon: Activity },
  { id: "experiments", label: "Experiments", icon: FlaskConical },
];

export const defaultQueryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: false,
      refetchOnWindowFocus: false,
    },
  },
});

export function AppShell() {
  const [activeSection, setActiveSection] = useState<NavSection>("overview");

  return (
    <div className="flex min-h-screen bg-canvas text-slate-100">
      <aside className="flex w-64 flex-col border-r border-border bg-panel">
        <div className="border-b border-border px-5 py-5">
          <div className="text-xs font-semibold uppercase tracking-widest text-accent">
            Inference Lab
          </div>
          <h1 className="mt-1 text-base font-semibold text-slate-100">
            AI Performance Intelligence
          </h1>
        </div>

        <nav aria-label="Primary navigation" className="flex-1 space-y-1 px-3 py-4">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const isActive = activeSection === id;
            return (
              <button
                key={id}
                type="button"
                aria-current={isActive ? "page" : undefined}
                onClick={() => setActiveSection(id)}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-slate-800/90 text-accent"
                    : "text-slate-400 hover:bg-slate-800/50 hover:text-slate-200"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{label}</span>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-border px-5 py-4 text-xs text-slate-500">
          Single-user MVP foundation. No fabricated metrics are displayed.
        </div>
      </aside>

      <main className="flex-1 overflow-y-auto px-8 py-8">
        {activeSection === "overview" && <OverviewPage />}
        {activeSection === "benchmarks" && <BenchmarksPage />}
        {activeSection === "profiler" && <ProfilerPage />}
        {activeSection === "experiments" && <ExperimentsPage />}
      </main>
    </div>
  );
}

export default AppShell;
