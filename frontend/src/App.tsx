import { QueryClient } from "@tanstack/react-query";
import { Activity, FlaskConical, Gauge, LayoutDashboard, Menu, X } from "lucide-react";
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
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [mobileOpen, setMobileOpen] = useState(false);

  function openBenchmark(id: string) {
    setSelectedRunId(id);
    setActiveSection("benchmarks");
    setMobileOpen(false);
  }

  function navigate(section: NavSection) {
    setActiveSection(section);
    setMobileOpen(false);
  }

  return (
    <div className="flex min-h-screen flex-col bg-canvas text-slate-100 md:flex-row">
      {/* Mobile top bar */}
      <header className="flex items-center justify-between border-b border-border bg-panel px-4 py-3 md:hidden">
        <div>
          <div className="text-[10px] font-semibold uppercase tracking-widest text-accent">
            Inference Lab
          </div>
          <div className="text-sm font-semibold text-slate-100">AI Performance Intelligence</div>
        </div>
        <button
          type="button"
          aria-label={mobileOpen ? "Close navigation" : "Open navigation"}
          aria-expanded={mobileOpen}
          onClick={() => setMobileOpen((v) => !v)}
          className="rounded border border-border p-1.5 text-slate-300 hover:bg-slate-800"
        >
          {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
        </button>
      </header>

      <aside
        className={`${
          mobileOpen ? "flex" : "hidden"
        } w-full flex-col border-b border-border bg-panel md:flex md:w-60 md:shrink-0 md:border-b-0 md:border-r`}
      >
        <div className="hidden border-b border-border px-5 py-5 md:block">
          <div className="text-[10px] font-semibold uppercase tracking-widest text-accent">
            Inference Lab
          </div>
          <h1 className="mt-1 text-base font-semibold text-slate-100">
            AI Performance Intelligence
          </h1>
        </div>

        <nav aria-label="Primary navigation" className="flex-1 space-y-1 px-3 py-3 md:py-4">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const isActive = activeSection === id;
            return (
              <button
                key={id}
                type="button"
                aria-current={isActive ? "page" : undefined}
                onClick={() => navigate(id)}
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

        <div className="border-t border-border px-5 py-3 text-[11px] leading-snug text-slate-500">
          Every displayed metric reflects backend data and explicit provenance.
        </div>
      </aside>

      <main className="min-w-0 flex-1 overflow-y-auto px-4 py-5 sm:px-6 md:px-8 md:py-7">
        {activeSection === "overview" && (
          <OverviewPage
            onOpenBenchmark={openBenchmark}
            onOpenExperiments={() => navigate("experiments")}
          />
        )}
        {activeSection === "benchmarks" && <BenchmarksPage initialRunId={selectedRunId} />}
        {activeSection === "profiler" && <ProfilerPage initialRunId={selectedRunId} />}
        {activeSection === "experiments" && <ExperimentsPage onOpenBenchmark={openBenchmark} />}
      </main>
    </div>
  );
}

export default AppShell;
