interface EmptyStatePanelProps {
  title: string;
  description: string;
  provenance: "MEASURED" | "SIMULATED" | "ESTIMATED" | "THEORETICAL" | "UNAVAILABLE";
}

export function EmptyStatePanel({ title, description, provenance }: EmptyStatePanelProps) {
  return (
    <section className="rounded-xl border border-dashed border-border bg-panel/60 p-8 text-center">
      <span className="inline-block rounded-full border border-slate-700 bg-slate-900 px-2.5 py-0.5 font-mono text-[11px] font-medium tracking-wide text-slate-300">
        {provenance}
      </span>
      <h3 className="mt-3 text-base font-medium text-slate-100">{title}</h3>
      <p className="mx-auto mt-2 max-w-xl text-sm leading-relaxed text-slate-400">{description}</p>
    </section>
  );
}
