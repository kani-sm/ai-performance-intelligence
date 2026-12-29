import type {
  BenchmarkRunDetail,
  BenchmarkRunSummary,
  BottleneckFinding,
  DiagnosticSuiteReport,
  ExperimentSummaryItem,
  HardwareProfile,
  HealthStatus,
  MetricSample,
  ModelSpec,
  OptimizationExperiment,
  OptimizationOutcome,
  OptimizationRecommendation,
  PageResponse,
  ReadinessStatus,
  RooflineResult,
} from "./types";

export type { HealthStatus } from "./types";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...(init?.headers ?? {}),
    },
  });
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const err = (await response.json()) as { detail?: string };
      if (err?.detail) detail = err.detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthStatus> {
  return requestJson<HealthStatus>("/api/v1/health");
}

export function fetchReadiness(): Promise<ReadinessStatus> {
  return requestJson<ReadinessStatus>("/api/v1/ready");
}

export function fetchBenchmarks(params?: {
  experiment_id?: string;
  configuration_label?: string;
  status?: string;
  limit?: number;
  offset?: number;
}): Promise<PageResponse<BenchmarkRunSummary>> {
  const sp = new URLSearchParams();
  if (params?.experiment_id) sp.set("experiment_id", params.experiment_id);
  if (params?.configuration_label) sp.set("configuration_label", params.configuration_label);
  if (params?.status) sp.set("status", params.status);
  sp.set("limit", String(params?.limit ?? 50));
  sp.set("offset", String(params?.offset ?? 0));
  return requestJson<PageResponse<BenchmarkRunSummary>>(`/api/v1/benchmarks?${sp.toString()}`);
}

export function fetchBenchmarkDetail(benchmarkId: string): Promise<BenchmarkRunDetail> {
  return requestJson<BenchmarkRunDetail>(`/api/v1/benchmarks/${encodeURIComponent(benchmarkId)}`);
}

export function fetchBenchmarkMetrics(
  benchmarkId: string,
  params?: { metric_name?: string; provenance?: string; source?: string; limit?: number; offset?: number },
): Promise<PageResponse<MetricSample>> {
  const sp = new URLSearchParams();
  if (params?.metric_name) sp.set("metric_name", params.metric_name);
  if (params?.provenance) sp.set("provenance", params.provenance);
  if (params?.source) sp.set("source", params.source);
  sp.set("limit", String(params?.limit ?? 500));
  sp.set("offset", String(params?.offset ?? 0));
  return requestJson<PageResponse<MetricSample>>(
    `/api/v1/benchmarks/${encodeURIComponent(benchmarkId)}/metrics?${sp.toString()}`,
  );
}

export function fetchBenchmarkFindings(
  benchmarkId: string,
  params?: { limit?: number; offset?: number },
): Promise<PageResponse<BottleneckFinding>> {
  const sp = new URLSearchParams();
  sp.set("limit", String(params?.limit ?? 50));
  sp.set("offset", String(params?.offset ?? 0));
  return requestJson<PageResponse<BottleneckFinding>>(
    `/api/v1/benchmarks/${encodeURIComponent(benchmarkId)}/findings?${sp.toString()}`,
  );
}

export function fetchBenchmarkDiagnostics(benchmarkId: string): Promise<DiagnosticSuiteReport> {
  return requestJson<DiagnosticSuiteReport>(
    `/api/v1/benchmarks/${encodeURIComponent(benchmarkId)}/diagnostics`,
  );
}

export function fetchBenchmarkRoofline(
  benchmarkId: string,
  phase: "decode" | "prefill" = "decode",
): Promise<RooflineResult> {
  return requestJson<RooflineResult>(
    `/api/v1/benchmarks/${encodeURIComponent(benchmarkId)}/roofline?phase=${phase}`,
  );
}

export function fetchHardware(): Promise<PageResponse<HardwareProfile>> {
  return requestJson<PageResponse<HardwareProfile>>("/api/v1/hardware?limit=100");
}

export function fetchModels(): Promise<PageResponse<ModelSpec>> {
  return requestJson<PageResponse<ModelSpec>>("/api/v1/models?limit=100");
}

export function fetchGroupedExperiments(): Promise<PageResponse<ExperimentSummaryItem>> {
  return requestJson<PageResponse<ExperimentSummaryItem>>("/api/v1/experiments?limit=100");
}

export function fetchOptimizationExperiments(): Promise<PageResponse<OptimizationExperiment>> {
  return requestJson<PageResponse<OptimizationExperiment>>(
    "/api/v1/experiments/optimization?limit=100",
  );
}

export function fetchRecommendations(): Promise<PageResponse<OptimizationRecommendation>> {
  return requestJson<PageResponse<OptimizationRecommendation>>("/api/v1/recommendations?limit=100");
}

export function generateRecommendations(
  findingIds: string[],
): Promise<OptimizationRecommendation[]> {
  return requestJson<OptimizationRecommendation[]>("/api/v1/recommendations/generate", {
    method: "POST",
    body: JSON.stringify({ finding_ids: findingIds }),
  });
}

export function fetchOutcomes(): Promise<PageResponse<OptimizationOutcome>> {
  return requestJson<PageResponse<OptimizationOutcome>>("/api/v1/outcomes?limit=100");
}

export function latestMetric(
  samples: MetricSample[] | undefined,
  metricName: string,
): MetricSample | undefined {
  if (!samples?.length) return undefined;
  const matches = samples.filter((s) => s.metric_name === metricName);
  if (!matches.length) return undefined;
  const measured = matches.filter((s) => s.provenance !== "UNAVAILABLE" && s.value !== null);
  if (measured.length) {
    return measured[measured.length - 1];
  }
  return matches[matches.length - 1];
}

export function formatNumeric(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  if (Math.abs(value) >= 1000) return value.toLocaleString(undefined, { maximumFractionDigits: 1 });
  return value.toFixed(digits);
}

export async function copyToClipboard(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

export function downloadJsonFile(filename: string, payload: unknown): void {
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
