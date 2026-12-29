import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import AppShell from "./App";

function renderApp() {
  const client = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
    },
  });
  return render(
    <QueryClientProvider client={client}>
      <AppShell />
    </QueryClientProvider>,
  );
}

function mockBackendFetch(options?: { withData?: boolean }) {
  const withData = options?.withData ?? false;
  return vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
    const url = String(input);
    const json = (data: unknown) => ({ ok: true, status: 200, json: async () => data });
    if (url.includes("/api/v1/health")) {
      return json({
        status: "ok",
        service: "ai-performance-intelligence",
        version: "0.1.0",
        environment: "test",
        database_status: "ok",
        timestamp: "2026-12-29T00:00:00Z",
      });
    }
    if (url.includes("/api/v1/ready")) {
      return json({
        status: "ready",
        database_connected: true,
        alembic_version_table_present: true,
        current_revision: "0005_experimentation_and_quality",
        expected_revision: "0005_experimentation_and_quality",
        schema_at_head: true,
        expected_tables: [],
        present_tables: [],
        missing_tables: [],
        issues: [],
        timestamp: "2026-12-29T00:00:00Z",
      });
    }
    if (url.includes("/api/v1/hardware")) {
      return json({
        items: withData
          ? [
              {
                id: "hw-1",
                gpu_model: "Tesla T4",
                gpu_uuid: "GPU-TEST-UUID",
                hardware_spec_provenance: "MEASURED",
                created_at: "2026-12-29T00:00:00Z",
                updated_at: "2026-12-29T00:00:00Z",
              },
            ]
          : [],
        total: withData ? 1 : 0,
        limit: 100,
        offset: 0,
      });
    }
    if (url.includes("/diagnostics")) {
      return json({
        benchmark_id: "RUN_TEST_1",
        overall_provenance: "MEASURED",
        detected_count: withData ? 1 : 0,
        insufficient_evidence_count: withData ? 1 : 0,
        healthy_count: 0,
        summary_warnings: [],
        assessments: withData
          ? [
              {
                rule_id: "RULE_CAP",
                categorical_confidence: "MEDIUM",
                observed_values: {},
                alternative_explanations: [],
                suggested_next_measurement: "Inspect KV cache.",
                finding: {
                  benchmark_id: "RUN_TEST_1",
                  category: "CAPACITY_RELATED_SCHEDULER_QUEUING",
                  severity: "MEDIUM",
                  confidence: null,
                  status: "DETECTED",
                  explanation: "Capacity waiting observed.",
                  supporting_metric_ids: ["sample-12345678"],
                  thresholds_json: null,
                  limitations_json: [],
                  missing_evidence_json: [],
                  alternative_explanations: [],
                  suggested_next_measurement: null,
                  provenance: "MEASURED",
                },
              },
              {
                rule_id: "RULE_C",
                categorical_confidence: "UNAVAILABLE",
                observed_values: {},
                alternative_explanations: [],
                suggested_next_measurement: "Collect achieved DRAM bandwidth.",
                finding: {
                  benchmark_id: "RUN_TEST_1",
                  category: "MEMORY_BANDWIDTH_BOUND_DECODE",
                  severity: "INFO",
                  confidence: null,
                  status: "INSUFFICIENT_EVIDENCE",
                  explanation: "Missing achieved DRAM bandwidth.",
                  supporting_metric_ids: [],
                  thresholds_json: null,
                  limitations_json: [],
                  missing_evidence_json: ["dram_bandwidth_achieved_gbps"],
                  alternative_explanations: [],
                  suggested_next_measurement: "Collect achieved DRAM bandwidth.",
                  provenance: "UNAVAILABLE",
                },
              },
            ]
          : [],
      });
    }
    if (url.includes("/roofline")) {
      return json({
        hardware_profile_id: "hw-1",
        gpu_model: "Tesla T4",
        model_spec_id: "ms-1",
        model_name: "Qwen/Qwen2.5-1.5B-Instruct",
        precision: null,
        phase: "decode",
        compute_roof_tflops: null,
        compute_roof_provenance: "UNAVAILABLE",
        memory_bandwidth_roof_gbps: null,
        memory_bandwidth_roof_provenance: "UNAVAILABLE",
        ridge_point_flops_per_byte: null,
        arithmetic_intensity_flops_per_byte: null,
        arithmetic_intensity_provenance: "UNAVAILABLE",
        attainable_tflops: null,
        observed_tflops: null,
        observed_tflops_provenance: "UNAVAILABLE",
        observed_tflops_method: null,
        achieved_dram_bandwidth_gbps: null,
        achieved_dram_bandwidth_provenance: "UNAVAILABLE",
        bound_classification: "UNAVAILABLE",
        uncertainty_notes: [],
        assumptions: [],
        missing_inputs: ["hardware_profile.peak_memory_bandwidth_gbps"],
        provenance: "UNAVAILABLE",
      });
    }
    if (url.includes("/metrics")) {
      return json({
        items: withData
          ? [
              {
                id: "m1",
                benchmark_id: "RUN_TEST_1",
                metric_name: "output_tokens_per_sec",
                value: 148.9,
                unit: "tokens/s",
                timestamp: "2026-12-29T00:00:01Z",
                source: "colab_experiment_results",
                provenance: "MEASURED",
                labels_json: null,
                raw_metric_name: null,
                created_at: "2026-12-29T00:00:01Z",
              },
              {
                id: "m2",
                benchmark_id: "RUN_TEST_1",
                metric_name: "client_ttft_mean_ms",
                value: null,
                unit: "ms",
                timestamp: "2026-12-29T00:00:01Z",
                source: "colab_experiment_results",
                provenance: "UNAVAILABLE",
                labels_json: null,
                raw_metric_name: null,
                created_at: "2026-12-29T00:00:01Z",
              },
            ]
          : [],
        total: withData ? 2 : 0,
        limit: 500,
        offset: 0,
      });
    }
    if (url.includes("/findings")) {
      return json({ items: [], total: 0, limit: 50, offset: 0 });
    }
    if (url.includes("/api/v1/benchmarks/RUN_TEST_1")) {
      return json({
        id: "RUN_TEST_1",
        workload_id: "w1",
        model_spec_id: "ms1",
        hardware_profile_id: "hw1",
        status: "COMPLETED",
        full_vllm_launch_command: null,
        vllm_version: "0.34.0",
        experiment_id: "EXP_TEST",
        configuration_label: "BASELINE",
        artifact_filename: "results.json",
        artifact_sha256: "abcdef1234567890",
        repetition_group_id: "GRP_1",
        repetition_index: 0,
        target_arrival_rate_rps: null,
        actual_dispatch_rate_rps: null,
        concurrency: 80,
        max_in_flight_requests: null,
        overload_policy: null,
        warmup_request_count: null,
        measured_request_count: 80,
        model_revision: null,
        tokenizer_revision: null,
        collector_host_id: null,
        gpu_uuid: "GPU-TEST-UUID",
        environment_snapshot_json: null,
        started_at: "2026-12-29T00:00:00Z",
        completed_at: "2026-12-29T00:01:00Z",
        created_at: "2026-12-29T00:00:00Z",
        updated_at: "2026-12-29T00:01:00Z",
        model_spec: { id: "ms1", model_name: "Qwen/Qwen2.5-1.5B-Instruct" },
        hardware_profile: { id: "hw1", gpu_model: "Tesla T4" },
        workload: { id: "w1", workload_name: "wl-1", prompt_length: 3055, output_length: 512, cache_control: null },
        metric_sample_count: 2,
        unavailable_sample_count: 1,
        finding_count: 0,
        missing_evidence_summary: {},
      });
    }
    if (url.includes("/api/v1/benchmarks")) {
      return json({
        items: withData
          ? [
              {
                id: "RUN_TEST_1",
                workload_id: "w1",
                model_spec_id: "ms1",
                hardware_profile_id: "hw1",
                status: "COMPLETED",
                full_vllm_launch_command: null,
                vllm_version: "0.34.0",
                experiment_id: "EXP_TEST",
                configuration_label: "BASELINE",
                artifact_filename: "results.json",
                artifact_sha256: "abcdef1234567890",
                repetition_group_id: "GRP_1",
                repetition_index: 0,
                target_arrival_rate_rps: null,
                actual_dispatch_rate_rps: null,
                concurrency: 80,
                max_in_flight_requests: null,
                overload_policy: null,
                warmup_request_count: null,
                measured_request_count: 80,
                model_revision: null,
                tokenizer_revision: null,
                collector_host_id: null,
                gpu_uuid: "GPU-TEST-UUID",
                environment_snapshot_json: null,
                started_at: "2026-12-29T00:00:00Z",
                completed_at: "2026-12-29T00:01:00Z",
                created_at: "2026-12-29T00:00:00Z",
                updated_at: "2026-12-29T00:01:00Z",
                model_name: "Qwen/Qwen2.5-1.5B-Instruct",
                gpu_model: "Tesla T4",
                workload_name: "wl-1",
              },
            ]
          : [],
        total: withData ? 1 : 0,
        limit: 50,
        offset: 0,
      });
    }
    if (url.includes("/api/v1/outcomes")) {
      return json({
        items: withData
          ? [
              {
                id: "out-rej",
                experiment_id: "exp-1",
                comparison_id: null,
                baseline_config_json: {},
                candidate_config_json: {},
                actual_applied_config_json: null,
                hardware_snapshot_json: {},
                workload_snapshot_json: {},
                model_snapshot_json: {},
                benchmark_results_json: {},
                statistical_comparison_json: { performance_summary: "IMPROVED", metrics: {} },
                baseline_quality_eval_id: "q1",
                candidate_quality_eval_id: "q2",
                quality_comparison_json: {
                  quality_status: "DEGRADED",
                  violations: ["task_accuracy regressed"],
                  baseline_metrics: { task_accuracy: 1.0 },
                  candidate_metrics: { task_accuracy: 0.8 },
                  deltas: { task_accuracy: -0.2 },
                },
                acceptance_thresholds_json: {},
                quality_status: "DEGRADED",
                final_decision: "QUALITY_REJECTED",
                failure_reasons_json: [],
                prediction_error_json: null,
                provenance: "SIMULATED",
                created_at: "2026-12-29T00:00:00Z",
                updated_at: "2026-12-29T00:00:00Z",
              },
            ]
          : [],
        total: withData ? 1 : 0,
        limit: 100,
        offset: 0,
      });
    }
    return json({ items: [], total: 0, limit: 100, offset: 0 });
  });
}

describe("AppShell", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders four pages with real empty states when DB has no rows", async () => {
    vi.stubGlobal("fetch", mockBackendFetch({ withData: false }));
    renderApp();

    await waitFor(() => {
      expect(screen.getByText("0.1.0")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Benchmarks" }));
    expect(screen.getByRole("heading", { name: "Benchmarks" })).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText("No benchmark runs found")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Profiler" }));
    expect(screen.getByRole("heading", { name: "Profiler" })).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText("No profiler telemetry captured")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Experiments" }));
    expect(screen.getByRole("heading", { name: "Experiments" })).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText("No optimization outcomes recorded")).toBeInTheDocument();
    });
  });

  it("displays provenance, unavailable roofline, NVML semantics, and QUALITY_REJECTED", async () => {
    vi.stubGlobal("fetch", mockBackendFetch({ withData: true }));
    renderApp();

    await waitFor(() => {
      expect(screen.getByText("Tesla T4")).toBeInTheDocument();
      expect(screen.getByText("148.90")).toBeInTheDocument();
      expect(screen.getByText("CAPACITY_RELATED_SCHEDULER_QUEUING")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Profiler" }));
    await waitFor(() => {
      expect(screen.getByText("ROOFLINE PLOT UNAVAILABLE")).toBeInTheDocument();
      expect(screen.getByText("NVML Memory-Controller Utilization")).toBeInTheDocument();
      expect(screen.getByText(/NOT achieved bandwidth in GB\/s/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Experiments" }));
    await waitFor(() => {
      expect(screen.getAllByText("QUALITY_REJECTED").length).toBeGreaterThan(0);
      expect(screen.getByText("task_accuracy regressed")).toBeInTheDocument();
    });
  });

  it("shows unreachable status when backend health request fails", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("offline")));
    renderApp();

    await waitFor(() => {
      expect(screen.getByText(/Backend API unreachable/i)).toBeInTheDocument();
    });
  });
});
