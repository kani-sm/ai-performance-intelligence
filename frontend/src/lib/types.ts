export type ProvenanceTag =
  | "MEASURED"
  | "SIMULATED"
  | "ESTIMATED"
  | "THEORETICAL"
  | "UNAVAILABLE";

export type FindingStatus =
  | "DETECTED"
  | "INSUFFICIENT_EVIDENCE"
  | "NO_SIGNIFICANT_BOTTLENECK_DETECTED";

export type FindingSeverity = "INFO" | "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";

export type QualityStatus = "VERIFIED" | "DEGRADED" | "INCONCLUSIVE" | "UNVERIFIED";

export type OptimizationDecision =
  | "OPTIMIZATION_ACCEPTED"
  | "QUALITY_REJECTED"
  | "QUALITY_UNVERIFIED"
  | "PERFORMANCE_REGRESSED"
  | "EXPERIMENT_FAILED"
  | "CONFIG_MISMATCH"
  | "INCONCLUSIVE"
  | "NEUTRAL";

export interface PageResponse<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

export interface HealthStatus {
  status: "ok" | "degraded";
  service: string;
  version: string;
  environment: string;
  database_status: "ok" | "error";
  timestamp: string;
}

export interface ReadinessStatus {
  status: "ready" | "not_ready";
  database_connected: boolean;
  alembic_version_table_present: boolean;
  current_revision: string | null;
  expected_revision: string | null;
  schema_at_head: boolean;
  expected_tables: string[];
  present_tables: string[];
  missing_tables: string[];
  issues: string[];
  timestamp: string;
}

export interface ModelSpec {
  id: string;
  model_name: string;
  model_revision: string | null;
  tokenizer_revision: string | null;
  num_layers: number | null;
  hidden_size: number | null;
  num_attention_heads: number | null;
  num_kv_heads: number | null;
  head_dim: number | null;
  intermediate_size: number | null;
  vocab_size: number | null;
  param_count_b: number | null;
  weight_dtype: string | null;
  kv_dtype: string | null;
  metadata_json: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
}

export interface HardwareProfile {
  id: string;
  gpu_model: string;
  gpu_architecture: string | null;
  gpu_uuid: string | null;
  compute_capability: string | null;
  memory_type: string | null;
  memory_capacity_gb: number | null;
  peak_memory_bandwidth_gbps: number | null;
  peak_compute_tflops: number | null;
  precision_support: string[] | Record<string, unknown> | null;
  hardware_spec_source: string | null;
  hardware_spec_provenance: ProvenanceTag;
  discovered_fields_json: Record<string, unknown> | null;
  theoretical_fields_json: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
}

export interface Workload {
  id: string;
  workload_name: string;
  workload_type: string;
  prompt_length: number | null;
  output_length: number | null;
  arrival_rate_rps: number | null;
  concurrency: number | null;
  seed: number | null;
  cache_control: string | null;
  metadata_json: Record<string, unknown> | null;
}

export interface BenchmarkRunSummary {
  id: string;
  workload_id: string;
  model_spec_id: string;
  hardware_profile_id: string;
  status: string;
  full_vllm_launch_command: string | null;
  vllm_version: string | null;
  experiment_id: string | null;
  configuration_label: string | null;
  artifact_filename: string | null;
  artifact_sha256: string | null;
  repetition_group_id: string | null;
  repetition_index: number | null;
  target_arrival_rate_rps: number | null;
  actual_dispatch_rate_rps: number | null;
  concurrency: number | null;
  max_in_flight_requests: number | null;
  overload_policy: string | null;
  warmup_request_count: number | null;
  measured_request_count: number | null;
  model_revision: string | null;
  tokenizer_revision: string | null;
  collector_host_id: string | null;
  gpu_uuid: string | null;
  environment_snapshot_json: Record<string, unknown> | null;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
  updated_at: string;
  model_name: string | null;
  gpu_model: string | null;
  workload_name: string | null;
}

export interface BenchmarkRunDetail extends Omit<BenchmarkRunSummary, "model_name" | "gpu_model" | "workload_name"> {
  model_spec: ModelSpec | null;
  hardware_profile: HardwareProfile | null;
  workload: Workload | null;
  metric_sample_count: number;
  unavailable_sample_count: number;
  finding_count: number;
  missing_evidence_summary: Record<string, unknown>;
}

export interface MetricSample {
  id: string;
  benchmark_id: string;
  metric_name: string;
  value: number | null;
  unit: string;
  timestamp: string;
  source: string;
  provenance: ProvenanceTag;
  labels_json: Record<string, unknown> | null;
  raw_metric_name: string | null;
  created_at: string;
}

export interface BottleneckFinding {
  id?: string;
  benchmark_id: string;
  category: string;
  severity: FindingSeverity;
  confidence: number | null;
  status: FindingStatus;
  explanation: string;
  supporting_metric_ids: string[];
  thresholds_json: Record<string, unknown> | null;
  limitations_json: string[] | Record<string, unknown> | null;
  missing_evidence_json: string[] | Record<string, unknown> | null;
  alternative_explanations: string[] | null;
  suggested_next_measurement: string | null;
  provenance: ProvenanceTag;
  created_at?: string;
  updated_at?: string;
}

export interface DiagnosticAssessment {
  rule_id: string;
  finding: BottleneckFinding;
  categorical_confidence: "HIGH" | "MEDIUM" | "LOW" | "UNAVAILABLE";
  observed_values: Record<string, unknown>;
  alternative_explanations: string[];
  suggested_next_measurement: string | null;
}

export interface DiagnosticSuiteReport {
  benchmark_id: string;
  overall_provenance: ProvenanceTag;
  detected_count: number;
  insufficient_evidence_count: number;
  healthy_count: number;
  assessments: DiagnosticAssessment[];
  summary_warnings: string[];
}

export interface RooflineResult {
  hardware_profile_id: string | null;
  gpu_model: string | null;
  model_spec_id: string | null;
  model_name: string | null;
  precision: string | null;
  phase: "prefill" | "decode";
  compute_roof_tflops: number | null;
  compute_roof_provenance: ProvenanceTag;
  memory_bandwidth_roof_gbps: number | null;
  memory_bandwidth_roof_provenance: ProvenanceTag;
  ridge_point_flops_per_byte: number | null;
  arithmetic_intensity_flops_per_byte: number | null;
  arithmetic_intensity_provenance: ProvenanceTag;
  attainable_tflops: number | null;
  observed_tflops: number | null;
  observed_tflops_provenance: ProvenanceTag;
  observed_tflops_method: string | null;
  achieved_dram_bandwidth_gbps: number | null;
  achieved_dram_bandwidth_provenance: ProvenanceTag;
  bound_classification: "COMPUTE_BOUND" | "MEMORY_BANDWIDTH_BOUND" | "UNAVAILABLE";
  uncertainty_notes: string[];
  assumptions: string[];
  missing_inputs: string[];
  provenance: ProvenanceTag;
}

export interface ExperimentSummaryItem {
  experiment_id: string;
  run_count: number;
  configurations: string[];
  run_ids: string[];
  repetition_group_ids: string[];
  artifact_filenames: string[];
  artifact_sha256s: string[];
  earliest_started_at: string | null;
  latest_completed_at: string | null;
}

export interface OptimizationRecommendation {
  id: string;
  baseline_benchmark_id: string;
  finding_ids_json: string[];
  category: string;
  title: string;
  evidence_summary_json: Record<string, unknown>;
  suggested_config_change_json: Record<string, unknown>;
  hardware_compatibility_json: Record<string, unknown>;
  vllm_compatibility_json: Record<string, unknown>;
  model_compatibility_json: Record<string, unknown>;
  requires_restart: boolean;
  expected_direction: string;
  estimated_performance_impact: string;
  risks_json: string[];
  validation_procedure_json: string[];
  status: "PROPOSED" | "BLOCKED" | "EXPORTED" | "SUPERSEDED";
  provenance: ProvenanceTag;
  created_at: string;
  updated_at: string;
}

export interface OptimizationExperiment {
  id: string;
  name: string;
  recommendation_id: string | null;
  baseline_run_id: string;
  candidate_run_id: string | null;
  baseline_repetition_group_id: string | null;
  candidate_repetition_group_id: string | null;
  workload_id: string;
  model_spec_id: string;
  hardware_profile_id: string;
  baseline_config_json: Record<string, unknown>;
  proposed_candidate_config_json: Record<string, unknown>;
  actual_applied_config_json: Record<string, unknown> | null;
  flag_diff_json: {
    added?: Record<string, unknown>;
    removed?: Record<string, unknown>;
    changed?: Record<string, { baseline: unknown; candidate: unknown }>;
    changed_dimensions_count?: number;
    single_dimension_change?: boolean;
  };
  export_artifact_json: Record<string, unknown> | null;
  config_verification_status: "UNVERIFIED" | "VERIFIED" | "MISMATCH";
  config_verification_details_json: Record<string, unknown> | null;
  changed_dimensions_count: number;
  status: string;
  failure_reason: string | null;
  created_at: string;
  updated_at: string;
}

export interface OptimizationOutcome {
  id: string;
  experiment_id: string;
  comparison_id: string | null;
  baseline_config_json: Record<string, unknown>;
  candidate_config_json: Record<string, unknown>;
  actual_applied_config_json: Record<string, unknown> | null;
  hardware_snapshot_json: Record<string, unknown>;
  workload_snapshot_json: Record<string, unknown>;
  model_snapshot_json: Record<string, unknown>;
  benchmark_results_json: Record<string, unknown>;
  statistical_comparison_json: {
    baseline_trial_count?: number;
    candidate_trial_count?: number;
    min_repetitions_met?: boolean;
    performance_summary?: string;
    provenance?: ProvenanceTag;
    warnings?: string[];
    metrics?: Record<
      string,
      {
        metric: string;
        unit: string;
        provenance: ProvenanceTag;
        baseline_mean: number | null;
        candidate_mean: number | null;
        absolute_delta: number | null;
        relative_delta_pct: number | null;
        diff_ci95: [number, number] | null;
        statistically_significant: boolean;
        noisy_or_inconclusive: boolean;
        direction: string;
      }
    >;
  };
  baseline_quality_eval_id: string | null;
  candidate_quality_eval_id: string | null;
  quality_comparison_json: {
    quality_status?: QualityStatus;
    gate_decision?: string;
    paired_sample_count?: number;
    violations?: string[];
    warnings?: string[];
    baseline_metrics?: Record<string, unknown> | null;
    candidate_metrics?: Record<string, unknown> | null;
    deltas?: Record<string, unknown>;
    quantization_audit?: Record<string, unknown>;
  } | null;
  acceptance_thresholds_json: Record<string, unknown>;
  quality_status: QualityStatus;
  final_decision: OptimizationDecision;
  failure_reasons_json: string[];
  prediction_error_json: Record<string, unknown> | null;
  provenance: ProvenanceTag;
  created_at: string;
  updated_at: string;
}
