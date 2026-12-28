# Data Model

All canonical entities are implemented with SQLAlchemy 2 ORM models (`backend/app/data/models.py`), validated with Pydantic v2 schemas (`backend/app/data/schemas.py`), and managed exclusively via Alembic migrations (`backend/alembic/`) on SQLite. Primary keys are UUID strings for portability and safe external references.

- Default SQLite file: `backend/ai_perf_intel.db` (resolved relative to `backend/`, independent of working directory).
- Override via `AIPI_DATABASE_URL`; relative SQLite paths resolve against `backend/`, while absolute paths, `:memory:`, and non-SQLite URLs are preserved unchanged.
- Application startup never calls `Base.metadata.create_all()`. Apply migrations explicitly with `alembic upgrade head` from `backend/`.
- Foreign-key enforcement (`PRAGMA foreign_keys=ON`) is enabled on every runtime SQLite connection.
- `GET /api/v1/ready` verifies `alembic_version`, the current head revision, and all 7 tables below (`model_specs`, `hardware_profiles`, `workloads`, `benchmark_runs`, `metric_samples`, `bottleneck_findings`, `experiment_comparisons`).

## Entity Overview

```mermaid
erDiagram
    WORKLOAD ||--o{ BENCHMARK_RUN : defines
    MODEL_SPEC ||--o{ BENCHMARK_RUN : targets
    HARDWARE_PROFILE ||--o{ BENCHMARK_RUN : executes_on
    BENCHMARK_RUN ||--o{ METRIC_SAMPLE : emits
    BENCHMARK_RUN ||--o{ BOTTLENECK_FINDING : yields
    BENCHMARK_RUN ||--o{ EXPERIMENT_COMPARISON : baseline
    BENCHMARK_RUN ||--o{ EXPERIMENT_COMPARISON : candidate
```

## Provenance Tags

Every metric and finding uses one of five tags defined in `ProvenanceTag`:

- `MEASURED`: Directly observed from a real workload run, hardware API, profiler counter, or live endpoint.
- `SIMULATED`: Produced by synthetic generators, mocks, or deterministic test fixtures.
- `ESTIMATED`: Derived analytically from measured or known inputs (e.g., roofline arithmetic intensity).
- `THEORETICAL`: Hardware datasheet or theoretical ceiling value (e.g., peak FLOPS or `peak_memory_bandwidth_gbps`).
- `UNAVAILABLE`: Required signal could not be collected, verified, or safely attributed.

## Entities

### `ModelSpec` (`model_specs`)
Captures architecture and precision metadata needed for compatibility checks and analytical modeling:
`id`, `model_name`, `model_revision`, `tokenizer_revision`, `num_layers`, `hidden_size`, `num_attention_heads`, `num_kv_heads`, `head_dim`, `intermediate_size`, `vocab_size`, `param_count_b`, `weight_dtype`, `kv_dtype`, `metadata_json`, `created_at`, `updated_at`.

Validation checks (when fields are present):
- Dimensions and `param_count_b` must be positive.
- If `hidden_size`, `num_attention_heads`, and `head_dim` are present: `num_attention_heads * head_dim == hidden_size`.
- If `hidden_size` and `num_attention_heads` are present: `hidden_size % num_attention_heads == 0`.
- If `num_attention_heads` and `num_kv_heads` are present: `num_kv_heads <= num_attention_heads` and `num_attention_heads % num_kv_heads == 0`.

### `HardwareProfile` (`hardware_profiles`)
Separates discovered host facts from theoretical hardware specifications:
`id`, `gpu_model`, `gpu_architecture`, `gpu_uuid`, `compute_capability`, `memory_type`, `memory_capacity_gb`, `peak_memory_bandwidth_gbps`, `peak_compute_tflops`, `precision_support`, `hardware_spec_source`, `hardware_spec_provenance`, `discovered_fields_json`, `theoretical_fields_json`, `created_at`, `updated_at`.

Rules:
- Use `peak_memory_bandwidth_gbps` (never `peak_hbm_bandwidth_gbps`) to support both HBM and GDDR GPUs.
- Keep `discovered_fields_json` and `theoretical_fields_json` strictly disjoint; discovered observations must never be mixed into theoretical specs.

### `Workload` (`workloads`)
Defines reproducible text-generation workload parameters:
`id`, `workload_name`, `workload_type`, `prompt_length`, `output_length`, `arrival_rate_rps`, `concurrency`, `seed`, `cache_control`, `metadata_json`, `created_at`, `updated_at`.

### `BenchmarkRun` (`benchmark_runs`)
Represents a single independent benchmark trial:
`id`, `workload_id`, `model_spec_id`, `hardware_profile_id`, `status`, `full_vllm_launch_command`, `vllm_version`, `experiment_id`, `configuration_label`, `artifact_filename`, `artifact_sha256`, `repetition_group_id`, `repetition_index`, `target_arrival_rate_rps`, `actual_dispatch_rate_rps`, `concurrency`, `max_in_flight_requests`, `overload_policy`, `warmup_request_count`, `measured_request_count`, `model_revision`, `tokenizer_revision`, `collector_host_id`, `gpu_uuid`, `environment_snapshot_json`, `started_at`, `completed_at`, `created_at`, `updated_at`.

Security rule: `full_vllm_launch_command` is validated to reject embedded credentials, API keys, or tokens. Migration `0003_experiment_artifact_fields` added `experiment_id`, `configuration_label`, `artifact_filename`, and `artifact_sha256` with indexes for idempotent experiment grouping and artifact provenance.

### `MetricSample` (`metric_samples`)
Stores normalized observations alongside raw metric identity and provenance:
`id`, `benchmark_id`, `metric_name`, `value`, `unit`, `timestamp`, `source`, `provenance`, `labels_json`, `raw_metric_name`, `created_at`.

Rules:
- When `provenance == UNAVAILABLE`, `value` must be `NULL` (never substitute zero).
- Non-`UNAVAILABLE` samples must have a finite numeric `value`.
- Raw Prometheus/collector metric names are preserved in `raw_metric_name`.

### `BottleneckFinding` (`bottleneck_findings`)
Records an evidence-backed analytical diagnosis:
`id`, `benchmark_id`, `category`, `severity`, `confidence`, `status`, `explanation`, `supporting_metric_ids`, `thresholds_json`, `limitations_json`, `missing_evidence_json`, `provenance`, `created_at`, `updated_at`.

Rules:
- Every finding carries a provenance tag and references supporting `MetricSample` IDs.
- Findings with `status == DETECTED` must include at least one supporting `MetricSample` ID.
- When evidence is insufficient or clean, use `INSUFFICIENT_EVIDENCE` or `NO_SIGNIFICANT_BOTTLENECK_DETECTED`.

### `ExperimentComparison` (`experiment_comparisons`)
Compares a baseline run against a separate candidate run:
`id`, `baseline_run_id`, `candidate_run_id`, `flag_diff_json`, `performance_delta_json`, `quality_baseline`, `quality_candidate`, `quality_delta`, `quality_status`, `outcome`, `created_at`, `updated_at`.

Rules:
- `baseline_run_id` and `candidate_run_id` must refer to distinct runs.
- `outcome` must not be marked `IMPROVED` when `quality_status` is `UNVERIFIED` or `DEGRADED`.
