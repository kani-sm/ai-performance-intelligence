# Experiment Design

The Experimentation Engine compares a baseline configuration against a validated candidate configuration while keeping safety and statistical rigor mandatory.

## Safety Model: Export Mode First

- Startup flags (e.g., `--dtype`, `--gpu-memory-utilization`, `--max-model-len`, `--tensor-parallel-size`, quantization flags) typically require restarting vLLM.
- The system operates in **export mode** initially: it validates allowlisted options against hardware compatibility (`compute_capability`, VRAM capacity, dtype support) and emits a reviewable launch command plus explicit `flag_diff_json`.
- **Never** silently restart an external inference server or modify production configuration automatically.
- Use **separate candidate server processes** for comparisons.
- **Never** claim a candidate flag took effect without verifying it against the running server's observed configuration and `environment_snapshot_json`.
- **Explicit user approval** is required before executing any experiment or launching/stopping processes.

## Independent Repetitions & Statistics

- Group repeated trials under a shared `repetition_group_id` with sequential `repetition_index`.
- Require **at least three (3) independent repetitions** for initial baseline-vs-candidate comparisons.
- **Never** treat individual requests within a single benchmark run as independent experiment repetitions.
- Three repetitions do **not** prove statistical significance. Report dispersion (min, median, max, standard deviation, or confidence intervals) alongside central tendency.
- Increase repetition counts when variance is high or confidence intervals overlap.

## Controlled Variables

Hold these fixed unless the variable is the explicit experiment diff:
- `model_spec_id`, `model_revision`, `tokenizer_revision`
- `hardware_profile_id` and `gpu_uuid`
- `vllm_version` (unless upgrading vLLM is the experiment)
- `workload_id`, `seed`, `cache_control`, `warmup_request_count`, `measured_request_count`

## Outcome Gating

An `ExperimentComparison` records `flag_diff_json`, `performance_delta_json`, quality evaluation fields, `quality_status`, and `outcome`. An optimization must **never** be marked `IMPROVED` solely from throughput or latency gains when output quality is `UNVERIFIED` or `DEGRADED`.

## Implemented Experimentation Workflow (Step 5)

- **Capability registry (`app.experimentation.capability_registry`)**: Allowlisted vLLM flags, version checks, hardware compatibility rules (blocking native FP8 W8A8 and FP8 KV cache on SM < 8.9 such as A10/T4, BF16 on SM < 8.0, and redundant `--enable-prefix-caching` on vLLM >= 0.8.0), and safe `shlex.join` command building.
- **Recommendations (`app.experimentation.recommendations`)**: Generated strictly from persisted `DETECTED` `BottleneckFinding` IDs with `estimated_performance_impact = "Unknown — requires experiment"`.
- **Export Mode (`app.experimentation.export_mode`)**: Emits launch command, flag diff, compatibility report, restart requirement, rollback command, and reproduction instructions without restarting external servers. Verifies observed candidate configuration (`VERIFIED` / `MISMATCH` / `UNVERIFIED`).
- **Statistical comparison (`app.experimentation.comparison`)**: Independent trial-level means, std devs, 95% CIs, Welch's difference CIs, CV noise flags, and explicit `UNAVAILABLE` achieved DRAM bandwidth when profiler counters are absent.
- **Persisted outcomes (`app.experimentation.outcomes`)**: Stores `OptimizationOutcome` decisions (`OPTIMIZATION_ACCEPTED`, `QUALITY_REJECTED`, `QUALITY_UNVERIFIED`, `PERFORMANCE_REGRESSED`, `EXPERIMENT_FAILED`, `CONFIG_MISMATCH`, `INCONCLUSIVE`, `NEUTRAL`).
