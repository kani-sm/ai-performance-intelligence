# Measurement Methodology

The Measurement Engine records factual observations with explicit provenance and physical units. It never fabricates missing signals or silently substitutes zeros.

## Separate Hardware Concepts

These six concepts must stay distinct across schemas, storage, analytics, and UI labels:

| Concept | Physical Meaning | Unit | Typical Provenance |
| --- | --- | --- | --- |
| GPU SM utilization | Compute engine occupancy/activity | `%` | `MEASURED` |
| VRAM capacity utilization | Allocated vs. total GPU memory capacity | `bytes` / `%` | `MEASURED` |
| NVML memory-controller utilization | Fraction of sample period reading/writing memory (**not** bandwidth) | `%` | `MEASURED` |
| DCGM `DRAM_ACTIVE` | Fraction of cycles the DRAM interface is active (corroborating signal, **not** GB/s) | ratio / `%` | `MEASURED` |
| Achieved DRAM bandwidth | Actual bytes transferred per second | `GB/s` | `MEASURED` only via validated profiler counters, else `UNAVAILABLE` |
| Theoretical peak memory bandwidth | Hardware specification maximum (`peak_memory_bandwidth_gbps`) | `GB/s` | `THEORETICAL` |

## Workload Execution Controls

Every `BenchmarkRun` records:
- **Load generation:** `target_arrival_rate_rps`, `actual_dispatch_rate_rps`, `concurrency`, `max_in_flight_requests`, `overload_policy`.
- **Steady-state isolation:** `warmup_request_count` separated from `measured_request_count`.
- **Reproducibility:** `seed`, `model_revision`, `tokenizer_revision`, `vllm_version`, `environment_snapshot_json`.
- **Prefix cache control:** Modern vLLM versions may enable automatic prefix caching by default. Ordinary baseline benchmarks must use unique or randomized prompt prefixes and record `cache_control` unless cache-hit behavior is the explicit experiment variable.

## vLLM Telemetry Rules

1. Record the exact installed `vllm_version` for every session.
2. Inspect `/metrics` and persist `raw_metric_name`, labels, and raw value before mapping to canonical metric names.
3. Never assume Prometheus metric names or label schemas are identical across vLLM versions.
4. Keep credentials, authorization headers, and secret environment variables out of `full_vllm_launch_command` and logs.

## Co-location and Attribution

- Host-level NVML/DCGM telemetry may only be attached when the collector runs on the same physical host as the target GPU and vLLM process.
- Record `collector_host_id` and `gpu_uuid` and verify NVML visibility and process-to-GPU association where supported.
- If co-location or process association cannot be verified (including endpoints behind SSH tunnels or proxies appearing on `localhost`), mark host-level telemetry relationships `UNAVAILABLE`.

## Missing Data Policy

If a signal cannot be collected or verified, persist either an explicit `UNAVAILABLE` sample with `value = NULL` or record it in `missing_evidence_json` on downstream findings. Never substitute `0` or synthetic defaults.
