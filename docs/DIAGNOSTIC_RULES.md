# Diagnostic Rules

The Intelligence Engine produces `BottleneckFinding` records exclusively from persisted normalized `MetricSample` records, `HardwareProfile`, and `ModelSpec`. It never imports measurement collectors or adapters.

## Honesty Contract

- Every finding carries a `provenance` tag (`MEASURED`, `SIMULATED`, `ESTIMATED`, `THEORETICAL`, or `UNAVAILABLE`).
- Every finding with `status = DETECTED` must cite at least one supporting `MetricSample` ID in `supporting_metric_ids`.
- When evidence is incomplete, conflicting, or unverified (for example missing achieved bandwidth counters or unverified GPU co-location), return `status = INSUFFICIENT_EVIDENCE` and populate `missing_evidence_json`.
- When evidence is sufficient and shows no material bottleneck, return `status = NO_SIGNIFICANT_BOTTLENECK_DETECTED`.
- Never force a finding.

## Planned Diagnostic Categories

| Category | Required Evidence | Key Caution |
| --- | --- | --- |
| `MEMORY_BANDWIDTH_BOUND` | Achieved DRAM bandwidth or corroborated DCGM `DRAM_ACTIVE` + low SM activity + decode phase profile | Do not claim achieved GB/s from NVML memory-controller % alone; mark `INSUFFICIENT_EVIDENCE` if signals conflict or are absent |
| `COMPUTE_BOUND` | High SM utilization + estimated arithmetic intensity near/above ridge point + scaling behavior | Note kernel efficiency and `ESTIMATED` roofline assumptions |
| `VRAM_CAPACITY_PRESSURE` | VRAM allocated/total bytes, KV-cache usage, preemption/eviction counters | Keep VRAM capacity strictly separate from bandwidth |
| `SCHEDULING_OR_QUEUEING` | Elevated queue wait time, TTFT growth vs. actual dispatch rate, in-flight saturation | Distinguish overload (`overload_policy`) from GPU execution time |
| `PREFIX_CACHE_CONTENTION` | vLLM prefix-cache hit/miss counters + recorded `cache_control` mode | Verify whether prompt prefix randomization was active |
| `CPU_OR_TOKENIZATION_OVERHEAD` | Host dispatch lag (`target_arrival_rate_rps` vs. `actual_dispatch_rate_rps`), low GPU activity during active load | Require co-located host telemetry when asserting host saturation |
| `TELEMETRY_MISATTRIBUTION` | Unverified `collector_host_id` / `gpu_uuid` or missing process-to-GPU mapping | Mark relationship `UNAVAILABLE` and suppress hardware root-cause claims |

## Thresholds and Transparency

All numeric thresholds used by a rule are recorded inside `thresholds_json`, known caveats in `limitations_json`, and absent required signals in `missing_evidence_json`. Findings evaluated over `SIMULATED` data must remain tagged `SIMULATED` and never be labeled as real hardware diagnostics.
