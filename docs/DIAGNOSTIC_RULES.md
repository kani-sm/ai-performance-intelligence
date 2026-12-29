# Diagnostic Rules — Rule-to-Metric Mapping

The Intelligence Engine produces `BottleneckFinding` records exclusively from persisted normalized `MetricSample`, `BenchmarkRun`, `HardwareProfile`, `ModelSpec`, and `Workload` records. It **never** imports `app.measurement`, GPU collectors, benchmark runners, or adapters.

## Honesty & Confidence Contract

- Every metric and finding carries a provenance tag: `MEASURED`, `SIMULATED`, `ESTIMATED`, `THEORETICAL`, or `UNAVAILABLE`.
- Every `DETECTED` finding cites persisted `MetricSample.id` UUIDs in `supporting_metric_ids`.
- When required evidence is absent, return `INSUFFICIENT_EVIDENCE` with exact `missing_evidence_json` and `suggested_next_measurement`.
- When required evidence is complete and no rule condition holds, return `NO_SIGNIFICANT_BOTTLENECK_DETECTED`.
- **Coverage-based categorical confidence** (no arbitrary percentages; numeric `BottleneckFinding.confidence` stays `NULL`):
  - `HIGH`: All required and key optional corroborating signals present with `MEASURED` provenance and consistent readings.
  - `MEDIUM`: All required signals present, some optional corroborating signals absent (e.g., missing TTFT/TPOT or missing DCGM).
  - `LOW`: Minimal evidence, conflicting/high-variance context, or `SIMULATED` provenance.
  - `UNAVAILABLE`: `INSUFFICIENT_EVIDENCE`.

---

## Implemented Rules

### 0. `CAPACITY_RELATED_SCHEDULER_QUEUING` (Phase 1 — Preserved)
- **Module:** `backend/app/intelligence/scheduler_queuing.py`
- **Required metrics:** `vllm_kv_cache_usage_ratio` (`ratio`, `MEASURED`), `vllm_requests_running` (`requests`, `MEASURED`), `vllm_requests_waiting_by_reason[reason=capacity]` (`requests`, `MEASURED`), `vllm_preemptions_total` (`count`, `MEASURED`).
- **Optional metrics:** `vllm_requests_waiting_by_reason[reason=deferred]`, `vllm_requests_waiting`, `client_ttft_mean_ms`.
- **Thresholds:** No universal KV-cache threshold applied; triggers when `capacity_waiting > 0` co-occurs with measured KV-cache usage and active running requests.
- **Alternative explanations:** Scheduler batching policy limits, `max_num_seqs` cap, or non-KV-cache concurrency admission limits.
- **Preemption honesty:** Never infers preemption when counter delta is `0.0` or from histogram count.

### 1. Rule A — `KV_CACHE_PRESSURE_AND_PREEMPTION`
- **Rule ID:** `RULE_A_KV_CACHE_PRESSURE_AND_PREEMPTION`
- **Module:** `backend/app/intelligence/rules.py`
- **Required metrics:**
  - `vllm_kv_cache_usage_ratio` (`ratio`, source: `colab_vllm_telemetry` / `vllm_metrics`, provenance: `MEASURED`)
  - `vllm_preemptions_total` (`count`, source: `colab_vllm_telemetry` / `vllm_metrics`, provenance: `MEASURED`)
- **Optional metrics:**
  - `vllm_requests_waiting_by_reason[reason=capacity]` (`requests`)
  - `vllm_requests_running` (`requests`)
  - `gpu_vram_used_mib` or `gpu_vram_used_bytes` (`MiB` / `bytes`)
- **Detection criteria (calibration-configurable, recorded verbatim in `thresholds_json`):**
  - Preemption finding (`DETECTED`, `HIGH`) **requires** `preemption_counter_delta > 0` (direct counter evidence).
  - High KV-cache usage **without** preemption (`preemption_counter_delta == 0`) does **not** report preemption; returns `NO_SIGNIFICANT_BOTTLENECK_DETECTED` for preemption while documenting peak observed KV-cache usage and noting whether capacity waiting occurred (handled separately by `CAPACITY_RELATED_SCHEDULER_QUEUING`).
  - Never infers preemption from VRAM usage alone or from `vllm:request_num_preemptions_count`.
- **Alternative explanations:** High KV-cache allocation caused by `gpu_memory_utilization` pre-allocation or long sequence retention without triggering eviction; admission queuing absorbing load before eviction occurs.
- **Missing evidence → `INSUFFICIENT_EVIDENCE`:** Missing `vllm_kv_cache_usage_ratio` or missing `vllm_preemptions_total`.
- **Colab validation status:** Validated on held-out Tesla T4 traces for the **no-preemption** negative outcome (`preemption_counter_delta == 0.0` on all 7 runs); positive preemption trigger remains **unverified** on real hardware until a trace with `delta > 0` is captured.

### 2. Rule B — `QUEUEING_AND_SCHEDULING_SATURATION`
- **Rule ID:** `RULE_B_QUEUEING_AND_SCHEDULING_SATURATION`
- **Module:** `backend/app/intelligence/rules.py`
- **Required metrics (at least one queueing path):**
  - **Server-side path:** `vllm_requests_waiting` (or `vllm_requests_waiting_by_reason`) (`requests`, `MEASURED`) + `vllm_requests_running` (`requests`, `MEASURED`)
  - **Client-side path:** `client_queue_delay_ms.*` (`ms`), `dropped_rate` (`ratio`), or `BenchmarkRun.target_arrival_rate_rps` vs `actual_dispatch_rate_rps` (`req/s`)
- **Optional supporting metrics:** `client_ttft_mean_ms` (`ms`), `client_tpot_mean_ms` (`ms`), `request_latency_seconds.p95` (`seconds`).
- **Thresholds (recorded in `thresholds_json`):**
  - Server queueing: `max_waiting_requests >= server_waiting_min` (calibration parameter; default `1.0` request when queue growth is sustained across `>= min_positive_ticks` samples).
  - Client queueing: `max_client_queue_delay_ms > client_queue_delay_ms_threshold` or `dropped_rate > 0`.
  - TTFT-vs-TPOT ratio is used **only as supporting evidence** when both streaming latencies are `MEASURED`, never as an unconditional rule.
- **Strictly separates:** client-side queueing/overload vs. server-side waiting queue growth; `reason="capacity"` vs. `reason="deferred"`.
- **Alternative explanations:** Closed-loop burst launch at concurrency > `kv_cache_max_concurrency` (as seen in Colab Experiment C `c=80` vs `kv_cache_max_concurrency=75.5`), CPU tokenization stalls, or client `BLOCK` pacing.
- **Missing evidence → `INSUFFICIENT_EVIDENCE`:** Neither server waiting signals nor client arrival/queueing signals present.
- **Colab validation status:** Validated on held-out Experiment C & B2 repeat traces for **server-side waiting detection** (`max_waiting = 74–78`). Open-loop client-side queueing and TTFT-vs-TPOT corroboration remain **unverified** on real hardware because Colab runs were closed-loop non-streaming (`client_ttft_mean_ms` & `client_tpot_mean_ms` are `UNAVAILABLE`).

### 3. Rule C — `MEMORY_BANDWIDTH_BOUND_DECODE`
- **Rule ID:** `RULE_C_MEMORY_BANDWIDTH_BOUND_DECODE`
- **Module:** `backend/app/intelligence/rules.py`
- **Required metrics:**
  - `dram_bandwidth_achieved_gbps` (`GB/s`, `MEASURED` from validated profiler counters — **NOT** NVML utilization % or DCGM `DRAM_ACTIVE`)
  - `HardwareProfile.peak_memory_bandwidth_gbps` (`GB/s`, `THEORETICAL`)
  - `gpu_sm_utilization_pct` (`%`, `MEASURED`)
- **Optional corroborating metrics:** `gpu_dcgm_dram_active_ratio` (`ratio`, corroborating cycle-activity signal only), `ESTIMATED` decode arithmetic intensity from Roofline model.
- **Detection criteria:**
  - Requires `dram_bandwidth_achieved_gbps / peak_memory_bandwidth_gbps >= min_bw_utilization_ratio` (default experimental threshold `0.70`, recorded in `thresholds_json`) AND `gpu_sm_utilization_pct <= max_sm_util_pct` (default experimental threshold `75.0`).
  - **NVML memory-controller utilization (`gpu_nvml_memory_controller_utilization_pct`) alone is explicitly rejected** and never substituted for achieved GB/s.
- **Alternative explanations:** Small-batch kernel launch latency, host-side Python scheduling overhead, or PCIe/NVLink stalls.
- **Missing evidence → `INSUFFICIENT_EVIDENCE`:** Missing `dram_bandwidth_achieved_gbps` or missing `peak_memory_bandwidth_gbps` or missing `gpu_sm_utilization_pct`.
- **Colab validation status:** **INCONCLUSIVE / UNVERIFIED (`INSUFFICIENT_EVIDENCE`)** across all 7 real Colab Tesla T4 runs because neither achieved DRAM bandwidth profiler counters nor Tesla T4 `peak_memory_bandwidth_gbps` are populated in the database.

---

## Calibration & Held-Out Split (Current Real Colab Traces)

To prevent tuning and evaluating rules on the same observations:
- **Calibration set (`n=2`):** `RUN_C_CANDIDATE_R1`, `RUN_C_BASELINE_R2`
- **Held-out validation set (`n=5`):** `RUN_C_BASELINE_R3`, `RUN_C_BASELINE_R4`, `RUN_C_CANDIDATE_R5`, `RUN_C_CANDIDATE_R6`, `RUN_B2_REPEAT_KV_PRESSURE_C80`
- **Healthy negative control (`Run E`):** **Not yet captured on real GPU hardware.** Negative-control false-positive tests currently run only on isolated unit-test fixtures (`SIMULATED`).
- **Small-sample limitation:** 2 calibration runs and 5 held-out runs from a single Tesla T4 / Qwen2.5-1.5B-Instruct / vLLM 0.34.0 session cannot establish universal production thresholds.

---

## Extended Diagnostic Rules (Step 4.2 — `backend/app/intelligence/diagnostics.py`)

All extended rules consume only persisted normalized records, preserve provenance tags, require corroborating signals (never diagnosing from a single unrelated metric), and return `INSUFFICIENT_EVIDENCE` when required inputs are absent.

| Rule ID / Category | Required Signals | False-Positive Guard |
| --- | --- | --- |
| `GPU_COMPUTE_SATURATION` | `gpu_sm_utilization_pct` + at least one corroborator (`gpu_power_watts`, `vllm_requests_running`, or `output_tokens_per_sec`) | Never infers compute saturation from SM % alone; flags co-saturation when achieved DRAM BW is also high |
| `KV_CACHE_PRESSURE` | `vllm_kv_cache_usage_ratio` + (`vllm_requests_running` or `capacity` waiting) | High VRAM allocation alone **never** implies KV-cache pressure; never claims preemption (deferred to Rule A) |
| `DECODE_VS_PREFILL_BOTTLENECK` | Server prefill/decode histograms OR streaming `client_ttft_mean_ms` + `client_tpot_mean_ms` + `output_length` | Marks TTFT/TPOT decomposition as `ESTIMATED`; returns `INSUFFICIENT_EVIDENCE` when absent |
| `CPU_HOST_BOTTLENECK` | `cpu_utilization_pct` + `gpu_sm_utilization_pct` (+ active request check) | Never infers CPU bottleneck from high CPU % alone, low GPU % alone, or idle windows |
| `INSUFFICIENT_OR_UNRELIABLE_EVIDENCE` | `MetricSample` set | Flags empty runs, high `UNAVAILABLE` ratio, non-finite/out-of-range counters, and mixed `SIMULATED` + `MEASURED` provenance |

### Unified Suite & Read-Only APIs
- `run_diagnostic_suite(session, benchmark_id)` executes all 9 assessments read-only and returns `DiagnosticSuiteReport`.
- `GET /api/v1/benchmarks/{benchmark_id}/diagnostics` exposes `DiagnosticSuiteReport` without mutating the DB.
- `GET /api/v1/benchmarks/{benchmark_id}/roofline` exposes `RooflineResult` (returning `UNAVAILABLE` with exact `missing_inputs` when specs are incomplete).

### Running Intelligence Tests
```bash
cd backend
.\.venv\Scripts\python.exe -m pytest tests\test_intelligence_queuing.py tests\test_intelligence_rules_and_validation.py tests\test_intelligence_diagnostics.py tests\test_roofline.py tests\test_architecture_boundaries.py -v
```
Note: All unit tests in `test_intelligence_diagnostics.py` use deterministic `SIMULATED` fixtures unless explicitly labeled read-only Colab DB checks. There is **no** A100 capture in this repository; the only real-GPU artifacts present are the Google Colab Tesla T4 (`Qwen/Qwen2.5-1.5B-Instruct`, vLLM `0.34.0`) traces.
