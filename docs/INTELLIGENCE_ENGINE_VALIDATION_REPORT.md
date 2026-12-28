# Intelligence Engine Validation Report

**Date:** 2026-12-28  
**Baseline commit:** `be514ee` (updated in Step 4.1 with nullable enrichment persistence)  
**Database evaluated:** `backend/ai_perf_intel.db` (read-only validation of 7 real Google Colab runs; `61,486` deduplicated `MetricSample` rows)

> [!IMPORTANT]
> **Honesty Summary**
> - **Rule C (`MEMORY_BANDWIDTH_BOUND_DECODE`) is `INCONCLUSIVE` — NOT validated.**
> - **No real-hardware `Run E` healthy negative control trace exists.**
> - **All 7 real runs originate from the same single Google Colab session** (`Tesla T4`, `GPU-cfc63cec-e5d6-08dd-681c-20671a9be988`, `Qwen/Qwen2.5-1.5B-Instruct`, vLLM `0.34.0` externally reported, `concurrency=80`). Run-ID disjoint splits are **not** independent cross-hardware, cross-model, or cross-session validation.
> - **Roofline on persisted Colab records returns `UNAVAILABLE`** due to missing `model_specs` architecture fields and missing `hardware_profiles` theoretical peak specifications.

---

## 1. Implemented Rules & Exact Modules

All modules under `backend/app/intelligence/` consume only persisted ORM records (`BenchmarkRun`, `MetricSample`, `HardwareProfile`, `ModelSpec`, `Workload`) and never import `app.measurement`, collectors, adapters, HTTP, or CLI frameworks (AST-verified in `backend/tests/test_architecture_boundaries.py`).

| Rule / Category | Module | Persisted in DB? |
| --- | --- | --- |
| `CAPACITY_RELATED_SCHEDULER_QUEUING` | `backend/app/intelligence/scheduler_queuing.py` | Yes (`7` rows in `bottleneck_findings`, `0/112` broken refs) |
| `RULE_A_KV_CACHE_PRESSURE_AND_PREEMPTION` | `backend/app/intelligence/rules.py` | Evaluated read-only (enrichment fields now persistable via migration `0004`) |
| `RULE_B_QUEUEING_AND_SCHEDULING_SATURATION` | `backend/app/intelligence/rules.py` | Evaluated read-only (enrichment fields now persistable via migration `0004`) |
| `RULE_C_MEMORY_BANDWIDTH_BOUND_DECODE` | `backend/app/intelligence/rules.py` | Evaluated read-only (`INCONCLUSIVE` on all 7 real runs) |

---

## 2. Actual Trace IDs & Calibration / Held-Out Split

Real traces live in `backend/ai_perf_intel.db` (imported from untracked `artifacts/colab_experiments/`; `data/traces/` currently holds only `.gitkeep`).

- **Calibration split (`n=2`):**
  - `RUN_C_CANDIDATE_R1` (`EXPERIMENT_C_PROMPT_LENGTH`, `CANDIDATE`, `rep=0`)
  - `RUN_C_BASELINE_R2` (`EXPERIMENT_C_PROMPT_LENGTH`, `BASELINE`, `rep=0`)
- **Held-out validation split (`n=5`):**
  - `RUN_C_BASELINE_R3` (`EXPERIMENT_C_PROMPT_LENGTH`, `BASELINE`, `rep=1`)
  - `RUN_C_BASELINE_R4` (`EXPERIMENT_C_PROMPT_LENGTH`, `BASELINE`, `rep=2`)
  - `RUN_C_CANDIDATE_R5` (`EXPERIMENT_C_PROMPT_LENGTH`, `CANDIDATE`, `rep=1`)
  - `RUN_C_CANDIDATE_R6` (`EXPERIMENT_C_PROMPT_LENGTH`, `CANDIDATE`, `rep=2`)
  - `RUN_B2_REPEAT_KV_PRESSURE_C80` (`RUN_B2_REPEAT_KV_PRESSURE_C80`, `CONSTRAINED_C80`, `rep=0`)

**Independence caveat:** While calibration and held-out run IDs are strictly disjoint (enforced by `validate_rule_on_splits()` raising `ValueError` on overlap), all 7 runs share one Colab session, one GPU, one model, one server instance, and `concurrency=80`. This constitutes **same-session run-disjoint validation only**, not independent multi-session or multi-hardware validation.

---

## 3. Run-Level Validation Outcomes

| Rule | `R1` (Cal) | `R2` (Cal) | `R3` (Held) | `R4` (Held) | `R5` (Held) | `R6` (Held) | `B2_REPEAT` (Held) | Overall Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `RULE_A` | `NO_SIGNIFICANT_BOTTLENECK_DETECTED` | `NO_SIGNIFICANT_BOTTLENECK_DETECTED` | `NO_SIGNIFICANT_BOTTLENECK_DETECTED` | `NO_SIGNIFICANT_BOTTLENECK_DETECTED` | `NO_SIGNIFICANT_BOTTLENECK_DETECTED` | `NO_SIGNIFICANT_BOTTLENECK_DETECTED` | `NO_SIGNIFICANT_BOTTLENECK_DETECTED` | `VALIDATED_PARTIAL` *(negative path only)* |
| `RULE_B` | `DETECTED` | `DETECTED` | `DETECTED` | `DETECTED` | `DETECTED` | `DETECTED` | `DETECTED` | `VALIDATED_PARTIAL` *(server-side path only)* |
| `RULE_C` | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | **`INCONCLUSIVE`** *(NOT validated)* |

### Path-by-Path Coverage Summary

- **Rule A (`KV_CACHE_PRESSURE_AND_PREEMPTION`):**
  - *Negative path (no preemption):* Observed on all 7 runs (`vllm_preemptions_total` delta = `0.0`, even at `kv_cache_usage_ratio` up to `0.9232`). Correctly returned `NO_SIGNIFICANT_BOTTLENECK_DETECTED` without inferring preemption from VRAM or histogram counts.
  - *Positive path (actual preemption, delta > 0):* **UNVERIFIED on real hardware.** Verified via isolated unit-test fixtures only (`SIMULATED`).
- **Rule B (`QUEUEING_AND_SCHEDULING_SATURATION`):**
  - *Server-side waiting path:* Observed on all 7 runs (`max_waiting = 74–78`, `reason="capacity"`). Returned `DETECTED`.
  - *Client-side open-loop queueing & TTFT-vs-TPOT corroboration:* **UNVERIFIED on real hardware.** Colab runs were closed-loop non-streaming; `client_ttft_mean_ms` and `client_tpot_mean_ms` are explicitly `UNAVAILABLE` (`value=NULL`). Client-side overload separation is verified via isolated unit-test fixtures only (`SIMULATED`).
- **Rule C (`MEMORY_BANDWIDTH_BOUND_DECODE`):**
  - **Status: `INCONCLUSIVE` / NOT validated.** All 7 runs returned `INSUFFICIENT_EVIDENCE` because `dram_bandwidth_achieved_gbps` profiler counters and Tesla T4 `peak_memory_bandwidth_gbps` are absent. NVML `memory_util_percent` is strictly rejected as a substitute for GB/s.

---

## 4. Negative-Control & Roofline Limitations

- **Real `Run E` negative control:** **UNAVAILABLE.** No real healthy baseline trace without capacity waiting exists yet in the database or `data/traces/`. False-positive testing (`test_negative_control_run_e_no_false_positives`) currently uses an in-memory `SIMULATED` unit-test fixture only.
- **Roofline evaluation on persisted Colab records:** Returns `provenance = UNAVAILABLE` and `bound_classification = UNAVAILABLE` because:
  - `model_specs` lacks `model_revision`, `tokenizer_revision`, `num_layers`, `hidden_size`, `num_attention_heads`, `num_kv_heads`, `head_dim`, `intermediate_size`, `vocab_size`, `param_count_b`, `weight_dtype`, and `kv_dtype`.
  - `hardware_profiles` lacks `gpu_architecture`, `compute_capability`, `memory_type`, `memory_capacity_gb`, `peak_memory_bandwidth_gbps`, `peak_compute_tflops`, `precision_support`, and `hardware_spec_source`.
- **Unit-tested roofline math:** Core roofline equation (`min(peak_compute, peak_memory_bandwidth_gbps × I)`), ridge point, prefill/decode `ESTIMATED` intensity, NVML/DCGM bandwidth-misuse rejection, and `tokens/sec` vs `FLOP/s` guard pass hand-verified tests in `backend/tests/test_roofline.py`.

---

## 5. Evidence Provenance & Historical Findings Preservation

- All `7` existing `bottleneck_findings` rows (`CAPACITY_RELATED_SCHEDULER_QUEUING`) remain intact with their original classifications, `supporting_metric_ids` (`16` UUIDs each; `0/112` missing, `0/112` cross-benchmark), `limitations_json`, `missing_evidence_json`, and `provenance = MEASURED`.
- Migration `0004_finding_enrichment_fields` adds nullable `alternative_explanations` (`JSON`) and `suggested_next_measurement` (`Text`) columns. Existing historical rows receive `NULL` rather than fabricated retroactive values.
- `vllm_version = "0.34.0"` on imported `benchmark_runs` remains explicitly labeled `EXTERNALLY_SUPPLIED_COLAB_SESSION_METADATA`.

---

## 6. Failed, Unverified, and Inconclusive Validations

| Item | Status | Required Evidence to Close |
| --- | --- | --- |
| Rule C (`MEMORY_BANDWIDTH_BOUND_DECODE`) | `INCONCLUSIVE` | Validated profiler `dram_bandwidth_achieved_gbps` + verified `peak_memory_bandwidth_gbps` |
| Rule A positive preemption path | `UNVERIFIED` (real HW) | Live vLLM trace where `vllm_preemptions_total` delta `> 0` |
| Rule B client-side open-loop & TTFT/TPOT | `UNVERIFIED` (real HW) | Open-loop streaming trace with client queue delay, drops, TTFT, and TPOT |
| Real `Run E` healthy negative control | `UNAVAILABLE` | Real GPU trace without induced bottleneck |
| Cross-session / cross-hardware validation | `UNAVAILABLE` | Independent sessions across distinct GPUs, models, and concurrency levels |
| Roofline on Colab Tesla T4 / Qwen2.5-1.5B | `UNAVAILABLE` | Verified `ModelSpec` architecture + verified `HardwareProfile` theoretical specs |
