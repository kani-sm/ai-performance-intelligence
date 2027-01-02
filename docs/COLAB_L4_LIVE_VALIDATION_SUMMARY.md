# Google Colab NVIDIA L4 Live Validation Summary

**Date:** `2027-01-02`
**Validation Agent Commit:** `7c4aa0b829691fa290e1a7ff4ddac026d6571763` (`validation_agent/`, Stages 1–6)
**Authoritative Target Project (unchanged throughout):** `/content/drive/MyDrive/AIPI/experiments/stage_2b_new_ncu_importer/working_project_from_backup` (`235` files, SHA-256 `2c3892e1a7f9f696e9136024dcc56c292123e43716396f49773869714d26489c`)
**Persistent Evidence Root:** `G:\My Drive\AIPI\validation_runs\` (`/content/drive/MyDrive/AIPI/validation_runs/`)

> [!IMPORTANT]
> Every metric below is traceable to immutable JSON/CSV artifacts persisted on Google Drive. Historical `backend/ai_perf_intel.db` (Tesla T4, `vLLM 0.34.0`) was never modified; all live evaluations used isolated in-memory (`sqlite:///:memory:`) databases.

---

## 1. Completed Validation Runs

| Run / Stage | Drive Folder | Hardware / Software | Key Verified Outcome |
| --- | --- | --- | --- |
| **CPU Preflight** | `aipi_preflight_20270102T063706Z_5126cfa6` | Colab CPU, Python `3.12.3` | **`PASSED`** — `9/9` core deps compatible, DB `READY` (`0005_experimentation_and_quality`, `11/11` tables), `235` target files unchanged. |
| **CPU Static Validation** | `aipi_val_20270102T070018Z_d47ccb96` | Colab CPU, Python `3.12.3` | **Pytest:** `130 passed, 2 skipped, 0 failed`. Drive backup had `2` Ruff `I001` + `5` unformatted files (local `backend/` is already Ruff-clean: `87 files already formatted`). |
| **L4 Preflight** | `aipi_preflight_20270102T071912Z_b78c0017` | NVIDIA L4 (`GPU-4081f7b8-...`), `SM 8.9`, Driver `580.82.07`, Python `3.12.3`, PyTorch `2.5.1+cu124`, vLLM `0.7.3` | **`PASSED`** — `100%` dependency compatibility, Nsight Compute & Systems `2025.3.1.0` installed. |
| **L4 Static Validation** | `aipi_val_l4_static_20270102T072412Z` | Same L4 VM | **`5/5` GPU checks `PASSED`** (`NVML`, `PyTorch CUDA 12.4`, SM `8.9` precision matrix, **`ncu_counters_permitted: true`**); `dram_bandwidth_achieved_gbps: null` (`UNAVAILABLE`); `FailureInvestigator` confirmed Ruff style issue (`repair_actions_executed: False`). |
| **Live `InferenceValidator` + Co-Location** | `l4_live_run_e_20270102T093704Z` | NVIDIA L4 (`GPU-cd8758a0-4d81-89b6-7941-72c4bf87905f`), vLLM `0.7.3`, `transformers 4.49.x` | **`PASSED` / `VERIFIED`** (`MEASURED`) — `discover_vllm_process_tree(2807)` found children `[2865, 2866]`; NVML matched GPU-owning worker PID **`2866`**. |
| **Run E — Healthy Negative Control** | `l4_live_run_e_20270102T093704Z` | Same L4, `Qwen/Qwen2.5-1.5B-Instruct`, BF16, `c=2, P=128, O=64`, `3` reps | Archive **`valid: true, errors: []`**. Evaluated against **local** `diagnostics.py`: **`0` false-positive `DETECTED` rules** (`6/9` `NO_SIGNIFICANT_BOTTLENECK_DETECTED`, `3/9` `INSUFFICIENT_EVIDENCE` → `NEGATIVE_CONTROL_PARTIAL_EVIDENCE`). |
| **Run C — Nsight Compute (`ncu`) DRAM BW** | `l4_live_run_c_20270102T094042Z` | Same L4, BF16 GEMV `1x1536 @ 1536x8960`, `ncu 2025.3.1.0` | **`MEASURED`:** `dram__bytes.sum.per_second` = **`238.59 – 244.19 GB/s`** (~`80%` of L4's `300 GB/s` `THEORETICAL` GDDR6 peak). Preamble-skip bug **fixed** in local `scripts/capture_real_gpu.py` and verified (`5/5` raw samples parsed). |
| **Run B — Low-Pressure KV Test** | `l4_live_run_b_20270102T094208Z` | Same L4, `--gpu-memory-utilization 0.35`, `c=24, P=1024, O=512`, `3` reps | **`HYPOTHESIS_NOT_TRIGGERED`** — `kv_cache_usage_max = 11.36%–11.58%`, `preemption_delta = 0.0`. |
| **Run B — High-Pressure KV Test** | `l4_live_run_b_high_pressure_20270102T094651Z` | Same L4, `--gpu-memory-utilization 0.25`, `--max-num-seqs 128`, `c=64, P=2048, O=512`, `3` reps | **`valid: true, errors: []`** — **`kv_cache_usage_max = 97.83%–99.02%`**, **`preemption_delta = 0.0`** (confirms vLLM scheduler held requests in queue at near-full KV rather than preempting). |

---

## 2. Key Technical Findings & Fixes Applied

1. **`vllm==0.7.3` + `transformers 5.x` incompatibility (Colab runtime):**
   `uv` resolved `transformers==5.27.1`, which removed `all_special_tokens_extended`. Pinning `transformers>=4.45.0,<4.50.0` resolved vLLM startup cleanly.
2. **`ncu --csv` preamble lines fixed locally:**
   Real `ncu --csv` emits `==PROF==` and process stdout lines before the `"ID","Process ID",...` CSV header. Fixed `parse_ncu_dram_bandwidth_csv()` in [capture_real_gpu.py](file:///c:/ai-performance-intelligence/scripts/capture_real_gpu.py#L411-L426) to seek forward to the first line containing all required columns (`_REQUIRED_NCU_CSV_COLUMNS`). Verified against both `backend/tests/test_l4_validation_readiness.py` (`14 passed`) and the raw Drive `run_c_ncu.csv` (`5/5` `MEASURED` samples).
3. **Run E false-positive resolution verified on local `diagnostics.py`:**
   Against the older Drive backup, `RULE_GPU_COMPUTE_SATURATION` and `RULE_DECODE_VS_PREFILL` returned `DETECTED`. Re-running `eval-run-e` using **local** `backend/app/intelligence/diagnostics.py` on the exact same real L4 archive returned **`detected_count: 0`** across all 3 repetitions (`RULE_GPU_COMPUTE_SATURATION` → `INSUFFICIENT_EVIDENCE`, `RULE_DECODE_VS_PREFILL` → `NO_SIGNIFICANT_BOTTLENECK_DETECTED`).

### Run E Measured Telemetry (L4, `c=2, P=128, O=64`, BF16)

| Metric | Rep 0 | Rep 1 | Rep 2 |
| --- | --- | --- | --- |
| `gpu_sm_utilization_pct` (median / max) | `93%` / `93%` | `92%` / `94%` | `93%` / `93%` |
| `gpu_nvml_memory_controller_utilization_pct` (median) | `100%` | `100%` | `100%` |
| `ttft_ms.mean` | `37.42 ms` | `37.69 ms` | `37.27 ms` |
| `tpot_ms.mean` | `14.54 ms` | `14.56 ms` | `14.57 ms` |
| `e2e_latency_ms.mean` | `953.44 ms` | `955.22 ms` | `954.93 ms` |
| `output_tokens_per_sec` | `134.21 tok/s` | `133.97 tok/s` | `134.01 tok/s` |
| `vllm_kv_cache_usage_ratio` (max) | `0.1%` | `0.1%` | `0.1%` |
| `vllm_requests_waiting` / `preemptions_total` | `0` / `0` | `0` / `0` | `0` / `0` |

---

### High-Pressure Run B — All 9 Diagnostic Rules (`kv_max = 97.83%–99.02%`, `preemption_delta = 0.0`)

Verified identically across **all 3 independent repetitions** of `l4_run_b_hp_preemption.json` on an isolated `sqlite:///:memory:` database:

| Diagnostic Rule | Status (3/3 Reps) | Interpretation |
| --- | --- | --- |
| `KV_CACHE_PRESSURE` | **`DETECTED`** | Correctly identified near-full KV pool (`97.8%–99.0%`). |
| `QUEUEING_AND_SCHEDULING_SATURATION` | **`DETECTED`** | Correctly identified scheduler waiting queue saturation. |
| `KV_CACHE_PRESSURE_AND_PREEMPTION` (`Rule A`) | `NO_SIGNIFICANT_BOTTLENECK_DETECTED` | Correctly refused to claim eviction/preemption (`preemption_delta = 0.0`). |
| `GPU_COMPUTE_SATURATION` | `INSUFFICIENT_EVIDENCE` | Correctly refused to infer FLOP/s saturation from NVML SM `%`. |
| `MEMORY_BANDWIDTH_BOUND_DECODE` (`Rule C`) | `INSUFFICIENT_EVIDENCE` | Correctly refused to substitute NVML `%` for achieved DRAM `GB/s`. |
| `CAPACITY_RELATED_SCHEDULER_QUEUING` | `INSUFFICIENT_EVIDENCE` | Insufficient corroborating signal for this rule variant. |
| `DECODE_VS_PREFILL_BOTTLENECK` | `NO_SIGNIFICANT_BOTTLENECK_DETECTED` | No false-positive phase imbalance bottleneck. |
| `CPU_HOST_BOTTLENECK` | `NO_SIGNIFICANT_BOTTLENECK_DETECTED` | Healthy host CPU. |
| `INSUFFICIENT_OR_UNRELIABLE_EVIDENCE` | `NO_SIGNIFICANT_BOTTLENECK_DETECTED` | Reliable telemetry throughout. |

---

## 3. Run F — Completed Sequential Single-Dimension Optimization Experiment (`l4_live_run_f_20270102T103343Z`)

- **Experiment Name / ID:** `REAL_GPU_SEQ_20270102T103420Z_b2cc97` / `ace5e24d-7ca8-43a2-9486-b1e4e80e84f5`
- **Persisted Outcome ID (isolated `l4_run_f.db`):** `34fac0ea-eaf6-4672-8c21-70f802ca9948`
- **Status:** **`COMPLETED`** (`6/6` counterbalanced trials, `simultaneous_paired_trials: false`, clean process-group shutdown verified between every server swap)
- **Hardware / Software:** `NVIDIA L4` (`GPU-54348f61-5b91-191d-8a03-5c95fa9cbe1b`, `SM 8.9`, `22.494 GB`), `vLLM 0.7.3`, `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`), BF16, `P=2048, O=512, c=64`
- **Verified Single-Dimension Change:** `gpu-memory-utilization`: `0.25` → `0.50` (`config_verification_status: VERIFIED`)
- **Paired Quality Gate (`aipi_eval_v1`, 15 probes, `MEASURED`):** **`VERIFIED` / `QUALITY_PASS`** — `task_accuracy = 0.7333` (Δ `0.0`), `exact_match = 0.5556` (Δ `0.0`), `token_f1 = 0.6597` (Δ `0.0`), `json_validity = 1.0` (Δ `0.0`), `invalid_output_rate = 0.0` (`baseline_eval_id: d30df263-...`, `candidate_eval_id: c1f20ed6-...`).
- **Final Decision (original Drive run, pre-Prompt `07.9` `comparison.py`):** **`INCONCLUSIVE`** (`provenance: MEASURED`) — the Drive backup used an older `comparison.py` that did not recognize `ttft_ms.mean`, `tpot_ms.mean`, `e2e_latency_ms.*`, or `gpu_vram_used_bytes`, so those 7 metrics appeared `UNAVAILABLE` in the saved row.
- **Recomputed Decision (`2027-01-02`, read-only on `l4_run_f.db` using current `comparison.py`):** **`REGRESSED`** (`provenance: MEASURED`, `12/13` metrics `MEASURED`; only `achieved_dram_bandwidth_gbps` is `UNAVAILABLE`). Saved reproducibly in [run_f_recomputed_comparison_current_code.json](../data/validation_runs_l4_20270102/l4_live_run_f_20270102T103343Z/run_f_recomputed_comparison_current_code.json).

| Metric (`MEASURED`, recomputed w/ current `comparison.py`) | Baseline Mean (`0.25`) | Candidate Mean (`0.50`) | Delta (%) | 95% CI Overlaps | Direction |
| --- | ---: | ---: | ---: | :---: | --- |
| `ttft_ms` | `3,312.00 ms` | `2,998.03 ms` | `-9.48%` | `True` | `inconclusive` |
| **`tpot_ms`** | **`67.17 ms`** | **`78.84 ms`** | **`+17.39%`** | **`False`** | **`regressed`** |
| `e2e_latency_mean_s` | `8.035 s` | `8.155 s` | `+1.50%` | `True` | `inconclusive` |
| `e2e_latency_p50_s` | `7.275 s` | `7.383 s` | `+1.48%` | `True` | `inconclusive` |
| `e2e_latency_p95_s` | `15.203 s` | `15.073 s` | `-0.85%` | `True` | `inconclusive` |
| `e2e_latency_p99_s` | `15.330 s` | `15.074 s` | `-1.67%` | `True` | `inconclusive` |
| `requests_per_sec` | `4.109` | `4.245` | `+3.30%` | `True` | `inconclusive` |
| `output_tokens_per_sec` | `430.96` | `438.94` | `+1.85%` | `True` | `inconclusive` |
| **`vram_used_mib`** | **`6,160.88 MiB`** | **`11,760.88 MiB`** | **`+90.90%`** | **`False`** | **`regressed`** |
| `gpu_sm_utilization_pct` | `91.15%` | `91.24%` | `+0.11%` | `True` | `inconclusive` |
| `gpu_power_watts` | `70.78 W` | `71.00 W` | `+0.31%` | `True` | `inconclusive` |
| `error_rate` | `0.0` | `0.0` | `—` | `True` | `neutral` |

---

## 4. Remaining Optional Follow-Ups

- **Positive preemption trace (`preemption_delta > 0`):** Requires a larger KV-per-token model or higher load than `c=64, P=2048, O=512` at `--gpu-memory-utilization 0.25`.
- **Higher repetition count (e.g., `5–7` trials/config):** Needed if you want to narrow the 95% CIs on `ttft_ms` and throughput (`tpot_ms` and `vram_used_mib` already show non-overlapping 95% CIs across `3` vs. `3` trials).
- **Sync current `comparison.py` to Drive/Colab backup (`P3`):** Eliminates the stale pre-Prompt-`07.9` metric-name mismatch that caused the original Run F row to mark streaming latencies and VRAM `UNAVAILABLE`. *(Verified `2027-01-02`: client-side streaming TTFT/TPOT/E2E capture was already active in `run_real_gpu_optimization_experiment.py`.)*
