# Real GPU Validation Report

**Status:** `NOT_EXECUTED / UNVERIFIED ON PHYSICAL NVIDIA GPU HARDWARE`

This environment is a Windows CPU-only workstation (`Microsoft Windows NT 10.0.26300.0`, `nvidia-smi: NOT FOUND`) with no rented Linux NVIDIA GPU instance or live vLLM server attached. No synthetic observations have been placed in `data/traces/` or substituted for real GPU measurements.

---

## Hardware & Software Environment

| Field | Status / Value | Provenance |
| --- | --- | --- |
| Physical NVIDIA GPU | `UNAVAILABLE` (not present on current host) | `UNAVAILABLE` |
| GPU UUID / Compute Capability / VRAM | `UNAVAILABLE` | `UNAVAILABLE` |
| Driver / CUDA / PyTorch / vLLM | `UNAVAILABLE` (not installed on current host) | `UNAVAILABLE` |
| NVML / DCGM / Nsight (`nsys`/`ncu`) | `UNAVAILABLE` | `UNAVAILABLE` |
| Host OS (preparation machine) | `Microsoft Windows NT 10.0.26300.0` | `MEASURED` |
| Model under test | Not yet executed | `UNAVAILABLE` |
| Rental provider / instance / hourly price / cost | `UNAVAILABLE` | `UNAVAILABLE` |

---

## Scenario Execution Status (Run A – Run F)

| Scenario | Purpose | Status | Required Evidence for Validation |
| --- | --- | --- | --- |
| **Run A** — Healthy baseline | Prefill & decode baselines, ≥3 independent repetitions, unique prompt prefixes | `NOT_RUN` | Live vLLM TTFT, TPOT, throughput, P50/P95/P99, GPU telemetry, `/metrics` |
| **Run B** — KV-cache pressure & preemption | Constrained GPU memory budget, long prompts/outputs, high concurrency | `NOT_RUN` | **Preemption counter must actually increase** (`evaluate_run_b_preemption_hypothesis`). High VRAM alone does NOT validate preemption. |
| **Run C** — Decode batch-size sweep | Low / medium / high batch decode sweep | `NOT_RUN` | Output tok/s, TPOT, SM util, NVML mem-ctrl %, DCGM `DRAM_ACTIVE`, achieved DRAM GB/s (or explicit `INSUFFICIENT_EVIDENCE` if counters unavailable). Never substitute NVML % for GB/s. |
| **Run D** — Queueing & scheduling saturation | Open-loop arrivals above capacity with explicit `BLOCK`/`DROP` policy | `NOT_RUN` | Target vs. actual dispatch rate, completed rate, drops, client queue delay vs. server waiting requests (`evaluate_run_d_queueing_hypothesis`). |
| **Run E** — Healthy negative control | Normal workload without induced bottleneck | `NOT_RUN` | Expect `NO_SIGNIFICANT_BOTTLENECK_DETECTED` (or `INSUFFICIENT_EVIDENCE` if critical counters unavailable). |
| **Run F** — Optimized candidate | Single-variable change on a separate candidate vLLM process | `NOT_RUN` | Verified applied flag diff, ≥3 repeated runs, candidate outputs saved for quality evaluation. |

---

## Metric Availability Summary (Current Host)

- **Measured on current host:** Preparation OS version only (`Microsoft Windows NT 10.0.26300.0`).
- **Measured GPU / vLLM metrics:** None yet (`UNAVAILABLE`).
- **Achieved DRAM bandwidth (`GB/s`):** `UNAVAILABLE` — must be checked via actual profiler counters (e.g., Nsight Compute / validated DCGM counters) once running on the rented Linux NVIDIA host.

---

## Reproduction Commands (Execute on Rented Linux NVIDIA GPU Host)

```bash
# 1. Setup and verify pinned GPU environment
./deployment/gpu/setup.sh
./deployment/gpu/verify_environment.sh
./deployment/gpu/start_vllm.sh

# 2. Capture Run A baseline (example; confirm co-location and pass real PID)
python3 scripts/capture_real_gpu.py capture \
  --scenario run_a_healthy_baseline \
  --base-url http://127.0.0.1:8000 \
  --model-name Qwen/Qwen2.5-7B-Instruct \
  --vllm-pid "$(cat deployment/gpu/.vllm.pid)" \
  --confirm-colocation \
  --repetitions 3 \
  --execution-mode CLOSED_LOOP \
  --prompt-length 512 --output-length 128 --concurrency 4

# 3. Validate any captured archive
python3 scripts/capture_real_gpu.py validate data/traces/<archive>.json

# 4. Stop vLLM and follow shutdown checklist in deployment/gpu/README.md
./deployment/gpu/stop_vllm.sh
```

---

## Limitations

- All Run A–F capture tooling and scenario evaluators (`scripts/capture_real_gpu.py`) are implemented and unit-tested on CPU, and **Run A–F themselves have not yet been executed** via `capture_real_gpu.py`.
- Note: Separately, **7 real Google Colab Tesla T4 runs** (`RUN_B2_REPEAT_KV_PRESSURE_C80` and `RUN_C_BASELINE_R2..R4` / `RUN_C_CANDIDATE_R1, R5, R6` for `Qwen/Qwen2.5-1.5B-Instruct`, externally reported vLLM `0.34.0`) were imported into `backend/ai_perf_intel.db` from `artifacts/colab_experiments/` (`61,472 MEASURED` + `14 UNAVAILABLE` samples). See `docs/INTELLIGENCE_ENGINE_VALIDATION_REPORT.md` and `docs/LIMITATIONS.md` for their exact scope and missing metadata.
- Update this report with actual measured results, achieved bandwidth availability, failed/inconclusive runs, and real rental cost after executing Run A–F on rented Linux CUDA hardware.
