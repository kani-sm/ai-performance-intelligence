# Known Limitations

This document records verified technical, experimental, and architectural limitations of **AI Performance Intelligence** as of the Step 7 audit.

## 1. Hardware & Real-GPU Validation Gaps

- **Single historical GPU session:** The only real-GPU artifacts persisted in `backend/ai_perf_intel.db` come from one Google Colab session (`NVIDIA Tesla T4`, `GPU-cfc63cec-e5d6-08dd-681c-20671a9be988`, `Qwen/Qwen2.5-1.5B-Instruct`, externally reported vLLM `0.34.0`).
- **No A100 / H100 / L4 / A10 traces in repository:** Claims about Ampere/Ada/Hopper behavior rely on capability-registry rules and unit tests, not captured hardware runs in this repository.
- **No live candidate config optimization run yet:** `EXPERIMENT_C_PROMPT_LENGTH` varied workload prompt length (`3055` vs `1024` tokens), not a vLLM server flag. End-to-end single-dimension optimization (`max-num-seqs`, `gpu-memory-utilization`, `max-model-len`) with paired real quality evaluation remains pending on a rented Linux NVIDIA GPU host.
- **No real Run E healthy negative control:** False-positive resistance is currently tested only on deterministic `SIMULATED` unit-test fixtures.
- **No real positive preemption trace:** On all 7 Colab Tesla T4 runs, `vllm_preemptions_total` delta was `0.0`. Rule A's positive preemption path is unit-tested only.

## 2. Measurement & Telemetry Gaps

- **Achieved DRAM bandwidth (`GB/s`) is `UNAVAILABLE`:** Neither the Colab Tesla T4 artifacts nor standard NVML polling provide validated profiler-derived DRAM bytes/sec. NVML memory-controller utilization (`%`) and DCGM `DRAM_ACTIVE` are never substituted for achieved bandwidth.
- **Non-streaming Colab baselines:** Client-side `TTFT` and `TPOT` are `UNAVAILABLE` on the 7 imported Colab runs.
- **Historical metadata gaps:** `full_vllm_launch_command`, `collector_host_id`, `model_revision`, `tokenizer_revision`, ModelSpec architecture dimensions, and Tesla T4 `compute_capability` / `peak_memory_bandwidth_gbps` / `peak_compute_tflops` are `NULL` on the imported Colab rows. Consequently, the analytical Roofline returns `UNAVAILABLE` on those historical records until verified specs are populated.
- **CPU / host-side telemetry:** Host `cpu_utilization_pct` was not captured in the Colab artifacts; `CPU_HOST_BOTTLENECK` returns `INSUFFICIENT_EVIDENCE` on those runs.

## 3. Analytical & Diagnostic Limitations

- **Single-session calibration split:** The calibration (`n=2`) and held-out (`n=5`) run-ID split for Rules A/B/C comes from the same Tesla T4 / vLLM `0.34.0` session and does **not** establish cross-hardware or cross-version threshold generalization.
- **Roofline simplifications:** Analytical roofline estimates assume ideal weight reuse across batches and exclude kernel launch latency, fragmentation, scheduling, CPU tokenization, PCIe transfers, and thermal throttling.
- **Small quality probe suite:** `aipi_eval_v1` (15 deterministic items) catches gross regressions only and does **not** measure general LLM capability, reasoning depth, safety, or domain quality.
- **Sequential vs. simultaneous trials:** On single-GPU hosts lacking VRAM for two concurrent vLLM servers, `sequential` mode uses counterbalanced blocks (`ABBA`/`BAAB`) and explicitly tags results `simultaneous_paired_trials: false`.

## 4. Intentional MVP Non-Goals

- Single-user MVP: no authentication, multi-tenancy, billing, or remote customer-side agent.
- Supported adapters: `synthetic`, `openai_compatible`, and `vllm` only (no TGI, Ollama, or SGLang).
- No automatic restarts or modifications of external/production inference servers.
- Not production-hardened for public multi-tenant exposure.

---

## 5. `2027-01-02` Update — Google Colab NVIDIA L4 Live Validation Status

Sections 1–3 above preserve the `2026-12-29` Step 7 audit snapshot for historical traceability. Subsequent live runs executed on Google Colab **NVIDIA L4** (`SM 8.9`, `vLLM 0.7.3`, Python `3.12.3`) are summarized in [COLAB_L4_LIVE_VALIDATION_SUMMARY.md](./COLAB_L4_LIVE_VALIDATION_SUMMARY.md) with compact artifacts and SHA-256 pointers in `data/validation_runs_l4_20270102/`:

- **Resolved since Step 7:** Live L4 Run E negative control (`0` false positives → `NEGATIVE_CONTROL_PARTIAL_EVIDENCE`), live L4 Run C `ncu` DRAM bandwidth capture (`238.59–244.19 GB/s` BF16 GEMV), live L4 Run B high-pressure KV test (`kv_max = 97.83%–99.02%`), and live sequential single-dimension Run F (`gpu-memory-utilization 0.25 → 0.50`, `6/6` trials, paired `aipi_eval_v1` `QUALITY_PASS`). Original Drive row reported **`INCONCLUSIVE`** due to pre-Prompt-`07.9` `comparison.py` metric-name drift; read-only recomputation with current `comparison.py` (`2027-01-02`) reports **`REGRESSED`** (`tpot_ms`: `67.17 → 78.84 ms`, `+17.39%`, non-overlapping 95% CI; `vram_used_mib`: `6,160.88 → 11,760.88 MiB`, `+90.90%`).
- **Still open after `2027-01-02` L4 runs:**
  - `backend/ai_perf_intel.db` still contains only historical Tesla T4 / `vLLM 0.34.0` records (L4 runs used isolated Drive DBs).
  - Positive preemption trace (`preemption_delta > 0`) still not captured (L4 Run B high-pressure also had `preemption_delta = 0.0`).
  - Validated SM/Tensor Core achieved FLOP/s counters remain unavailable (`GPU_COMPUTE_SATURATION` returns `INSUFFICIENT_EVIDENCE`).
  - Run F uses unpaired Welch's t-test even for counterbalanced sequential blocks; sync current `comparison.py` to Drive/Colab (`P3`) so live runs record streaming latency and VRAM CIs immediately (`run_real_gpu_optimization_experiment.py` already streams).
  - Multi-kernel NCU canonical aggregation remains disabled in `ncu_importer.py` until execution-order/stream/replay-pass evidence exists.
  - Stage 1, Stage 2A, and `capture_real_gpu.py` updates are verified locally on Windows Python `3.13.3` only; Colab Python `3.12.3` verification remains pending.
