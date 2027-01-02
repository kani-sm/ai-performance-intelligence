# Real GPU Optimization Validation Report (Prompt 05.1)

**Overall Status:** `INCOMPLETE — NO PHYSICAL NVIDIA GPU AVAILABLE IN THIS ENVIRONMENT`

> [!IMPORTANT]
> Per `AGENTS.md` Sections 4 and 12 and Prompt 05.1 Section 14, real-GPU validation has **not** been executed in this session because this Windows workstation has no NVIDIA GPU (`nvidia-smi` is not installed) and no rented Linux GPU host / live vLLM endpoint is attached. No synthetic or simulated observations have been substituted, and no outcome has been manually forced or persisted into `backend/ai_perf_intel.db`.

---

## 1. Environment Checked

- **Execution host:** Windows workstation (CPU-only; `nvidia-smi` not recognized).
- **Physical NVIDIA GPU present:** `NO` (`UNAVAILABLE`).
- **Live vLLM baseline/candidate servers attached:** `NO` (`UNAVAILABLE`).
- **Runtime database state (`backend/ai_perf_intel.db`):** Alembic head `0005_experimentation_and_quality`, integrity `ok`, `7` `benchmark_runs`, `61,486` `metric_samples`, `7` `bottleneck_findings`, `0` `optimization_recommendations`, `0` `optimization_experiments`, `0` `quality_evaluations`, `0` `optimization_outcomes`.

---

## 2. Persisted Finding & Read-Only Recommendation Preview

A read-only dry run (`persist=False`) was executed against the existing persisted Google Colab finding:

- **Finding ID:** `83684785-a0dc-40b1-9333-72d280d809e4`
- **BenchmarkRun ID:** `RUN_C_BASELINE_R2` (`experiment_id = EXPERIMENT_C_PROMPT_LENGTH`)
- **Category / Status / Severity / Provenance:** `CAPACITY_RELATED_SCHEDULER_QUEUING` / `DETECTED` / `MEDIUM` / `MEASURED`
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`model_revision = NULL`, `tokenizer_revision = NULL`)
- **Hardware:** `Tesla T4`, UUID `GPU-cfc63cec-e5d6-08dd-681c-20671a9be988` (`compute_capability = NULL`, `memory_capacity_gb = NULL`, `peak_memory_bandwidth_gbps = NULL`)
- **Reported vLLM version:** `0.34.0` (externally supplied Colab session metadata; not independently verified from launch command)

Read-only output from `generate_recommendations_for_findings(..., persist=False)`:

| Recommendation Title | Status | Proposed Flag | Compute Capability Check | Estimated Impact |
| --- | --- | --- | --- | --- |
| Evaluate higher `--gpu-memory-utilization` budget for KV cache | `PROPOSED` | `--gpu-memory-utilization 0.9` | `7.5` (`THEORETICAL_GPU_MODEL_REFERENCE`) | `Unknown — requires experiment` |
| Bound `--max-model-len` to 4480 tokens for target workload | `PROPOSED` | `--max-model-len 4480` | `7.5` (`THEORETICAL_GPU_MODEL_REFERENCE`) | `Unknown — requires experiment` |
| Evaluate bounded `--max-num-seqs` to control active KV-cache demand | `PROPOSED` | `--max-num-seqs 64` | `7.5` (`THEORETICAL_GPU_MODEL_REFERENCE`) | `Unknown — requires experiment` |
| Evaluate FP8 KV cache (`--kv-cache-dtype fp8`) | `BLOCKED` | `--kv-cache-dtype fp8` | `7.5` < `8.9` (`BLOCKED`) | `Unknown — requires experiment` |

**Compatible alternatives surfaced for blocked FP8 KV cache on T4 (`SM 7.5`):** Tune `--gpu-memory-utilization`, `--max-model-len`, or `--max-num-seqs` instead of FP8 KV cache on pre-Ada GPUs.

---

## 3. Why Historical Colab Artifacts Cannot Substitute for Prompt 05.1

Existing imported runs under `EXPERIMENT_C_PROMPT_LENGTH` (`RUN_C_BASELINE_R2/R3/R4` vs `RUN_C_CANDIDATE_R1/R5/R6`) **do not** satisfy a Prompt 05.1 single-dimension server optimization experiment because:

1. They varied **workload prompt length** (`3055` vs `1024` tokens), not a single vLLM server configuration flag.
2. `full_vllm_launch_command` is `NULL` on all 7 persisted runs (baseline flags and rollback command cannot be verified).
3. `collector_host_id` is `NULL` (co-location cannot be independently established from artifact metadata).
4. `model_revision`, `tokenizer_revision`, and ModelSpec architecture fields are `NULL`.
5. No `aipi_eval_v1` output quality evaluations were captured for either configuration.

---

## 4. Prompt 05.1 Acceptance Criteria Status

| # | Criterion | Status | Notes |
| --- | --- | --- | --- |
| 1 | Real NVIDIA GPU independently identified | **NOT RUN (GPU REQUIRED)** | Local host is CPU-only (`nvidia-smi` unavailable). |
| 2 | GPU/server co-location established | **NOT RUN (GPU REQUIRED)** | Requires co-located Linux GPU host + PID-to-GPU NVML match. |
| 3 | Persisted recommendation selected & verified | **PARTIAL** | Read-only preview verified against `83684785-a0dc-40b1-9333-72d280d809e4`; not persisted yet until live experiment runs. |
| 4 | Baseline & candidate executed on real server | **NOT RUN (GPU REQUIRED)** | No live vLLM servers available. |
| 5 | >= 3 independent trials per configuration | **NOT RUN (GPU REQUIRED)** | Script enforces >= 3 randomized balanced trials. |
| 6 | Trial-level performance data preserved | **NOT RUN (GPU REQUIRED)** | Runner writes per-trial raw JSON outside Git and persists `BenchmarkRun`s. |
| 7 | Same quality dataset evaluated on both configs | **NOT RUN (GPU REQUIRED)** | Script queries identical `aipi_eval_v1` prompts with identical sampling params. |
| 8 | Performance & quality comparisons reproducible | **PARTIAL** | Reproducible CLI harness & unit tests implemented; live comparison pending GPU. |
| 9 | Final outcome persisted & retrievable via API | **NOT RUN (GPU REQUIRED)** | Zero synthetic outcomes written to `backend/ai_perf_intel.db`. |
| 10 | Report accurately describes results & limitations | **PASS** | All gaps, provenance, and blockers explicitly documented. |

---

## 5. Reproducible Execution Commands (Linux NVIDIA GPU Host)

A dedicated execution harness was added at [run_real_gpu_optimization_experiment.py](file:///c:/ai-performance-intelligence/scripts/run_real_gpu_optimization_experiment.py).

### Step A — CPU-safe Export Mode Plan (already runnable locally)

```bash
python scripts/run_real_gpu_optimization_experiment.py plan \
  --finding-id 83684785-a0dc-40b1-9333-72d280d809e4 \
  --baseline-config-json '{"dtype":"float16","max-num-seqs":128}' \
  --candidate-delta-json '{"max-num-seqs":64}' \
  --repetitions 3 \
  --seed 42
```

### Step B — Start Two Separate User-Managed vLLM Servers (Linux GPU Host)

Do **not** restart an external production server. Start baseline and candidate separately (recording exact PIDs and full commands without secrets):

```bash
# Baseline server (example: --max-num-seqs 128)
vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 127.0.0.1 --port 8000 --dtype float16 --max-num-seqs 128
# Candidate server (example: single-dimension change to --max-num-seqs 64)
vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 127.0.0.1 --port 8001 --dtype float16 --max-num-seqs 64
```

### Step C — Execute Randomized Real-GPU Experiment, Quality Probes, and Persistence

```bash
python scripts/run_real_gpu_optimization_experiment.py run \
  --baseline-url http://127.0.0.1:8000 \
  --candidate-url http://127.0.0.1:8001 \
  --baseline-launch-command "vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype float16 --max-num-seqs 128" \
  --candidate-launch-command "vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype float16 --max-num-seqs 64" \
  --baseline-pid <BASELINE_PID> \
  --candidate-pid <CANDIDATE_PID> \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --model-revision <EXACT_MODEL_REV> \
  --tokenizer-revision <EXACT_TOKENIZER_REV> \
  --repetitions 3 \
  --seed 42 \
  --confirm-colocation \
  --i-confirm-separate-servers
```

Raw per-trial JSONs, quality probe outputs, and `summary.json` are written under `data/traces/opt_experiments/<EXPERIMENT_ID>/` (outside Git), while normalized `BenchmarkRun`, `QualityEvaluation`, `ExperimentComparison`, and `OptimizationOutcome` records are persisted via SQLite/SQLAlchemy and retrievable from `/api/v1/experiments/optimization` and `/api/v1/outcomes`.

---

## 6. Execution Modes: Concurrent vs. Sequential (Prompt 05.2)

[run_real_gpu_optimization_experiment.py](file:///c:/ai-performance-intelligence/scripts/run_real_gpu_optimization_experiment.py) supports two explicit live execution modes via `--execution-mode`:

| Mode | Active vLLM Servers | Best For | Safety Authorization Flag |
| --- | --- | --- | --- |
| `concurrent` (default) | 2 user-managed servers | Multi-GPU or large-VRAM GPUs | `--i-confirm-separate-servers` |
| `sequential` | 1 managed subprocess at a time | Single GPU lacking VRAM for 2 servers (e.g., Tesla T4 16 GB) | `--i-confirm-managed-lifecycle` |

### Sequential Lifecycle Safety & Failure Recovery
- Refuses to start if `/health` already responds on the target port (never silently reuses an existing server).
- Spawns via `subprocess.Popen(argv, shell=False)` after validating launch commands contain no secrets.
- Records PID, redacted command, startup timestamp, startup duration, exit code, termination method, and `shutdown_verified`.
- Verifies NVML PID-to-GPU association (`verify_gpu_colocation`) before benchmarking; aborts and terminates its own child PID on mismatch.
- Uses `terminate()` → bounded wait → `kill()` strictly on the managed child PID, refusing to launch the next server if shutdown is not verified.
- Runs counterbalanced blocks (`ABBA` / `BAAB` with randomized starting role via `--block-strategy counterbalanced`, default) across `>= 3` repetitions per config, recording pre/post GPU temperature, power, utilization, and VRAM snapshots.
- Explicitly tags sequential results `simultaneous_paired_trials: false` — sequential blocks mitigate monotonic drift but are **not** simultaneous paired trials.
- On startup failure, health timeout, co-location failure, benchmark error, or quality evaluation failure, shuts down any active managed process and persists `OptimizationExperiment(status="FAILED")` and `OptimizationOutcome(final_decision="EXPERIMENT_FAILED")` with partial trial metadata.

### Exact CLI Invocation for Sequential Real-GPU Experiment (`max-num-seqs`)

```bash
python scripts/run_real_gpu_optimization_experiment.py run \
  --execution-mode sequential \
  --baseline-url http://127.0.0.1:8000 \
  --baseline-launch-command "vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 127.0.0.1 --port 8000 --dtype float16 --max-num-seqs 128" \
  --candidate-launch-command "vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 127.0.0.1 --port 8000 --dtype float16 --max-num-seqs 64" \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --model-revision <EXACT_MODEL_REV> \
  --tokenizer-revision <EXACT_TOKENIZER_REV> \
  --expected-diff-flag max-num-seqs \
  --block-strategy counterbalanced \
  --repetitions 3 \
  --seed 42 \
  --confirm-colocation \
  --i-confirm-managed-lifecycle
```

### Read-Only Sequential Plan Preview (CPU-safe)

```bash
python scripts/run_real_gpu_optimization_experiment.py plan \
  --execution-mode sequential \
  --block-strategy counterbalanced \
  --finding-id 83684785-a0dc-40b1-9333-72d280d809e4 \
  --baseline-config-json '{"dtype":"float16","max-num-seqs":128}' \
  --candidate-delta-json '{"max-num-seqs":64}' \
  --repetitions 3 \
  --seed 42
```

---

## 7. Provenance & Remaining Limitations

- **Provenance legend:** `MEASURED` (live server/NVML observation), `SIMULATED` (unit tests/synthetic only), `ESTIMATED` (recommendation rationale/model-derived), `THEORETICAL` (spec sheet/compute capability reference), `UNAVAILABLE` (missing signal such as unattached GPU or profiler-derived achieved DRAM bandwidth).
- **Achieved DRAM bandwidth:** Not available via NVML activity percentages; remains `UNAVAILABLE` unless valid profiler counters are collected.
- **Quality dataset scope:** `aipi_eval_v1` (15 deterministic probes) detects gross regressions only and does **not** measure general LLM quality.
- **Next required action:** Provision or connect a rented Linux NVIDIA GPU host, run Steps B–C above, and update this report with the real `MEASURED` baseline vs. candidate comparison, quality gate result, and persisted outcome ID.

---

## 8. `2027-01-02` Addendum — Google Colab NVIDIA L4 Sequential Run F Executed

Sections 1–7 above preserve the original Prompt 05.1/05.2 local CPU-only Windows status. A live sequential single-dimension optimization experiment was subsequently executed on **Google Colab NVIDIA L4** (see [COLAB_L4_LIVE_VALIDATION_SUMMARY.md](./COLAB_L4_LIVE_VALIDATION_SUMMARY.md) and `data/validation_runs_l4_20270102/SHA256_MANIFEST.json`):

- **Experiment / Outcome ID (isolated `l4_run_f.db` on Google Drive):** `REAL_GPU_SEQ_20270102T103420Z_b2cc97` (`ace5e24d-7ca8-43a2-9486-b1e4e80e84f5`) / outcome `34fac0ea-eaf6-4672-8c21-70f802ca9948`.
- **Environment:** `NVIDIA L4` (`GPU-54348f61-5b91-191d-8a03-5c95fa9cbe1b`, `SM 8.9`, `22.494 GB`), `vLLM 0.7.3`, `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`), BF16, `P=2048, O=512, c=64`.
- **Single-dimension change:** `--gpu-memory-utilization`: `0.25` → `0.50` (`config_verification_status: VERIFIED`, `6/6` counterbalanced sequential trials, `simultaneous_paired_trials: false`).
- **Paired quality evaluation (`aipi_eval_v1`, 15 probes, `MEASURED`):** `VERIFIED` / `QUALITY_PASS` (`task_accuracy = 0.7333`, `exact_match = 0.5556`, `token_f1 = 0.6597`, `json_validity = 1.0`, Δ `0.0` across all metrics). Raw quality probe outputs are archived under `data/validation_runs_l4_20270102/l4_live_run_f_20270102T103343Z/opt_experiments/REAL_GPU_SEQ_20270102T103420Z_b2cc97/`.
- **Final decision (original Drive row, pre-Prompt-`07.9` `comparison.py`):** **`INCONCLUSIVE`** (`MEASURED`) — stale metric-name lookup on Drive marked streaming latencies and VRAM `UNAVAILABLE`.
- **Recomputed decision (`2027-01-02`, read-only on `l4_run_f.db` with current `comparison.py`):** **`REGRESSED`** (`MEASURED`, `12/13` metrics populated; see `data/validation_runs_l4_20270102/l4_live_run_f_20270102T103343Z/run_f_recomputed_comparison_current_code.json`). `tpot_ms` regressed from `67.17` → `78.84 ms` (`+17.39%`, diff 95% CI `[+6.01, +17.35] ms`, non-overlapping); `vram_used_mib` rose `6,160.88` → `11,760.88 MiB` (`+90.90%`, non-overlapping); `ttft_ms` (`-9.48%`), `requests_per_sec` (`+3.30%`), and `output_tokens_per_sec` (`+1.85%`) remained `inconclusive` (overlapping 95% CIs).
- **Remaining gaps:** Sync current `comparison.py` to Drive/Colab (`P3`) and optionally run `5–7` trials/config to narrow `ttft_ms` / throughput CIs. Client-side streaming capture was already active during Run F. Historical `backend/ai_perf_intel.db` (Tesla T4 / `vLLM 0.34.0`) was not modified.
