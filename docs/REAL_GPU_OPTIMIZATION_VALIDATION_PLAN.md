# Real GPU Optimization Validation Plan (Prompt 07.5 / 07.6 — NVIDIA L4)

**Status:** `READY FOR COLAB EXECUTION — PENDING USER APPROVAL`
**Target Hardware:** Google Colab `NVIDIA L4` (`24 GB VRAM`, compute capability `8.9`, GDDR6)
**Target Software (user-supplied Colab context):** Python `3.12.3`, vLLM `0.7.3`, PyTorch `2.5.1+cu124`, `Qwen/Qwen2.5-1.5B-Instruct`, `BF16`
**Prerequisite Gap Analysis:** [REAL_GPU_VALIDATION_GAP_ANALYSIS.md](file:///c:/ai-performance-intelligence/docs/REAL_GPU_VALIDATION_GAP_ANALYSIS.md)

> [!IMPORTANT]
> Do not execute these commands until approved for Colab runtime usage. No live GPU experiments, server restarts, database writes, or Git commits were executed during Prompts 07.5–07.6. Every metric produced during execution must preserve its provenance tag (`MEASURED`, `ESTIMATED`, `THEORETICAL`, `UNAVAILABLE`). Only strictly `MEASURED` benchmark metrics and `MEASURED` quality evaluations can support `OPTIMIZATION_ACCEPTED`.

---

## 1. Current Implementation Status & Evidence Baseline

- **Software readiness:** All required capture, co-location, telemetry, diagnostic, optimization, quality evaluation (`aipi_eval_v1`), and persistence components are implemented and CPU-tested.
- **L4 artifacts locally verified:** **None** (`aipi_l4_cuda_gpu_trace.txt`, `aipi_l4_cuda_trace.nsys-rep`, Nsight Compute outputs, and L4 DB rows are absent locally).
- **Historical DB contents:** Only `Tesla T4` (`vLLM 0.34.0`) runs exist in `backend/ai_perf_intel.db`. Never compare or mix Tesla T4 (`SM 7.5`, `vLLM 0.34.0`) observations directly against L4 (`SM 8.9`, `vLLM 0.7.3`) trials.
- **vLLM `0.7.3` notable behavior:** Automatic prefix caching is **OFF by default** in vLLM `0.7.3` (changed to ON in `0.8.0`). Keep `--cache-control unique_prefixes` for standard baseline/preemption/bandwidth runs unless explicitly testing prefix caching.

---

## 2. Pre-Flight Environment & Identity Capture (Colab L4)

Run **once** per fresh Colab L4 session before Scenarios E, B, C, and F:

1. Verify GPU, driver, CUDA, Python, PyTorch, vLLM, NVML, and `psutil` (required for child-PID discovery):
   ```bash
   nvidia-smi --query-gpu=name,uuid,memory.total,compute_cap,driver_version --format=csv
   python3 -c "import torch, vllm, pynvml, psutil; print('torch', torch.__version__, 'vllm', vllm.__version__)"
   which nsys ncu || true
   ```
2. Record an immutable environment snapshot and fetch the exact HuggingFace `config.json` and `tokenizer_config.json` (plus commit hashes) into a local folder outside Git (e.g., `/tmp/aipi_l4_meta/`):
   ```bash
   python3 deployment/gpu/capture_env_snapshot.py --output /tmp/aipi_l4_meta/env_snapshot.json
   ```
3. Prepare `/tmp/aipi_l4_meta/l4_theoretical_hw.json` using **only verified NVIDIA L4 datasheet values** (clearly tagged `THEORETICAL` — never mixed with NVML-discovered fields):
   - Populate `gpu_architecture`, `memory_type`, `peak_memory_bandwidth_gbps` (do **not** name it `peak_hbm_bandwidth_gbps`; L4 uses GDDR6), `peak_compute_tflops` (for `bfloat16`), and `precision_support`.
   - Record the datasheet URL/document citation in `--hw-spec-source`.
4. Note that Colab runs the collector on the **same physical container** as `vllm serve`, so pass `--confirm-colocation` **only** when running `capture_real_gpu.py` inside the Colab L4 runtime itself (never from a laptop via SSH/ngrok tunnel).

---

## 3. Scenario Runbooks

### 3.1 RUN E — Healthy Negative Control

- **Objective:** Verify AIPI does **not** fabricate a bottleneck on a healthy, lightly loaded L4 workload.
- **Server launch (isolated terminal / backgrounded cell, record `$VLLM_PID`):**
  ```bash
  vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 --max-model-len 2048 \
    --gpu-memory-utilization 0.85 --max-num-seqs 64 &
  VLLM_PID=$!
  ```
- **Capture (3 independent repetitions, unique prefixes, conservative load):**
  ```bash
  python3 scripts/capture_real_gpu.py capture \
    --scenario run_e_negative_control \
    --base-url http://127.0.0.1:8000 \
    --model-name Qwen/Qwen2.5-1.5B-Instruct \
    --launch-command "vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 2048 --gpu-memory-utilization 0.85 --max-num-seqs 64" \
    --vllm-pid "$VLLM_PID" \
    --confirm-colocation \
    --prompt-length 128 --output-length 64 \
    --concurrency 2 --request-count 20 --warmup-count 3 \
    --repetitions 3 --seed 42 --cache-control unique_prefixes \
    --model-config-json /tmp/aipi_l4_meta/config.json \
    --tokenizer-config-json /tmp/aipi_l4_meta/tokenizer_config.json \
    --theoretical-hw-json /tmp/aipi_l4_meta/l4_theoretical_hw.json \
    --hw-spec-source "NVIDIA L4 Tensor Core GPU Datasheet" \
    --output data/traces/l4_run_e_negative_control.json
  ```
- **Validate & evaluate (two-step isolated Run E check):**
  ```bash
  python3 scripts/capture_real_gpu.py validate data/traces/l4_run_e_negative_control.json
  python3 scripts/capture_real_gpu.py eval-run-e \
    data/traces/l4_run_e_negative_control.json \
    --database-url sqlite:///:memory: \
    --output data/traces/l4_run_e_evaluation.json
  ```
  *(Note: `eval-run-e` normalizes SQLite paths/URIs and refuses the application default database — always pass `sqlite:///:memory:` or a fresh temporary DB path. It imports the validated archive, executes all 9 rules via `run_diagnostic_suite()`, and passes `expected_rule_ids` into `evaluate_run_e_negative_control()`. It exits `0` **only** on `NEGATIVE_CONTROL_PASSED`; partial, insufficient, invalid, or detected results exit non-zero.)*
- **Readiness distinction:**
  - **Capture & diagnostic execution readiness:** Scripts and tests can capture, import, execute all 9 rules, and classify results fail-closed.
  - **Complete healthy negative-control validation:** Requires real L4 evidence where **all 9** expected rules are evaluable and return `NO_SIGNIFICANT_BOTTLENECK_DETECTED`. **`NEGATIVE_CONTROL_PARTIAL_EVIDENCE` is NOT a successful or passed negative control.**
- **Acceptance criteria:**
  - `colocation.association_status == "VERIFIED"` (child worker PID match documented if spawned).
  - `0%` errors, valid `MEASURED` TTFT/TPOT/throughput and vLLM `/metrics` samples.
  - Zero false-positive `DETECTED` bottleneck findings and zero `INVALID_DIAGNOSTIC_RESULTS` entries.
  - All 9 evaluable rules return `NO_SIGNIFICANT_BOTTLENECK_DETECTED` (`NEGATIVE_CONTROL_PASSED`). If some rules remain `INSUFFICIENT_EVIDENCE` (e.g., Rule C without `ncu`), `evaluate_run_e_negative_control()` reports `NEGATIVE_CONTROL_PARTIAL_EVIDENCE` and exits non-zero.

---

### 3.2 RUN B — Positive Preemption Validation

- **Objective:** Induce **genuine** vLLM KV-cache preemption (`vllm_preemptions_total` delta `> 0`) and confirm `Rule A` detects it solely from the preemption counter.
- **Server launch (isolated constrained memory budget — stop Run E server cleanly first):**
  ```bash
  vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 --max-model-len 4096 \
    --gpu-memory-utilization 0.35 --max-num-seqs 64 &
  VLLM_PID=$!
  ```
  *(Note: if `0.35` leaves insufficient room for model weights + CUDA graphs on vLLM `0.7.3`, raise slightly to `0.40`–`0.45` and increase `--concurrency` / `--prompt-length` / `--output-length` until `num_preemptions_total` strictly increases.)*
- **Capture:**
  ```bash
  python3 scripts/capture_real_gpu.py capture \
    --scenario run_b_kv_cache_pressure \
    --base-url http://127.0.0.1:8000 \
    --model-name Qwen/Qwen2.5-1.5B-Instruct \
    --launch-command "vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.35 --max-num-seqs 64" \
    --vllm-pid "$VLLM_PID" \
    --confirm-colocation \
    --prompt-length 1024 --output-length 512 \
    --concurrency 24 --request-count 36 --warmup-count 2 \
    --repetitions 3 --seed 100 --cache-control unique_prefixes \
    --model-config-json /tmp/aipi_l4_meta/config.json \
    --tokenizer-config-json /tmp/aipi_l4_meta/tokenizer_config.json \
    --theoretical-hw-json /tmp/aipi_l4_meta/l4_theoretical_hw.json \
    --hw-spec-source "NVIDIA L4 Tensor Core GPU Datasheet" \
    --output data/traces/l4_run_b_preemption.json
  ```
- **Acceptance criteria:**
  - `evaluate_run_b_preemption_hypothesis(...)["status"] == "PREEMPTION_VALIDATED"` (`preemption_delta > 0`).
  - If `preemption_delta == 0`, **do not** label Run B validated — record `HYPOTHESIS_NOT_TRIGGERED` and tune workload/memory budget.
  - `Rule A` returns `DETECTED` referencing supporting `vllm_preemptions_total` and `vllm_kv_cache_usage_ratio` `MetricSample` IDs.

---

### 3.3 RUN C — Profiler-Derived Achieved DRAM Bandwidth (Nsight Compute)

- **Objective:** Measure real achieved DRAM bandwidth (`GB/s`) via Nsight Compute (`ncu`) hardware counters — **never** substituting NVML memory-controller `%` or DCGM `DRAM_ACTIVE`.
- **Step 1 — Check `ncu` permissions in Colab:**
  ```bash
  ncu --query-metrics | grep -E "dram__bytes_(read|write)\.sum|dram__bytes\.sum\.per_second|gpu__time_duration\.sum" | head -n 20
  ```
  *(If Colab disables GPU performance counters with `ERR_NVGPUCTRPERM`, record Run C as `BLOCKED / INSUFFICIENT_EVIDENCE` — never fall back to NVML `%`.)*
- **Step 2 — Profile representative decode kernel(s) with explicit SI CSV export:**
  ```bash
  ncu --csv \
    --metrics dram__bytes_read.sum,dram__bytes_write.sum,dram__bytes.sum.per_second,gpu__time_duration.sum \
    --target-processes all \
    --launch-skip 50 --launch-count 20 \
    --export /tmp/aipi_l4_meta/run_c_decode \
    <SHORT_VLLM_OR_PYTORCH_DECODE_REPRO_COMMAND> > /tmp/aipi_l4_meta/run_c_ncu.csv
  ```
  *(Avoid profiling the entire long-running API server under `ncu`; prefer profiling a bounded decode micro-benchmark or controlled `vllm.LLM` offline decode script matching `Qwen/Qwen2.5-1.5B-Instruct`, `BF16`, batch sizes `1`, `4`, `16`.)*
- **Step 3 — Parse strictly into AIPI `MetricSample` JSON (and run a real NCU-output smoke test):**
  ```bash
  python3 scripts/capture_real_gpu.py ncu-parse \
    /tmp/aipi_l4_meta/run_c_ncu.csv \
    --benchmark-id <RUN_C_BENCHMARK_ID> \
    --output data/traces/l4_run_c_ncu_samples.json
  ```
  *(Mandatory smoke-test requirement: verify the real Colab `ncu --csv` header columns, unit strings, and invocation IDs match `ID, Kernel Name, Metric Name, Metric Unit, Metric Value` without triggering `missing_required_ncu_csv_columns`, `malformed_ncu_identity_column`, or `duplicate_ncu_metric_row` before relying on parsed outputs.)*
- **Step 4 — Evaluate `Rule C` & Roofline:**
  - Compare `dram_bandwidth_achieved_gbps` (`MEASURED`, source `nsight_compute`) against `peak_memory_bandwidth_gbps` (`THEORETICAL`, L4 datasheet) and `gpu_sm_utilization_pct` (`MEASURED`, NVML).
  - Run `evaluate_roofline(...)` across batch sizes to verify arithmetic intensity (`ESTIMATED`) shift across batch sizes.
- **Acceptance criteria:**
  - Valid `MEASURED` `dram_bandwidth_achieved_gbps` samples with exact raw counter names and SI units.
  - Clear distinction between achieved `GB/s`, theoretical peak `GB/s`, NVML `%`, and DCGM `DRAM_ACTIVE`.
  - Rule C classifies accurately (`DETECTED` vs. `NO_SIGNIFICANT_BOTTLENECK_DETECTED` vs. `INSUFFICIENT_EVIDENCE` if `ncu` blocked).

---

### 3.4 RUN F — Evidence-Gated Optimization Candidate & Quality Evaluation

- **Objective:** Complete one auditable single-dimension optimization experiment on NVIDIA L4 (`vLLM 0.7.3`) **only when justified by measured evidence** using the existing hardened sequential runner.
- **Stop rule (`NO_CANDIDATE_JUSTIFIED`):** Do **not** assume `--max-num-seqs 128 → 64` (or any other flag) is an optimization before measuring. In particular, changing `--max-num-seqs` on a `concurrency=2` baseline workload is **not** defensible because the workload never exercises that scheduler limit. If Run E, Run B, Run C, or another representative workload capture produces no defensible `DETECTED` bottleneck — or no workload-relevant single-dimension hypothesis can be formulated — **stop and record `NO_CANDIDATE_JUSTIFIED`** instead of forcing a Run F experiment.
- **Mandatory pre-experiment candidate gate (complete before executing Step 1):**
  1. **Measured bottleneck & finding ID:** Reference a persisted `DETECTED` finding with supporting `MEASURED` `MetricSample` IDs from a workload **representative of the optimization target** (note: Run E is expected to emit no `DETECTED` finding, and Run B is an intentionally memory-starved preemption test — do not generalize Run B flags directly to a healthy baseline without confirming the mechanism applies).
  2. **Causal mechanism:** State how the single-dimension configuration change targets the observed bottleneck.
  3. **Workload relevance proof:** Confirm the Run F workload actually exercises the modified resource or scheduler limit (for example, only evaluate `--max-num-seqs` when offered load/concurrency actually reaches the proposed limit; only evaluate `--enable-prefix-caching` on vLLM `0.7.3` under an explicitly repeated-prefix workload, never under `unique_prefixes`).
  4. **Pre-registered success criteria:** Record target primary metric(s), minimum effect direction/magnitude, acceptable regression bounds, and quality gate thresholds before running the candidate.
- **Conditional hypothesis examples (NOT predetermined defaults):**
  - `--gpu-memory-utilization` (only if KV-cache pressure / capacity waiting is `DETECTED` and current baseline leaves safe VRAM headroom).
  - `--max-num-batched-tokens` (only if scheduler/chunked-prefill queueing is `DETECTED` under matching arrival rate).
  - `--max-num-seqs` (only if concurrency/active-sequence contention is `DETECTED` **and** workload concurrency actually saturates the cap).
  - `--enable-prefix-caching` (vLLM `0.7.3` defaults prefix caching **OFF**; valid only for repeated-prefix workloads).
- **Step 1 — Read-only runtime-aware plan preview (safe on CPU or Colab):**
  *(Note: `--runtime-context-json` expects an **inline JSON string** parsed via `json.loads()`, not a file path.)*
  ```bash
  python3 scripts/run_real_gpu_optimization_experiment.py plan \
    --finding-id <PERSISTED_DETECTED_FINDING_ID> \
    --execution-mode sequential \
    --block-strategy counterbalanced \
    --runtime-context-json '{"vllm_version":"0.7.3","gpu_model":"NVIDIA L4","compute_capability":"8.9","memory_capacity_gb":24.0,"gpu_count":1,"model_name":"Qwen/Qwen2.5-1.5B-Instruct","weight_dtype":"bfloat16"}' \
    --baseline-config-json '<BASELINE_FLAG_JSON>' \
    --candidate-delta-json '<SINGLE_DIM_CANDIDATE_DELTA_JSON>' \
    --repetitions 3 \
    --seed 42
  ```
- **Step 2 — Ensure no stray vLLM server is listening on ports `8000` / `8001`, then execute sequential experiment:**
  *(Always pass `--expected-diff-flag` explicitly matching your evidence-selected single dimension, an explicit isolated `--database-url` distinct from the default historical DB, and a distinct `--candidate-url`. Sequential mode still runs only one managed server at a time. The script preserves `--expected-diff-flag` default `"max-num-seqs"` only for backward compatibility and rejects any command diff that does not match it.)*
  ```bash
  python3 scripts/run_real_gpu_optimization_experiment.py run \
    --execution-mode sequential \
    --baseline-url http://127.0.0.1:8000 \
    --candidate-url http://127.0.0.1:8001 \
    --baseline-launch-command "vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 127.0.0.1 --port 8000 <BASELINE_FLAGS>" \
    --candidate-launch-command "vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 127.0.0.1 --port 8001 <CANDIDATE_FLAGS>" \
    --model-name Qwen/Qwen2.5-1.5B-Instruct \
    --model-revision "<EXACT_MODEL_COMMIT_SHA>" \
    --tokenizer-revision "<EXACT_TOKENIZER_COMMIT_SHA>" \
    --expected-diff-flag "<SELECTED_SINGLE_DIM_FLAG>" \
    --block-strategy counterbalanced \
    --repetitions 3 \
    --seed 42 \
    --database-url sqlite:////tmp/aipi_l4_meta/l4_validation.db \
    --confirm-colocation \
    --i-confirm-managed-lifecycle
  ```
- **Quality evaluation:** Both configurations automatically execute identical `aipi_eval_v1` prompts (15 deterministic probes across QA, exact match, structured JSON, classification, short factual) with identical sampling parameters. Record explicitly that `aipi_eval_v1` detects gross regressions only and does **not** measure general LLM quality.
- **Acceptance criteria:**
  - Counterbalanced blocks (`ABBA` / `BAAB`), `>= 3` independent trials per config, `simultaneous_paired_trials: false` preserved.
  - Verified managed process-tree shutdown (`shutdown_verified: true`) between every server swap.
  - Verified PID-to-GPU co-location on every server start.
  - Strictly `MEASURED` provenance on both benchmark metrics and paired quality evaluations (`SIMULATED`, `ESTIMATED`, `THEORETICAL`, `UNAVAILABLE`, or mixed non-`MEASURED` provenance can **never** yield `OPTIMIZATION_ACCEPTED`).
  - Paired quality comparison completed and quality gate applied (`OPTIMIZATION_ACCEPTED` only if performance improves, all required evidence is `MEASURED`, **and** quality passes; otherwise `QUALITY_REJECTED`, `QUALITY_UNVERIFIED`, `PERFORMANCE_REGRESSED`, `NEUTRAL`, or `INCONCLUSIVE`).
  - Raw outputs saved under `data/traces/opt_experiments/<EXPERIMENT_ID>/` and outcome persisted & retrievable via `/api/v1/experiments/optimization` and `/api/v1/outcomes`.

---

## 4. Required Metrics & Provenance Matrix

| Signal | Source | Unit | Provenance | Scenarios |
| --- | --- | --- | --- | --- |
| TTFT / TPOT / E2E / Throughput | `VLLMAdapter` (monotonic clock, API `usage`) | `ms` / `req/s` / `tokens/s` | `MEASURED` | E, B, C, F |
| `vllm_kv_cache_usage_ratio`, `running`, `waiting`, `preemptions_total` | vLLM `/metrics` (raw name preserved) | `ratio` / `requests` / `count` | `MEASURED` | E, B, C, F |
| GPU SM util, VRAM used/total, power, temp, clocks | NVML (co-located host, verified PID tree) | `%` / `bytes` / `W` / `C` / `MHz` | `MEASURED` | E, B, C, F |
| NVML memory-controller utilization | NVML | `%` (activity, **not** GB/s) | `MEASURED` | E, B, C, F |
| DCGM `DRAM_ACTIVE` (if DCGM installed) | DCGM | `ratio` (corroborating, **not** GB/s) | `MEASURED` / `UNAVAILABLE` | C (optional) |
| `dram_bandwidth_achieved_gbps` | Nsight Compute (`ncu`) CSV counters | `GB/s` | `MEASURED` / `UNAVAILABLE` | C |
| `peak_memory_bandwidth_gbps`, `peak_compute_tflops` | NVIDIA L4 Datasheet | `GB/s` / `TFLOP/s` | `THEORETICAL` | C, Roofline |
| Arithmetic intensity | `roofline.py` (`ModelSpec` + workload dims) | `FLOP/byte` | `ESTIMATED` | C, Roofline |
| Quality metrics (`exact_match`, `token_f1`, `json_validity`) | `aipi_eval_v1` deterministic probes | ratio `[0, 1]` | `MEASURED` | F |

---

## 5. Statistical & Quality Methodology

- **Independent repetitions:** Minimum `3` independent trials per configuration (never treat individual requests inside one trial as independent trials). Increase to `5+` if variance is high or confidence intervals overlap.
- **Dispersion:** Always report mean/median alongside min/max, standard deviation, or CI — never single-run point estimates.
- **Sequential & statistical limitation (important):** `sequential` mode swaps one server at a time using counterbalanced blocks (`ABBA` / `BAAB`) and records thermal/power snapshots to mitigate monotonic drift. However, `compare_benchmark_runs()` currently performs **unpaired** two-sample Welch's 95% t-CIs across baseline and candidate trial sets — counterbalancing does **not** mean paired or block-aware statistical modeling is implemented. Never label sequential runs as simultaneous paired trials.
- **Measured-only acceptance invariant:** `OPTIMIZATION_ACCEPTED` strictly requires `MEASURED` provenance on both benchmark metrics (`stat_comparison.provenance == "MEASURED"` and every non-unavailable primary metric `MEASURED`) and both quality evaluations (`baseline_provenance == "MEASURED"`, `candidate_provenance == "MEASURED"`).
- **Alias conflict safety:** If multiple valid aliases exist for the same canonical metric (e.g., `ttft_ms.mean` and `client_ttft_mean_ms`), they must agree within `rel_tol=1e-3`, `abs_tol=1e-6` after exact unit conversion. Disagreement marks the metric `UNAVAILABLE` / `ambiguous=True`, forces `INCONCLUSIVE` for primary metrics, and blocks `OPTIMIZATION_ACCEPTED`.
- **Quality gate:** Default `QualityGateThresholds` (`max_accuracy_regression=0.02`, `min_json_validity=0.95`, `max_invalid_output_rate=0.05`, `min_paired_samples=10`). Performance improvement alone never marks an optimization successful.

---

## 6. Risks, Dependencies & Shutdown Checklist

| Risk | Mitigation |
| --- | --- |
| Colab blocks Nsight Compute counters (`ERR_NVGPUCTRPERM`) | Report Run C `INSUFFICIENT_EVIDENCE`; never substitute NVML `%` |
| vLLM `0.7.3` child worker PID differs from parent API PID | `resolve_colocation_target_pid()` matches descendant tree via `psutil` |
| Colab disconnects mid-experiment | Save each trace archive and `opt_experiments/<ID>/` directory to persistent storage after each scenario |
| Thermal drift across sequential blocks | Use `--block-strategy counterbalanced` and inspect pre/post GPU temp & clock snapshots |
| Unintended cost / orphaned server | Verify no `vllm` process remains (`ps aux | grep vllm`), export archives, record start/end runtime in `deployment/gpu/cost_tracker.py`, and terminate Colab GPU runtime |
