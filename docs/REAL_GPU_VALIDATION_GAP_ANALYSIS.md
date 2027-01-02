# Real GPU Validation Gap Analysis (Prompt 07.5 — NVIDIA L4 Preparation)

**Status:** `PREPARATION COMPLETE — REAL L4 EXECUTION NOT YET RUN`
**Repository:** `C:\ai-performance-intelligence` (base commit `9452604` + uncommitted Prompt 07.5 readiness edits)
**Target environment (user-supplied context):** Google Colab NVIDIA L4 (`24 GB VRAM`, SM `8.9`), Python `3.12.3`, vLLM `0.7.3`, PyTorch `2.5.1+cu124`, `Qwen/Qwen2.5-1.5B-Instruct`, `BF16`.

> [!IMPORTANT]
> Per `AGENTS.md` Sections 4 and 12, no real-GPU optimization or L4 validation result is claimed in this document. No database migrations or writes were performed on `backend/ai_perf_intel.db`, no live GPU processes were launched or stopped, and no Git commits were created during Prompt 07.5.

---

## 1. Verified Local Artifact Inventory

Prompt 07.5 referenced prior Google Colab L4 evidence. Every file in the repository was checked (excluding `.venv`, `node_modules`, `__pycache__`, `.git`, `dist`):

| Referenced Artifact / Claim | Local Status | Verification Evidence |
| --- | --- | --- |
| `aipi_l4_cuda_gpu_trace.txt` | **MISSING** | Not found anywhere in `C:\ai-performance-intelligence` |
| `aipi_l4_cuda_trace.nsys-rep` | **MISSING** | Not found anywhere in `C:\ai-performance-intelligence` |
| Nsight Compute (`ncu`) CSV / `.ncu-rep` files | **MISSING** | Not found anywhere in `C:\ai-performance-intelligence` |
| L4 baseline benchmark runs in SQLite | **MISSING** | `backend/ai_perf_intel.db` holds only `Tesla T4` (`GPU-cfc63cec-e5d6-08dd-681c-20671a9be988`, `vLLM 0.34.0`) |
| `data/traces/` archives | **EMPTY** | Contains only `.gitkeep` |
| `artifacts/colab_experiments/*.json` (Tesla T4) | **PRESENT (12 files)** | Historical `RUN_B2` and `EXPERIMENT_C` exports (`Tesla T4`, `vLLM 0.34.0`) |
| Runtime DB (`backend/ai_perf_intel.db`) | **PRESENT (read-only verified)** | Alembic `0005_experimentation_and_quality`; `7` runs, `61,486` samples, `7` findings, `0` recommendations, `0` experiments, `0` quality evals, `0` outcomes |

**Consequence:** The cited L4 baseline metrics (`~2.095 req/s`, `~37.6 ms` TTFT, `~14.55 ms` TPOT, `0%` error) and Nsight findings cannot be verified locally in this checkout and must be treated as external user-supplied context until captured or uploaded during Colab execution.

---

## 2. Capability Classification

### 2.1 Already Implemented and Verified (CPU-Only Suite + Read-Only DB)
- Strict architecture boundaries (`app.intelligence` / `app.experimentation` never import `app.measurement`).
- Provenance enforcement (`MEASURED`, `SIMULATED`, `ESTIMATED`, `THEORETICAL`, `UNAVAILABLE`).
- `OpenAICompatibleAdapter` and `VLLMAdapter` (`/health`, `/v1/models`, `/version`, `/metrics` raw Prometheus preservation + dynamic mapping, monotonic timing, usage-payload token counts).
- `HardwareDiscoveryCollector` with strict separation of VRAM capacity, NVML memory-controller activity %, DCGM `DRAM_ACTIVE`, achieved DRAM bandwidth (`UNAVAILABLE` unless profiler-backed), and theoretical `peak_memory_bandwidth_gbps`.
- `verify_gpu_colocation()` enforcing explicit confirmation, loopback warning, GPU UUID presence, NVML PID check, and optional `allowed_target_pids`.
- `BenchmarkRunner` (closed-loop, open-loop FIXED/POISSON, `BLOCK`/`DROP`, warm-up exclusion, cancellation, timeout, statistics).
- `TelemetrySampler` (concurrent background polling tied to `benchmark_id`).
- `capability_registry.py` (`"l4": (8, 9)` reference; BF16 allowed on `SM >= 8.0`; native FP8 allowed on `SM >= 8.9`; `PREFIX_CACHING_DEFAULT_ON_MIN_VERSION = (0, 8, 0)` so vLLM `0.7.3` correctly reports prefix caching as **not** default-on).
- `scripts/run_real_gpu_optimization_experiment.py` (concurrent & sequential single-GPU modes, POSIX `start_new_session=True`, `psutil` recursive tree tracking & verified shutdown, runtime-aware planning, `aipi_eval_v1` quality evaluation, `OptimizationOutcome` persistence).
- Diagnostic rules (`Rule A` preemption, `Rule B` queueing, `Rule C` memory bandwidth decode, plus `GPU_COMPUTE_SATURATION`, `KV_CACHE_PRESSURE`, `DECODE_VS_PREFILL_BOTTLENECK`, `CPU_HOST_BOTTLENECK`, `INSUFFICIENT_OR_UNRELIABLE_EVIDENCE`, and `run_diagnostic_suite()`).
- Analytical roofline model (`roofline.py`) rejecting NVML `%` and DCGM `DRAM_ACTIVE` as achieved GB/s.

### 2.2 Implemented But Insufficiently Tested (Prior to Prompt 07.5)
- `scripts/capture_real_gpu.py` live capture path had no tests covering child-PID NVML co-location matching, `AccessDenied` / missing `psutil` handling, or Nsight Compute CSV parsing.
- Run E negative-control evaluation had no dedicated helper or test in `capture_real_gpu.py`.

### 2.3 Partially Implemented (Gaps Closed in Prompt 07.5 Preparation)
- **GPU capture identity in `scripts/capture_real_gpu.py`:** Previously called `verify_gpu_colocation(..., target_pid=args.vllm_pid, gpu_process_pids=...)` directly with no recursive process-tree discovery, no `allowed_target_pids`, no advisory TCP listening-port ownership check, and sparse error diagnostics. **Fixed in Prompt 07.5** (see Section 3).
- **`ModelSpec` / `HardwareProfile` metadata flags in `capture_real_gpu.py`:** Previously invoked `discover_model_spec(args.model_name)` with no config/tokenizer files and `hw_collector.discover()` with no theoretical specs, leaving architecture fields and `peak_memory_bandwidth_gbps` as `None` (forcing Roofline and Rule C to `UNAVAILABLE`). **Fixed in Prompt 07.5** by adding `--model-config-json`, `--tokenizer-config-json`, `--theoretical-hw-json`, and `--hw-spec-source`.
- **Executor parameter propagation in `capture_real_gpu.py`:** `_make_vllm_executor()` previously hardcoded `temperature=0.0`, `seed=42`, `cache_control="unique_prefixes"`. **Fixed in Prompt 07.5** by propagating CLI values.

### 2.4 Missing Functionality
- **Nsight Compute (`ncu`) parser for Run C:** Previously absent from the entire repository; no path existed to turn real `ncu --csv` DRAM byte/duration counters into `dram_bandwidth_achieved_gbps`. **Added in Prompt 07.5** (`parse_ncu_dram_bandwidth_csv()` and `ncu-parse` subcommand in `scripts/capture_real_gpu.py`).
- **Run E evaluator in `capture_real_gpu.py`:** **Added in Prompt 07.5** (`evaluate_run_e_negative_control()`).
- **Direct CLI import of parsed `ncu` JSON into an existing SQLite `MetricSample` row** (currently `ncu-parse` outputs validated JSON for review/attachment; automatic DB write intentionally deferred to avoid unapproved DB mutations during preparation).
- **Automatic remote HuggingFace `config.json` fetching** (intentional: avoids unexpected network access/tokens; local JSON files via `--model-config-json` / `--tokenizer-config-json` keep provenance explicit).

### 2.5 Blocked by Real-GPU Execution
- **Run E** healthy negative control capture on NVIDIA L4.
- **Run B** positive preemption validation (`vllm_preemptions_total` delta > 0) on NVIDIA L4.
- **Run C** real `ncu` DRAM bandwidth counter capture on NVIDIA L4.
- **Run F** real single-dimension baseline vs. candidate optimization experiment, paired `aipi_eval_v1` quality evaluation, and persisted `OptimizationOutcome` on NVIDIA L4.
- **Upload / archival** of the previously referenced `aipi_l4_cuda_gpu_trace.txt` and `aipi_l4_cuda_trace.nsys-rep` if retained in Colab Drive.

---

## 3. Root Cause Analysis: GPU Capture Identity Problem

On Linux hosts running modern vLLM (including `0.7.3`), `vllm serve` commonly spawns child processes (engine/worker processes) that allocate the CUDA context. NVML (`nvmlDeviceGetComputeRunningProcesses`) reports the **child worker PID**, not the parent HTTP server PID passed via `--vllm-pid`.

### Previous defect in `scripts/capture_real_gpu.py`
1. Passed `--vllm-pid` verbatim to `verify_gpu_colocation()` without scanning descendants.
2. Did not pass `allowed_target_pids` (unlike the hardened `ManagedVLLMProcess` path in `scripts/run_real_gpu_optimization_experiment.py`).
3. Did not check (even advisably) whether the supplied PID tree owned the listening TCP port from `--base-url`.
4. Emitted minimal failure diagnostics when `target_pid not in gpu_process_pids`.

### Fix applied (no security or provenance weakening)
Added to [capture_real_gpu.py](file:///c:/ai-performance-intelligence/scripts/capture_real_gpu.py):
- `discover_process_tree_pids(root_pid, psutil_module=None)`: recursive descendant scan handling `NoSuchProcess`, `AccessDenied`, and missing `psutil` cleanly; never guesses unrelated PIDs.
- `check_listening_port_owner(pids, endpoint_url, psutil_module=None)`: advisory TCP `LISTEN` socket ownership check reporting `MATCHED` / `NOT_FOUND` / `UNAVAILABLE`. Never substitutes for explicit `--confirm-colocation` or trusts `localhost`.
- `resolve_colocation_target_pid(...)`: intersects `{root_pid} ∪ descendants` with NVML `gpu_process_pids`, passes only a verified managed PID plus `allowed_target_pids=managed_set` into `verify_gpu_colocation(...)`, still rejects unrelated GPU PIDs, still warns on loopback URLs, and records structured `colocation_diagnostics` inside `environment_snapshot_json`.

---

## 4. Source Changes & Tests Added (Prompts 07.5 & 07.6)

- Modified: [capture_real_gpu.py](file:///c:/ai-performance-intelligence/scripts/capture_real_gpu.py)
  - Process-tree discovery, advisory port ownership check, and `resolve_colocation_target_pid()`.
  - Strict SI `parse_ncu_dram_bandwidth_csv()` and `ncu-parse` subcommand requiring explicit CSV identity columns (`ID`, `Kernel Name`, `Metric Name`, `Metric Unit`, `Metric Value`), non-blank identity cells, duplicate-row rejection, finite-bandwidth checks, and direct-unit failure reporting (never reads NVML `%` or DCGM `DRAM_ACTIVE`).
  - Hardened `evaluate_run_e_negative_control()` validating all entries against `FindingStatus`, rejecting unknown/malformed/missing statuses as `INVALID_DIAGNOSTIC_RESULTS`, and distinguishing `NEGATIVE_CONTROL_PARTIAL_EVIDENCE` from `NEGATIVE_CONTROL_PASSED`.
  - Optional `--temperature`, `--model-config-json`, `--tokenizer-config-json`, `--theoretical-hw-json`, `--hw-spec-source` flags on `capture`.
- Modified: [comparison.py](file:///c:/ai-performance-intelligence/backend/app/experimentation/comparison.py), [quality.py](file:///c:/ai-performance-intelligence/backend/app/experimentation/quality.py), [outcomes.py](file:///c:/ai-performance-intelligence/backend/app/experimentation/outcomes.py)
  - Enforced conservative provenance aggregation so `MEASURED` never masks `SIMULATED`, `ESTIMATED`, or `THEORETICAL`.
  - Exposed `baseline_provenance` and `candidate_provenance` in quality comparison payloads.
  - Enforced the **measured-only `OPTIMIZATION_ACCEPTED` invariant** in `_decide_outcome()`.
- Added / expanded: [test_l4_validation_readiness.py](file:///c:/ai-performance-intelligence/backend/tests/test_l4_validation_readiness.py) and [test_optimization_workflow.py](file:///c:/ai-performance-intelligence/backend/tests/test_optimization_workflow.py)
  - Deterministic CPU-only regression tests for missing `psutil` with GPU child PID, unsupported NCU units, missing/malformed NCU CSV identity columns, invalid/non-finite/duplicate NCU rows, reachable-endpoint capture refusal on unverified co-location, full Run E status matrix, and non-`MEASURED` provenance blocking `OPTIMIZATION_ACCEPTED`.
- **Known preserved limitations:**
  - `run_real_gpu_optimization_experiment.py` preserves `--expected-diff-flag` default `"max-num-seqs"` for backward compatibility because it actively **rejects** launch diffs not matching that flag (cannot silently run a mismatched experiment); Run F callers must pass `--expected-diff-flag` explicitly.
  - `compare_benchmark_runs()` uses **unpaired** two-sample Welch's 95% t-CIs; counterbalanced sequential blocks mitigate drift qualitatively but are not analyzed with a paired/block-aware statistical model.
  - Real `ncu --csv` smoke testing on Colab L4 remains pending before trusting Run C end-to-end.
  - Run F must follow evidence-gated candidate selection; stop and record `NO_CANDIDATE_JUSTIFIED` if no defensible bottleneck or workload-relevant candidate exists.
- **Run F CLI & metric-contract blockers resolved (Prompt 07.9):**
  - `COMPARED_METRICS` in `comparison.py` now maps unit-verified `BenchmarkRunner` / `HardwareDiscoveryCollector` metric names (`ttft_ms.mean`, `tpot_ms.mean`, `e2e_latency_ms.{mean,p50,p95,p99}` scaled `ms -> seconds`, `gpu_vram_used_bytes` scaled `bytes -> MiB`, `requests_per_sec` accepting `req/s`/`requests/s`) while preserving historical Tesla T4 names and rejecting mismatched units.
  - `rules.py` (Rule B) and `diagnostics.py` (decode-vs-prefill) now resolve `ttft_ms.mean` / `tpot_ms.mean` (`unit == "ms"`) with fallback to `client_ttft_mean_ms` / `client_tpot_mean_ms`.
  - `capture_real_gpu.py` adds `EXPECTED_DIAGNOSTIC_RULE_IDS` (all 9 rules), `expected_rule_ids` enforcement inside `evaluate_run_e_negative_control()`, `run_run_e_archive_evaluation()`, and the isolated `eval-run-e` CLI subcommand.
  - `REAL_GPU_OPTIMIZATION_VALIDATION_PLAN.md` Run F `plan` and `run` CLI examples now pass inline JSON `--runtime-context-json`, required `--database-url`, and distinct `--candidate-url`.
- **Run E readiness distinction & alias/DB-URL safeguards (Prompt 07.10):**
  - `_extract_trial_observation()` in `comparison.py` inspects all matching unit-verified aliases (never silently picking the first). Equivalent converted aliases agree within `rel_tol=1e-3, abs_tol=1e-6` with conservative fail-closed provenance; conflicting aliases return `UNAVAILABLE` (`ambiguous=True`), mark `perf_summary="INCONCLUSIVE"` for primary metrics, and block `OPTIMIZATION_ACCEPTED` in `outcomes.py`. Ordinary multi-sample time-series aggregation within a single alias is unchanged.
  - `eval-run-e` now guards via `_is_default_database_url()` (normalizing Windows case, slashes, `..`/`.`, `file:` URIs, query strings, and percent-encoding). Hardlinks or exotic VFS aliases remain outside path normalization — always use `sqlite:///:memory:` or a fresh temporary database path.
  - **Capture/diagnostic execution readiness** is distinct from **complete healthy negative-control validation**: `NEGATIVE_CONTROL_PARTIAL_EVIDENCE` is never a successful negative control, and `eval-run-e` exits non-zero for partial, insufficient, invalid, or detected outcomes.
- Untouched: `backend/ai_perf_intel.db`, all migrations, `frontend/`, `artifacts/colab_experiments/`.
