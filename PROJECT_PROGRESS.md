# AI Performance Intelligence — Project Progress Log

> **Governing Protocol:** Mandatory chronological record of AIPI development, infrastructure, profiling, testing, and milestones.
> **Rules:** Never fabricate results, never silently delete historical entries, always distinguish validation levels (L1–L6) and data provenance (`MEASURED`, `SIMULATED`, `ESTIMATED`, `THEORETICAL`, `UNAVAILABLE`).

---

## Timeline Summary (Verified Git History + Uncommitted Local Work)

### 2026-12 — Foundations & Core MVP (Committed on `master`)

| Commit | Stage / Milestone | Key Deliverables & Verified Notes |
| --- | --- | --- |
| `852a29b` | **Step 0 — Permanent Engineering Rules** | Created `AGENTS.md` and `CONTRIBUTING.md` establishing provenance tags, architecture boundaries, physical metric semantics, experiment safety, statistical rigor, security, and MVP non-goals. |
| `ca29618` | **Step 1 — Architecture & Monorepo Foundation** | Initial documentation set under `docs/`, FastAPI + Pydantic v2 + SQLAlchemy 2 + Alembic + SQLite backend skeleton, initial 7 models and migration `0001_initial_schema.py`, minimal 4-page dark-first React/TypeScript/Vite/Tailwind shell, Pytest/Vitest/Ruff setup. |
| `7fbe73f` | **Step 1 Correction — SQLite Path & Readiness** | Fixed default SQLite path resolution independent of working directory (`AIPI_DATABASE_URL` preserved). Kept Alembic as sole schema authority (no `create_all()`). Separated `GET /api/v1/health` (liveness + connectivity) from `GET /api/v1/ready` (schema revision + expected tables). |
| `c97101a` | **Step 2 — Measurement Engine** | Implemented `WorkloadAdapter` interface, `SyntheticAdapter` (`SIMULATED`), `OpenAICompatibleAdapter` (monotonic SSE streaming timing, usage-payload token counts only), `VLLMAdapter` (`/version`, raw-first `/metrics`), Prometheus parser, `ModelSpec` & `HardwareProfile` discovery, explicit co-location verification (`colocation.py`), `TelemetrySampler`, `MetricAvailabilityReport`. |
| `c947d53` | **Step 3 — Benchmark Runner & Statistics** | Implemented closed-loop concurrency & open-loop (`FIXED`/`POISSON`) arrival runner, `BLOCK`/`DROP` overload policies, `QUEUED` status migration (`0002_add_queued_benchmark_status.py`), descriptive statistics & CIs, repetition protocol (≥3 independent trials). |
| *(Colab T4 import + Phase 1)* | **Historical Tesla T4 Data Integration** | Added migration `0003_experiment_artifact_fields.py` and idempotent `colab_importer.py`. Imported `7` Google Colab Tesla T4 runs (`61,486` deduplicated `MetricSample` rows: `61,472 MEASURED`, `14 UNAVAILABLE`; `7` `CAPACITY_RELATED_SCHEDULER_QUEUING` findings) from `artifacts/colab_experiments/`. Read-only audit recorded in `POST_IMPORT_DATABASE_AUDIT.md` (2026-12-28). |
| `8551399` | **Step 3.5A — GPU Environment Preparation** | Added `deployment/gpu/` scripts (`setup.sh`, `verify_environment.sh`, `start_vllm.sh`, `stop_vllm.sh`, `capture_env_snapshot.py`, `check_model_fit.py`, `cost_tracker.py`, `verify_vllm_server.py`, `requirements-gpu.txt`, `README.md`, `env.example`) pinned to `vllm==0.7.3` / CUDA 12.4. |
| `1f328ca` | **Step 3.5B — Real GPU Trace Capture Tooling** | Added `scripts/capture_real_gpu.py` and `docs/REAL_GPU_VALIDATION_REPORT.md` template (GPU execution pending at commit time). |
| `be514ee` | **Step 4 — Intelligence Engine & Roofline** | Implemented `backend/app/intelligence/` (`roofline.py`, `rules.py`, `diagnostics.py`, `scheduler_queuing.py`, `validation.py`), strictly isolated from `app.measurement`. Implemented `RULE_A` (preemption), `RULE_B` (queueing), `RULE_C` (memory-bandwidth decode). Read-only acceptance audit saved in `PROMPT_04_FINAL_ACCEPTANCE_AUDIT.md`. |
| `54d4245` | **Step 4.1 — Validation Report & Persistence Enrichment** | Added `docs/INTELLIGENCE_ENGINE_VALIDATION_REPORT.md` (honestly marking `RULE_C` `INCONCLUSIVE` and noting same-session split limitations) and migration `0004_finding_enrichment_fields.py` (`alternative_explanations`, `suggested_next_measurement`). |
| `c28db75` | **Step 5 — Recommendations, Capability Registry & Quality Eval** | Added migration `0005_experimentation_and_quality.py` (4 new tables: `optimization_recommendations`, `optimization_experiments`, `quality_evaluations`, `optimization_outcomes`). Implemented `capability_registry.py`, `recommendations.py`, `export_mode.py`, `comparison.py`, `quality.py` (`aipi_eval_v1.json`, 15 deterministic probes), `outcomes.py`, and API routes (`optimization.py`). |
| `8b40434` | **Step 5.1 — Real GPU Optimization Runner** | Added `scripts/run_real_gpu_optimization_experiment.py` and honest `docs/REAL_GPU_OPTIMIZATION_VALIDATION_REPORT.md` (`INCOMPLETE` on local CPU-only Windows host). |
| `0d50665`..`85be3da` | **Step 5.2 — Sequential Single-GPU Execution Hardening** | Commits `0d50665`, `ffcd498`, `2d843c7`, `788eec6`, `fb8a597`, `0fba02a`, `85be3da`. Added `sequential` execution mode alongside `concurrent`, POSIX `start_new_session=True`, `psutil` recursive process-tree tracking and verified shutdown, runtime-aware planning/export, isolated database requirement, endpoint routing fixes, and process-monitoring hardening. |
| `8741153` | **Step 4.2 — Complete & Harden Intelligence Engine** | Expanded `diagnostics.py` to 9 diagnostic rules covering compute saturation, memory bandwidth, KV-cache pressure, scheduler queueing/preemption, decode vs. prefill, CPU/host bottlenecks, and insufficient/unreliable evidence. |
| `b99404f` | **Step 6 — Four-Page Dark-First Dashboard** | Built live API-backed `OverviewPage.tsx`, `BenchmarksPage.tsx`, `ProfilerPage.tsx`, `ExperimentsPage.tsx`, shared provenance/chart/table/diff primitives under `frontend/src/`. Verified via live browser QA (`1440×900` & `390×844`) against FastAPI `:8000` with T4 DB data. |
| `9452604` | **Step 7 — Independent Audit & Showcase Release** | Added `docs/LIMITATIONS.md`, `docs/TEST_STRATEGY.md`, `docs/INDEPENDENT_AUDIT_REPORT.md`. Updated `README.md` (11 application tables). Verified 2026-12-29: backend `107 passed, 1 warning in 26.54s`, Ruff clean, frontend `tsc` exit `0`, Vitest `3 passed`, Vite build exit `0` (`691.65 kB` JS bundle). |

### 2027-01-02 — Autonomous Validation Agent (Committed)

| Commit | Stage / Milestone | Key Deliverables & Verified Notes |
| --- | --- | --- |
| `7c4aa0b` | **AIPI Validation Agent (Stages 1–6)** | Added `validation_agent/` (48 files, `+13,297` lines) with read-only 9-stage DAG orchestrator, `WriteFence`, `CommandAllowlist`, SHA-256 pre/post target integrity verification, checkpoint/resume, `FailureInvestigator`, `colab_entrypoint.py`, CPU/GPU Python `3.12` profiles, `COLAB_PREFLIGHT_GUIDE.md`, and 16 self-test modules. *(Self-tests were not re-executed in this documentation session.)* |

---

### 2027-01-02 — Scoped Commits of Prompts 07.5–07.11, Stage 1, Stage 2A & L4 Docs (Committed on `master`)

All previously uncommitted code, test, and L4 validation documentation changes were committed in four scoped commits (temporary review zips, `git_diff.txt`, and `validation_agent_releases/` intentionally excluded):

| Commit | Scope | Summary |
| --- | --- | --- |
| `4c73dd4` | **Experimentation Safety (Prompts 07.6–07.11)** | `5` files (`+1,368 / -66`): `comparison.py`, `outcomes.py`, `quality.py`, `test_optimization_workflow.py`, `test_real_gpu_opt_script.py`. |
| `4f64808` | **Stage 1 + Run E Diagnostic/Histogram Hardening** | `6` files (`+1,932 / -193`): `prometheus.py`, `diagnostics.py`, `scheduler_queuing.py`, `test_measurement_prometheus_and_sampler.py`, `test_intelligence_diagnostics.py`, `test_intelligence_queuing.py`. |
| `8a1c134` | **Stage 2A NCU Importer, Rule C Guard & L4 Capture Tooling** | `6` files (`+3,487 / -14`): `ncu_importer.py`, `rules.py`, `scripts/capture_real_gpu.py`, `test_ncu_importer.py`, `test_l4_validation_readiness.py`, `test_intelligence_rules_and_validation.py`. |
| `cccaf53` | **L4 Validation & Planning Docs** | `3` files (`+469`): `docs/COLAB_L4_LIVE_VALIDATION_SUMMARY.md`, `docs/REAL_GPU_OPTIMIZATION_VALIDATION_PLAN.md`, `docs/REAL_GPU_VALIDATION_GAP_ANALYSIS.md`. |
| `b9b6e15` | **Documentation Protocol** | Added `PROJECT_PROGRESS.md`, `CURRENT_STATE.md`, `DECISIONS.md`, `NEXT_STEPS.md`, `AGENT_ACTIVITY.md`. |
| `6188b7b` | **Compact L4 Validation Bundle** | Added `69` compact reports/CSVs/manifests (`239,183` bytes) + `SHA256_MANIFEST.json` indexing all `23` large Drive files (`195,539,392` bytes) under `data/validation_runs_l4_20270102/`. |
| `e092641` | **Merge `origin/master`** | Integrated remote commits `65ac04b`, `1b8824d`, and `5ca1b60` (startup log capture/redaction, deterministic 36-char trial ID, benchmark metric finalization handling). Resolved additive conflict in `backend/tests/test_real_gpu_opt_script.py` keeping both tests. Follow-up commit fixed Windows backslash quoting in `test_managed_process_captures_and_redacts_startup_log_tail` and `ruff format` on `scripts/run_real_gpu_optimization_experiment.py` (`25 passed, 1 warning in 8.41s`; Ruff clean). |

#### Prompts 07.5–07.11 — Pre-GPU Readiness, Safety & Run E False-Positive Fixes
- **Files (`4c73dd4`, `4f64808`, `8a1c134`):** `comparison.py`, `outcomes.py`, `quality.py`, `diagnostics.py`, `rules.py`, `scripts/capture_real_gpu.py`, `test_l4_validation_readiness.py`, `test_optimization_workflow.py`, `test_real_gpu_opt_script.py`, `test_intelligence_rules_and_validation.py`, `docs/REAL_GPU_OPTIMIZATION_VALIDATION_PLAN.md`, `docs/REAL_GPU_VALIDATION_GAP_ANALYSIS.md`.
- **Changes implemented:**
  - Recursive vLLM process-tree & NVML co-location discovery (`discover_process_tree_pids`, `resolve_colocation_target_pid`, `check_listening_port_owner`, `_try_import_psutil`) in `scripts/capture_real_gpu.py`.
  - Strict Nsight Compute (`ncu --csv`) DRAM bandwidth parser (`parse_ncu_dram_bandwidth_csv`) and `ncu-parse` CLI subcommand.
  - `evaluate_run_e_negative_control()` failing closed on unknown/malformed/missing statuses (`NEGATIVE_CONTROL_PARTIAL_EVIDENCE` preserved).
  - Measured-only provenance invariant for `OPTIMIZATION_ACCEPTED`; `_dominant_provenance()` fails closed when unknown provenance values appear alongside `MEASURED`.
  - `COMPARED_METRICS` alias reconciliation with conflict detection (numerical tolerance check instead of silently selecting first alias).
  - SQLite URL protection in `capture_real_gpu.py` hardened using SQLAlchemy URL parsing (handles `sqlite+pysqlite:///`, `file:` URIs, query params, canonical paths).
  - Run E false-positive corrections in `diagnostics.py`:
    - `RULE_GPU_COMPUTE_SATURATION` no longer infers compute saturation from SM `%`/power/throughput activity → returns `INSUFFICIENT_EVIDENCE` without validated compute-specific profiler evidence.
    - `RULE_DECODE_VS_PREFILL` no longer treats phase dominance alone as a bottleneck → returns `NO_SIGNIFICANT_BOTTLENECK_DETECTED` when no bottleneck criteria are met.
- **Note on recovery:** `scripts/capture_real_gpu.py` was previously verified bit-for-bit against `aipi-prompt-07-11-review.zip` (all 7 required symbols present; later updated locally for `ncu --csv` preamble skipping per `docs/COLAB_L4_LIVE_VALIDATION_SUMMARY.md`).

#### Stage 1 — Histogram Correctness & Scheduler Evidence Hardening (Frozen Locally)
- **Files:** `backend/app/measurement/prometheus.py`, `backend/app/intelligence/diagnostics.py`, `backend/app/intelligence/scheduler_queuing.py`, `backend/tests/test_measurement_prometheus_and_sampler.py`, `backend/tests/test_intelligence_diagnostics.py`, `backend/tests/test_intelligence_queuing.py`.
- **Changes implemented:**
  - Fixed `_match_canonical_rule()` so all 7 vLLM histogram families map `_sum` → `"seconds"`, `_count`/`_bucket` → `"count"`.
  - Replaced unsafe `_histogram_mean_seconds()` with `HistogramWindowResult` + `compute_histogram_window_mean()` enforcing: no lifetime-average fallback, exact `_sum`/`_count` timestamp pairing, intermediate reset detection, complete bucket coverage (`incomplete_bucket_coverage`), stable bucket boundaries (`inconsistent_bucket_boundaries`), compatible multi-series windows (`incompatible_multi_series_windows`), overlapping/ambiguous label rejection (`overlapping_label_series`, `ambiguous_label_key_sets`), `_vllm_version` discontinuity detection (`vllm_version_discontinuity`), ignored incomplete source tracking, centralized `_reject()` metadata, and conservative provenance across all contributing rows.
  - Hardened `scheduler_queuing.py` TTFT `context_gaps` check to recognize `ttft_ms.mean` and `client_ttft_mean_ms` only with `unit == "ms"`, finite non-null value, and `provenance != UNAVAILABLE`.
- **Recorded test result (Windows Python `3.13.3`, pre-Stage 2A):** Ruff lint/format passed; focused pytest `38 passed, 1 warning in 28.61s`; full backend pytest `135 passed, 1 warning in 73.18s`. *(Not yet verified on Colab Python `3.12.3`.)*

#### Stage 2A — Strict Nsight Compute DRAM Bandwidth Importer & Rule C Guard
- **Files:** `backend/app/measurement/ncu_importer.py` (untracked), `backend/app/intelligence/rules.py`, `backend/tests/test_ncu_importer.py` (untracked), `backend/tests/test_l4_validation_readiness.py` (untracked).
- **Changes implemented:**
  - Strict validation of `ncu-parse` JSON samples (SHA-256, secret scan, exact `benchmark_id` / `gpu_uuid` / `HardwareProfile.gpu_uuid` / `collector_host_id` checks, `ALLOWED_NCU_METHODS = {"si_bytes_over_duration", "direct_ncu_dram_bytes_per_second"}`, derived SI recomputation within `1e-3 GB/s`, timezone-aware timestamps, `inline_ncu` vs. `offline_ncu_replay` window checks).
  - Preserves per-kernel rows under `dram_bandwidth_kernel_achieved_gbps` with stable identity immune to label drift; disables multi-kernel canonical aggregation (`multi_kernel_aggregation_disabled_missing_execution_evidence`) until execution-order/stream/replay evidence exists.
  - Split-batch `UNAVAILABLE` completeness check across persisted + incoming rows for the same `source_csv_sha256`; enforces max one canonical `dram_bandwidth_achieved_gbps` per benchmark.
  - `dry_run=True` default (zeroed inserted counts) and atomic rollback on conflict/error.
  - `rules.py` (`Rule C`): added `expected_unit="GB/s"`, fail-closed isolation blocking raw per-kernel NCU records, and refusal to average multiple canonical `nsight_compute` rows.
- **Recorded test result (Windows Python `3.13.3`):** Ruff lint/format passed (`4 files already formatted`); `test_ncu_importer.py` `6 passed, 1 warning in 8.40s`; targeted regression suite `36 passed, 1 warning in 32.54s`. *(Full backend pytest suite has not yet been re-run as one pass after Stage 2A.)*

---

### 2027-01-02 — Google Colab NVIDIA L4 Live Validation Campaigns (Documented Externally)

Summarized from [COLAB_L4_LIVE_VALIDATION_SUMMARY.md](file:///c:/ai-performance-intelligence/docs/COLAB_L4_LIVE_VALIDATION_SUMMARY.md). Compact reports, NCU CSVs, parsed NCU JSONs, Run E evaluation JSON, and paired Run F quality JSONs (`69` files, `239,183` bytes) are archived in `data/validation_runs_l4_20270102/`; the `23` large raw JSON/DB/log files (`195,539,392` bytes) remain on Google Drive (`/content/drive/MyDrive/AIPI/validation_runs/`) and are SHA-256-indexed in `data/validation_runs_l4_20270102/SHA256_MANIFEST.json` (`0` secret scan hits).

| Campaign / Run | Drive Folder | Key Reported Result |
| --- | --- | --- |
| CPU Preflight (Python `3.12.3`) | `aipi_preflight_20270102T063706Z_5126cfa6` | `PASSED` — `9/9` core deps compatible, DB `READY` (`0005_experimentation_and_quality`, `11/11` tables), `235` target files unchanged. |
| CPU Static Validation (Python `3.12.3`) | `aipi_val_20270102T070018Z_d47ccb96` | Drive backup pytest: `130 passed, 2 skipped, 0 failed`; `2` Ruff `I001` + `5` unformatted files on Drive backup (local `backend/` is Ruff-clean). |
| L4 Preflight | `aipi_preflight_20270102T071912Z_b78c0017` | `PASSED` — NVIDIA L4 (`GPU-4081f7b8-...`, SM `8.9`, Driver `580.82.07`, Python `3.12.3`, PyTorch `2.5.1+cu124`, vLLM `0.7.3`, Nsight Compute/Systems `2025.3.1.0`). |
| L4 Static Validation | `aipi_val_l4_static_20270102T072412Z` | `5/5` GPU checks `PASSED` (`ncu_counters_permitted: true`); `dram_bandwidth_achieved_gbps: null` (`UNAVAILABLE`). |
| Live `InferenceValidator` + Co-Location | `l4_live_run_e_20270102T093704Z` | `PASSED`/`VERIFIED` (`MEASURED`) — `discover_vllm_process_tree(2807)` → `[2865, 2866]`; NVML matched GPU worker PID `2866`. |
| **Run E — Healthy Negative Control** | `l4_live_run_e_20270102T093704Z` | L4, `Qwen2.5-1.5B-Instruct`, BF16, `c=2, P=128, O=64`, 3 reps. Archive `valid: true`. Evaluated against local `diagnostics.py`: `0` false-positive `DETECTED` rules (`6/9` `NO_SIGNIFICANT_BOTTLENECK_DETECTED`, `3/9` `INSUFFICIENT_EVIDENCE` → `NEGATIVE_CONTROL_PARTIAL_EVIDENCE`). |
| **Run C — NCU DRAM Bandwidth** | `l4_live_run_c_20270102T094042Z` | BF16 GEMV `1x1536 @ 1536x8960`, `ncu 2025.3.1.0`: `dram__bytes.sum.per_second` = `238.59–244.19 GB/s` (~80% of L4 `300 GB/s` `THEORETICAL` GDDR6 peak). Preamble-skip fix applied & verified locally in `scripts/capture_real_gpu.py` (`5/5` raw samples parsed). |
| **Run B — Low-Pressure KV Test** | `l4_live_run_b_20270102T094208Z` | `--gpu-memory-utilization 0.35`, `c=24, P=1024, O=512`, 3 reps → `HYPOTHESIS_NOT_TRIGGERED` (`kv_max = 11.36%–11.58%`, `preemption_delta = 0.0`). |
| **Run B — High-Pressure KV Test** | `l4_live_run_b_high_pressure_20270102T094651Z` | `--gpu-memory-utilization 0.25`, `--max-num-seqs 128`, `c=64, P=2048, O=512`, 3 reps → `kv_max = 97.83%–99.02%`, `preemption_delta = 0.0`. Across 3/3 reps: `KV_CACHE_PRESSURE` & `QUEUEING_AND_SCHEDULING_SATURATION` `DETECTED`; `Rule A` `NO_SIGNIFICANT_BOTTLENECK_DETECTED`; `GPU_COMPUTE_SATURATION` & `Rule C` & `CAPACITY_RELATED_SCHEDULER_QUEUING` `INSUFFICIENT_EVIDENCE`. |
| **Run F — Sequential Single-Dimension Experiment** | `l4_live_run_f_20270102T103343Z` | `REAL_GPU_SEQ_20270102T103420Z_b2cc97` (`ace5e24d-...`), outcome `34fac0ea-...` in isolated `l4_run_f.db`. `gpu-memory-utilization 0.25 → 0.50`, `6/6` counterbalanced trials, paired `aipi_eval_v1` quality gate `VERIFIED`/`QUALITY_PASS` (`task_accuracy = 0.7333`, Δ `0.0`). Final decision: **`INCONCLUSIVE`** (overlapping 95% Welch t-CIs; streaming TTFT/TPOT/E2E latency `UNAVAILABLE` in Run F comparison). |

#### Bugs Discovered & Resolved During 2027-01-02 L4 Runs
1. **`vllm==0.7.3` + `transformers 5.x` incompatibility:** `uv` resolved `transformers==5.27.1` (removed `all_special_tokens_extended`). Pinning `transformers>=4.45.0,<4.50.0` in Colab fixed vLLM startup. *(Not yet pinned in repo `deployment/gpu/requirements-gpu.txt`.)*
2. **`ncu --csv` preamble lines:** Real `ncu --csv` emits `==PROF==` and stdout lines before CSV header. Fixed `parse_ncu_dram_bandwidth_csv()` in local `scripts/capture_real_gpu.py` to seek forward to the first line containing `_REQUIRED_NCU_CSV_COLUMNS` (`14 passed` in `test_l4_validation_readiness.py`; `5/5` raw Drive CSV rows parsed).
3. **Run E false positives:** Older Drive backup falsely flagged `RULE_GPU_COMPUTE_SATURATION` and `RULE_DECODE_VS_PREFILL`; verified `0` false positives on local hardened `diagnostics.py`.

---

### 2027-01-02 — Colab L4 L5/L6 Experiments (`colab_l4_l5_l6_20270102T115635Z`, Uncommitted Docs)

- **Drive folder:** `/content/drive/MyDrive/AIPI/validation_runs/colab_l4_l5_l6_20270102T115635Z/` (`G:\My Drive\AIPI\validation_runs\colab_l4_l5_l6_20270102T115635Z\`).
- **Experiment 1 — Run C `ncu-parse` (`run_c_ncu.csv`):** **`5/5` `MEASURED` samples parsed** (`238.594`, `244.185`, `241.698`, `243.274`, `241.955 GB/s`, `unit=GB/s`). Saved to `run_c_parsed.json`.
- **Experiment 2 — L4 (`SM 8.9`, `ncu 2025.3.1.0`) Compute & Tensor Core Counter Discovery:** **`56` matching metrics verified** in `l4_ncu_compute_metrics.txt`, including non-deprecated `_v2` Tensor Core counters (`sm__pipe_tensor_cycles_active_v2`, `sm__pipe_tensor_op_hmma_cycles_active_v2`, `sm__inst_executed_pipe_tensor_v2`, `sm__inst_executed_pipe_tensor_op_hmma_v2`), FMA cycle counters (`sm__pipe_fma{,heavy,lite}_cycles_active`), and SASS FP thread-instruction counters (`smsp__sass_thread_inst_executed_op_{dfma,fadd,ffma,fmul}_pred_on`).
- **Experiment 3 — Run B Tightened KV-Pressure Attempt (`--gpu-memory-utilization 0.18 --swap-space 0 --max-num-seqs 64`, `c=64, P=2048, O=512`, BF16):**
  - Saved validated trace archive: `l4_run_b_preempt_pos.json` (cleanly shut down vLLM PID `4814` after capture).
  - Observed: **`kv_max = 0.9900306748466258` (`99.00%`)**, **`preemption_delta = 0.0`**. Confirms vLLM `0.7.3` on `Qwen2.5-1.5B-Instruct` continues throttling admission at `99%` KV rather than evicting running sequences under this config. Rule A positive preemption path (`preemption_delta > 0`) remains open for a higher KV-per-token model or larger load.

### 2027-01-02 — Colab L4 P3/P4/P5 Verified on Linux Python `3.12.3` (`ed61454`, Uncommitted Docs)

- **Drive folder:** `/content/drive/MyDrive/AIPI/validation_runs/colab_l4_p4_p5_20270102T115042Z/` (`G:\My Drive\AIPI\validation_runs\colab_l4_p4_p5_20270102T115042Z\`).
- **Environment:** Linux, **Python `3.12.3`**, `pytest 8.4.2`, **`vllm==0.7.3`** (`/content/aipi-gpu312/lib/python3.12/site-packages/vllm/__init__.py`). Created with `uv venv --python 3.12 --seed` because Colab's default `python3` is `3.13` and lacks `ensurepip`.
- **Ruff (`backend scripts validation_agent`):** `All checks passed!`; **`135 files already formatted`**.
- **Backend pytest (Python `3.12.3`):** **`141 passed, 4 skipped in 44.18s`** (`0` failed; 4 skips are local-DB-only tests referencing `backend/ai_perf_intel.db`, which is not committed to Git).
- **`validation_agent` pytest (Python `3.12.3`):** **`106 passed in 2.19s`** (`0` failed, `0` skipped).
- **Real L4 Run E regression (`eval-run-e` on `l4_run_e_negative_control.json`, `sqlite:///:memory:`):** `overall_status: NEGATIVE_CONTROL_PARTIAL_EVIDENCE` (exit code `1` expected). Across **3/3** repetitions: **`detected_count: 0`**, `invalid_count: 0`, `missing_rules: []`, `healthy_count: 6`, `insufficient_count: 3` (`RULE_CAPACITY_RELATED_SCHEDULER_QUEUING`, `RULE_C_MEMORY_BANDWIDTH_BOUND_DECODE`, `RULE_GPU_COMPUTE_SATURATION`).
- **Stage 0A (`vllm==0.7.3` read-only source inspection):** Saved to `stage_0a_vllm_073_inspection.txt`. Confirmed:
  - `engine/metrics.py`: `vllm:num_preemptions_total` (`counter`), `vllm:request_queue_time_seconds` (`histogram`), `vllm:time_in_queue_requests` (`histogram`).
  - `v1/metrics/loggers.py`: V1 engine observes `vllm:request_queue_time_seconds` from `iteration_stats.queue_times_iter`.
  - `sequence.py:810`: `self.metrics.time_in_queue = time - self.metrics.arrival_time`.
  - `core/scheduler.py`: tracks `self.num_cumulative_preemption` and `RECOMPUTE`/`SWAP` preemption modes.
- **Note:** Read-only hash comparison confirmed `15/19` key files differ on the old Drive backup `working_project_from_backup` (preserved untouched as historical snapshot).

### 2027-01-02 — Run F Streaming Investigation & Recomputed L4 Outcome (`REGRESSED`, Uncommitted)

- **Root cause verified directly against `G:\My Drive\AIPI\validation_runs\l4_live_run_f_20270102T103343Z\l4_run_f.db` (`?mode=ro`):**
  - Contrary to the earlier note in `COLAB_L4_LIVE_VALIDATION_SUMMARY.md`, **client-side streaming TTFT/TPOT/E2E capture WAS already active** inside `scripts/run_real_gpu_optimization_experiment.py` (`VLLMAdapter._execute_single_request()` sends `"stream": True, "stream_options": {"include_usage": True}`).
  - All 6 trials in `l4_run_f.db` already contain `MEASURED` rows for `ttft_ms.*`, `tpot_ms.*`, `e2e_latency_ms.*`, and `gpu_vram_used_bytes` (`340` samples).
  - Those 7 metrics appeared `UNAVAILABLE` in Run F's saved `experiment_comparisons` row solely because the Google Drive backup ran an **older pre-Prompt-`07.9` `comparison.py`**.
- **Read-only recomputation with current `comparison.py` (`9f4f205`):**
  - Saved reproducibly to `data/validation_runs_l4_20270102/l4_live_run_f_20270102T103343Z/run_f_recomputed_comparison_current_code.json`.
  - Overall `performance_summary` changed from `INCONCLUSIVE` → **`REGRESSED`** (`12/13` metrics `MEASURED`; only `achieved_dram_bandwidth_gbps` `UNAVAILABLE`).
  - **`tpot_ms`:** `67.17` → `78.84 ms` (`+11.68 ms`, `+17.39%`, diff 95% CI `[+6.01, +17.35] ms`, `ci_overlaps: false`, **`regressed`** — every candidate trial slower than every baseline trial).
  - **`vram_used_mib`:** `6,160.88` → `11,760.88 MiB` (`+5,600.00 MiB`, `+90.90%`, `ci_overlaps: false`, **`regressed`**).
  - `ttft_ms` (`3,312.00` → `2,998.03 ms`, `-9.48%`), `requests_per_sec` (`+3.30%`), `output_tokens_per_sec` (`+1.85%`), and `e2e_latency_*` remained `inconclusive` (overlapping 95% CIs).
- **Regression test added:** `test_vllm_executor_streams_latency_metrics_into_comparison` in `backend/tests/test_real_gpu_opt_script.py` (uses `httpx.MockTransport` SSE streaming to prove `_make_vllm_executor()` → `BenchmarkRunner` → `compare_benchmark_runs()` populates all 6 latency metrics + throughput + error rate as `MEASURED`).
- **Updated docs:** `docs/COLAB_L4_LIVE_VALIDATION_SUMMARY.md`, `docs/REAL_GPU_OPTIMIZATION_VALIDATION_REPORT.md`, `docs/LIMITATIONS.md`, plus root protocol docs.

### 2027-01-02 — P2 `transformers` Pin & Stale Documentation Reconciliation

- **P2 (`deployment/gpu/requirements-gpu.txt`):** Pinned `transformers>=4.45.0,<4.50.0` for `vllm==0.7.3` to prevent `transformers 5.x` from removing `all_special_tokens_extended` and crashing startup (observed in `2027-01-02` Colab L4 runs).
- **Reconciled stale docs** (preserving historical T4 / Step 7 records transparently):
  - `docs/IMPLEMENTATION_PLAN.md` — updated all phases through `7c4aa0b`, `6f159f3`, Stage 1/2A, and `2027-01-02` L4 live runs.
  - `docs/LIMITATIONS.md` — added Section 5 summarizing resolved vs. still-open items post-`2027-01-02` L4 runs.
  - `docs/REAL_GPU_OPTIMIZATION_VALIDATION_REPORT.md` — added Section 8 Run F addendum (`REAL_GPU_SEQ_20270102T103420Z_b2cc97`, `INCONCLUSIVE`, `QUALITY_PASS`).
- **Verified `backend/tests/test_gpu_deployment_helpers.py`:** see exact run output in `AGENT_ACTIVITY.md`.

### 2027-01-02 — P0 Clean Full-Suite Verification & Ruff Cleanup (Windows Python `3.13.3`, Uncommitted)

- **Backend full pytest suite:** `backend\.venv\Scripts\python.exe -m pytest backend/tests -ra` → **`144 passed, 1 warning in 29.87s`** (`26` modules; single `StarletteDeprecationWarning` for `httpx` vs `httpx2`).
- **`validation_agent` full pytest suite:** `backend\.venv\Scripts\python.exe -m pytest validation_agent/tests -ra` → **`106 passed in 6.63s`** (`16` modules).
- **Ruff check / format findings & fix:**
  - `validation_agent/`: `All checks passed!`; `46 files already formatted`.
  - `backend/` + `scripts/`: initial check found `3` lint notices (`1 I001`, `2 ISC004`) and formatting drift solely inside `scripts/capture_real_gpu.py` (`88` other files already formatted).
  - Fixed the `2 ISC004` implicit string concatenations (parenthesized), sorted imports (`ruff check --select I --fix`), and formatted (`ruff format`).
  - Re-verified: `ruff check backend scripts` → **`All checks passed!`**, `ruff format --check backend scripts` → **`89 files already formatted`**.
  - Re-ran tests touching `scripts/capture_real_gpu.py` (`test_l4_validation_readiness.py`, `test_trace_capture_and_import.py`) → **`19 passed, 1 warning in 1.19s`**.
- **Working tree state (uncommitted):** `scripts/capture_real_gpu.py` + updated root protocol docs. *(Note: local venv is Python `3.13.3`; Colab Python `3.12.3` verification remains pending under **P4**.)*

### 2027-01-02 — Documentation Protocol Established

- Created mandatory persistent project documentation in repository root:
  - `PROJECT_PROGRESS.md` (this file)
  - `CURRENT_STATE.md`
  - `DECISIONS.md`
  - `NEXT_STEPS.md`
  - `AGENT_ACTIVITY.md`
- Verified Git state, file tree, `backend/ai_perf_intel.db` (strictly read-only `?mode=ro`), `backend/pyproject.toml`, `deployment/gpu/requirements-gpu.txt`, `frontend/package.json`, local venv versions, and existing reports before recording entries.
- No application code, tests, dependencies, migrations, database records, or Git commits were modified.
