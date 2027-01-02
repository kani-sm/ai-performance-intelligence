# AI Performance Intelligence — Current State Snapshot

**Snapshot Timestamp:** `2027-01-02T17:04+05:30`
**Repository:** `C:\ai-performance-intelligence` (`https://github.com/kani-sm/ai-performance-intelligence`)
**Branch / HEAD:** `master` @ `9f4f205` (synced with `origin/master`)
**Working Tree:** **CLEAN of code/test/doc edits** once the Run F recomputation & regression-test commit lands (temporary review zips, `git_diff.txt`, and `validation_agent_releases/` remain intentionally untracked).

---

## 1. Validation Level Definitions

| Level | Meaning |
| --- | --- |
| **L1 — CODE IMPLEMENTED** | Source code exists in the repository. |
| **L2 — UNIT TESTED** | Automated unit tests executed and passed. |
| **L3 — INTEGRATION TESTED** | Cross-component workflow tested together (e.g., isolated SQLite / API / UI). |
| **L4 — ENVIRONMENT VALIDATED** | Verified in target execution environment (Colab Linux Python `3.12.3`). |
| **L5 — REAL GPU VALIDATED** | Executed and verified on physical NVIDIA GPU hardware. |
| **L6 — EXPERIMENTALLY VERIFIED** | Claimed performance behavior or diagnostic conclusion supported by repeatable experimental evidence and quality checks. |

---

## 2. Subsystem Status Matrix

| Subsystem | Status | Max Verified Level | Evidence & Caveats |
| --- | --- | --- | --- |
| **Core / Data / Migrations** (`backend/app/core/`, `data/`, `alembic/`) | Complete | **L4** | Alembic head `0005_experimentation_and_quality` (`11` app tables). Verified read-only locally and `READY` in Colab Python `3.12.3` preflight. |
| **FastAPI Service & Catalog/Health/Optimization APIs** (`backend/app/api/`) | Complete | **L3** | Verified via Pytest and live local browser QA against T4 DB. |
| **Measurement Engine — Adapters & Runner** (`backend/app/measurement/`) | Complete | **L5** | `VLLMAdapter`, `OpenAICompatibleAdapter`, `TelemetrySampler`, `BenchmarkRunner`, and `colocation.py` exercised on Colab T4 (`vLLM 0.34.0`) and L4 (`vLLM 0.7.3`). |
| **Prometheus Histogram Parser** (`prometheus.py`) | Hardened (`4f64808`) | **L4** | Verified on Colab Linux Python `3.12.3` (`colab_l4_p4_p5_20270102T115042Z`: `141 passed, 4 skipped`, Ruff clean `135/135`). |
| **NCU DRAM Bandwidth Parser** (`scripts/capture_real_gpu.py`) | Hardened (`8a1c134`) | **L5** | Preamble-skip fix verified against raw L4 `run_c_ncu.csv` (`5/5` samples) and on Colab Python `3.12.3`. |
| **NCU Importer** (`backend/app/measurement/ncu_importer.py`) | Implemented (`8a1c134`) | **L4** | Verified on Colab Linux Python `3.12.3` (`test_ncu_importer.py` `6/6` passed). Multi-kernel aggregation intentionally disabled. |
| **Colab T4 Artifact Importer** (`colab_importer.py`) | Complete | **L3** | Imported 7 real T4 runs (`61,486` rows, idempotency verified, atomic rollback). |
| **Intelligence Engine — Roofline** (`roofline.py`) | Complete | **L2** | Hand-calculated tests pass. Returns `UNAVAILABLE` on historical T4 DB (missing ModelSpec & T4 peak specs). |
| **Intelligence Engine — 9 Diagnostic Rules** (`diagnostics.py`, `rules.py`, `scheduler_queuing.py`) | Hardened (`4f64808`, `8a1c134`) | **L5 (partial)** | L4 Run E: `0` false positives (`NEGATIVE_CONTROL_PARTIAL_EVIDENCE`). L4 Run B high-pressure: `KV_CACHE_PRESSURE` & `QUEUEING_AND_SCHEDULING_SATURATION` `DETECTED` 3/3 reps; `Rule A` negative path `NO_SIGNIFICANT_BOTTLENECK_DETECTED`; `Rule C` & `GPU_COMPUTE_SATURATION` & `CAPACITY_RELATED_SCHEDULER_QUEUING` `INSUFFICIENT_EVIDENCE`. Positive preemption (`preemption_delta > 0`), real achieved FLOP/s saturation, and Rule C end-to-end validation remain **unverified (not L6)**. |
| **Experimentation Engine & Quality Gate** (`backend/app/experimentation/`) | Hardened (`4c73dd4`) | **L6 (negative/regression)** *(recomputed)* | Original Drive Run F row said `INCONCLUSIVE` due to stale pre-`07.9` `comparison.py`; read-only recomputation with current `comparison.py` (`2027-01-02`) yields **`REGRESSED`** (`tpot_ms`: `+17.39%`, non-overlapping 95% CI; `vram_used_mib`: `+90.90%`; `QUALITY_PASS`). Saved in `run_f_recomputed_comparison_current_code.json`. |
| **Sequential Single-GPU Experiment Runner** (`scripts/run_real_gpu_optimization_experiment.py`) | Complete | **L5** | Executed cleanly on Colab L4 (`l4_live_run_f_20270102T103343Z`), including verified process-group shutdowns. **Confirmed `2027-01-02`:** client-side streaming TTFT/TPOT/E2E capture was already active (regression test added in `test_real_gpu_opt_script.py`). |
| **4-Page React Dashboard** (`frontend/src/`) | Complete | **L3** | `15` files under `frontend/src`. Built, unit-tested (`3 passed`), and browser-QA'd on 2026-12-29 against live T4 DB. Not re-tested in 2027-01-02 session. |
| **Validation Agent** (`validation_agent/`) | Committed (`7c4aa0b`) | **L4 / L5** | Verified on Colab Linux Python `3.12.3` (`106 passed in 2.19s`, Ruff clean `135/135`) and used in `2027-01-02` L4 runs. |
| **L4 (`SM 8.9`) NCU Compute Counter Discovery** (`ncu 2025.3.1.0`) | Verified (`2027-01-02`) | **L5** | `56` metrics confirmed (`colab_l4_l5_l6_20270102T115635Z/l4_ncu_compute_metrics.txt`), including non-deprecated `*_v2` Tensor Core counters and `smsp__sass_thread_inst_executed_op_*`. Achieved FLOP/s capture not yet implemented. |
| **Stage 0A (`vllm==0.7.3` queue-time source inspection)** | Done (`2027-01-02`) | **L4** | Verified in Colab Python `3.12.3` (`colab_l4_p4_p5_20270102T115042Z/stage_0a_vllm_073_inspection.txt`). |
| **Commercial / Multi-Tenant SaaS & Extra Adapters** | Intentionally deferred | **—** | Out of MVP scope per `AGENTS.md` (no auth, multi-tenancy, billing, remote agent, TGI, Ollama, SGLang). |

---

## 3. Working Tree Inventory (`2027-01-02`, post-`cccaf53`)

### Recent Scoped Commits on `master`
- `4c73dd4` — `Harden experimentation provenance, alias conflict checks, and measured-only acceptance` (`5` files, `+1,368 / -66`)
- `4f64808` — `Stage 1: Harden Prometheus histogram units, window checks, and Run E diagnostics` (`6` files, `+1,932 / -193`)
- `8a1c134` — `Stage 2A: Add strict NCU DRAM bandwidth importer, Rule C guard, and L4 capture tooling` (`6` files, `+3,487 / -14`)
- `cccaf53` — `Add L4 validation plan, gap analysis, and live Colab summary docs` (`3` files, `+469`)

### Remaining Intentionally Untracked Local Archives (Excluded From Git)
- `aipi-prompt-07-6-review.zip`, `aipi-prompt-07-9-review.zip`, `aipi-prompt-07-10-review.zip`, `aipi-prompt-07-11-review.zip`
- `git_diff.txt`, `validation_agent_releases/`

*(Also present in repo root: `aipi_source_bundle.zip`, `scripts.zip`, `project_checks.txt`, `project_structure.txt`.)*

---

## 4. Database & Migration Status (Verified Read-Only 2027-01-02)

- **File:** `C:\ai-performance-intelligence\backend\ai_perf_intel.db` (`42,692,608` bytes, last modified `2026-12-28 16:00:42`)
- **Integrity:** `PRAGMA integrity_check = ok`; `PRAGMA foreign_key_check = []`
- **Alembic Head:** `0005_experimentation_and_quality` (migrations `0001`–`0005`)
- **Exact Row Counts (`11` application tables + `alembic_version`):**
  - `alembic_version`: `1`
  - `model_specs`: `1` (`Qwen/Qwen2.5-1.5B-Instruct`, missing architecture dimensions & revisions)
  - `hardware_profiles`: `1` (`Tesla T4`, `GPU-cfc63cec-e5d6-08dd-681c-20671a9be988`, peak specs `NULL`)
  - `workloads`: `3`
  - `benchmark_runs`: `7` (all `COMPLETED`, externally reported `vLLM 0.34.0`)
  - `metric_samples`: `61,486` (`61,472 MEASURED`, `14 UNAVAILABLE`)
  - `bottleneck_findings`: `7` (`CAPACITY_RELATED_SCHEDULER_QUEUING`)
  - `experiment_comparisons`: `0`
  - `optimization_recommendations`: `0`
  - `optimization_experiments`: `0`
  - `quality_evaluations`: `0`
  - `optimization_outcomes`: `0`
- **L4 data note:** The `2027-01-02` Colab L4 runs were evaluated using isolated `sqlite:///:memory:` / `l4_run_f.db` databases on Google Drive and were **never** written into `backend/ai_perf_intel.db`.

---

## 5. Environments & Dependencies

### Local Windows Workstation (Verified Live 2027-01-02)
- **OS:** Windows (CPU-only; no physical NVIDIA GPU)
- **Backend venv:** `backend\.venv\Scripts\python.exe` → **Python `3.13.3`** *(see warning below)*
- **Root venv:** `.venv\Scripts\python.exe` → **Python `3.13.3`**
- **Tools:** `pytest 8.4.2`, `ruff 0.17.8`, Node.js `v26.15.1`, npm `11.21.3`
- **Key installed backend packages:** `fastapi==0.168.5`, `uvicorn==0.58.0`, `pydantic==2.14.4`, `pydantic-settings==2.16.4`, `SQLAlchemy==2.1.10`, `alembic==1.20.1`, `httpx==0.29.0`, `starlette==1.11.2`.
- **Not installed locally in `backend/.venv`:** `nvidia-ml-py`, `psutil` (GPU optional deps).
- **Frontend dependencies (`frontend/package.json`):** React `^18.3.1`, TypeScript `^5.7.2`, Vite `^6.0.5`, Tailwind `^3.4.17`, TanStack Query `^5.62.7`, Recharts `^2.15.0`, Lucide `^0.468.0`, Vitest `^2.1.8`.

> **Environment Constraint Alert:** Active project policy requires **Python `3.12`** for AIPI implementation and real-GPU validation. Both local Windows venvs are currently Python `3.13.3` (do **not** recreate or modify without explicit approval). Google Colab validation uses Python `3.12.3`.

### Target Google Colab GPU Environment (from `deployment/gpu/requirements-gpu.txt` & `docs/COLAB_L4_LIVE_VALIDATION_SUMMARY.md`)
- **Pinned repo GPU deps (`deployment/gpu/requirements-gpu.txt`):** `vllm==0.7.3`, `nvidia-ml-py==12.560.30`, `psutil==6.1.1`, `httpx==0.28.1`, `pydantic==2.10.6`.
- **Observed Colab L4 runtime (`2027-01-02`):** Linux, Python `3.12.3`, NVIDIA L4 (`SM 8.9`, ~22.5 GB VRAM usable), Driver `580.82.07`, PyTorch `2.5.1+cu124`, vLLM `0.7.3`, Nsight Compute & Systems `2025.3.1.0`, `transformers` pinned to `>=4.45.0,<4.50.0` in Colab to avoid `transformers==5.27.1` breaking `vllm==0.7.3`.

---

## 6. Known Limitations, Discrepancies & Unverified Items

1. **Drive vs. local source drift:** `docs/COLAB_L4_LIVE_VALIDATION_SUMMARY.md` notes the Google Drive backup (`235` files) still lacks local Stage 1, Stage 2A, and `ncu --csv` preamble-skip updates, and had `2` Ruff `I001` + `5` formatting issues.
2. **Stale docs reconciled (`2027-01-02`):** `docs/IMPLEMENTATION_PLAN.md`, `docs/LIMITATIONS.md`, and `docs/REAL_GPU_OPTIMIZATION_VALIDATION_REPORT.md` have been updated with `2027-01-02` L4 addendum notes while preserving historical T4 / Step 7 records. (`docs/INDEPENDENT_AUDIT_REPORT.md` remains an immutable point-in-time `2026-12-29` Step 7 snapshot.)
3. **Large raw L4 artifacts remain on Google Drive (SHA-256 verified):** `69` compact reports/CSVs/manifests (`239,183` bytes) are archived in `data/validation_runs_l4_20270102/`; the `23` large raw JSON/DB/log files (`195,539,392` bytes) on `G:\My Drive\AIPI\validation_runs\` are SHA-256-indexed in `data/validation_runs_l4_20270102/SHA256_MANIFEST.json` (`secret_scan_hits: 0`).
4. **Testing & verification status (updated `2027-01-02`, Windows Python `3.13.3`):**
   - Full `backend/tests` (`26` modules): **`144 passed, 1 warning in 29.87s`** (run immediately before the formatting/parenthesis-only Ruff fix in `scripts/capture_real_gpu.py`; the `2` affected test modules were re-run post-fix: **`19 passed, 1 warning in 1.19s`**).
   - Full `validation_agent/tests` (`16` modules): **`106 passed in 6.63s`**.
   - Ruff lint & format: `backend/` + `scripts/` **`89 files already formatted`**, `validation_agent/` **`46 files already formatted`**.
   - **Still pending:** Colab Python `3.12.3` re-verification (**P4**). (`transformers>=4.45.0,<4.50.0` pin added to `deployment/gpu/requirements-gpu.txt` under **P2**.)
5. **Scientific / experimental gaps:**
   - No real positive preemption trace (`preemption_delta > 0`) yet — Rule A positive path remains L2 only.
   - No validated real-GPU FLOP/s or Tensor Core throughput counters — `GPU_COMPUTE_SATURATION` remains `INSUFFICIENT_EVIDENCE`.
   - `Run F` (`gpu-memory-utilization 0.25 → 0.50`): original Drive row reported `INCONCLUSIVE` due to stale pre-`07.9` `comparison.py`; recomputed with current `comparison.py` (`2027-01-02`) it reports **`REGRESSED`** (`tpot_ms` `67.17 → 78.84 ms`, `+17.39%`, non-overlapping 95% CI; `vram_used_mib` `+90.90%`; `ttft_ms` `-9.48%` inconclusive). Sync current `comparison.py` to Drive/Colab (`P3`).
   - Welch unpaired t-test is used even for counterbalanced sequential blocks (paired/block-aware analysis not implemented).
