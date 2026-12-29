# AI Performance Intelligence

> **Evidence-based AI inference performance engineering platform** — measure real vLLM workloads, track strict data provenance, model roofline bounds, diagnose bottlenecks from persisted observations, and validate hardware-compatible, quality-gated optimization experiments.

Read [AGENTS.md](./AGENTS.md) before modifying code or claiming validation outcomes.

---

## Problem Statement

LLM inference benchmarking tools frequently conflate distinct physical metrics (for example, reporting NVML memory-controller activity `%` as achieved DRAM bandwidth `GB/s`), infer eviction from VRAM allocation alone, mix synthetic and measured data, tune and evaluate diagnostic thresholds on the same trace, or accept faster quantized configs without checking output quality.

**AI Performance Intelligence (AIPI)** addresses these failure modes with strict subsystem boundaries, mandatory provenance tags on every observation and finding, read-only analytical diagnostics, hardware/version-aware compatibility validation, independent trial statistics, and mandatory output quality gates.

---

## Architecture

```mermaid
flowchart LR
    UI["Interface (FastAPI + React Dashboard + Scripts)"] --> EXP["Experimentation Engine"]
    UI --> INTEL["Intelligence Engine"]
    UI --> MEAS["Measurement Engine"]
    MEAS --> DB["Canonical Data Layer (SQLAlchemy 2 / Alembic / SQLite)"]
    INTEL --> DB
    EXP --> DB
```

- **Measurement Engine (`backend/app/measurement/`):** `SyntheticAdapter` (`SIMULATED`), `OpenAICompatibleAdapter`, `VLLMAdapter`, raw Prometheus `/metrics` preservation, NVML/DCGM discovery, explicit co-location verification (never trusts `localhost` alone), `TelemetrySampler`, `BenchmarkRunner` (closed-loop & open-loop `BLOCK`/`DROP`), descriptive statistics, and idempotent Colab artifact importer.
- **Intelligence Engine (`backend/app/intelligence/`):** Consumes **only** persisted normalized DB records (never imports `app.measurement`). Includes analytical roofline modeling (`peak_memory_bandwidth_gbps`, prefill/decode intensity), `CAPACITY_RELATED_SCHEDULER_QUEUING`, Rules A/B/C, extended rules (`GPU_COMPUTE_SATURATION`, `KV_CACHE_PRESSURE`, `DECODE_VS_PREFILL_BOTTLENECK`, `CPU_HOST_BOTTLENECK`, `INSUFFICIENT_OR_UNRELIABLE_EVIDENCE`), `run_diagnostic_suite()`, and disjoint calibration/held-out validation.
- **Experimentation Engine (`backend/app/experimentation/`):** Allowlisted vLLM capability registry (blocks native FP8 W8A8 & FP8 KV cache on SM < `8.9`, BF16 on SM < `8.0`, and redundant `--enable-prefix-caching` on vLLM >= `0.8.0`), finding-grounded recommendations (`"Unknown — requires experiment"`), Export Mode (`NOT_APPLIED_EXPORT_ONLY`, zero automatic restarts), runtime-context separation, independent trial-level statistical comparison, deterministic quality dataset (`aipi_eval_v1`, 15 items), configurable quality gates (`QUALITY_REJECTED` / `QUALITY_UNVERIFIED`), and outcome persistence.
- **Interface Layer:** FastAPI v1 REST API (`/api/v1/*`), reproducible GPU/optimization CLI scripts (`scripts/`), and dark-first React + TypeScript dashboard (`Overview`, `Benchmarks`, `Profiler`, `Experiments`).

### Data Provenance Contract

Every metric sample and diagnostic finding carries exactly one provenance tag: `MEASURED`, `SIMULATED`, `ESTIMATED`, `THEORETICAL`, or `UNAVAILABLE`.

---

## Tech Stack

- **Backend:** Python 3.11+, FastAPI, Pydantic v2, SQLAlchemy 2, Alembic, SQLite, Pytest, Ruff
- **Frontend:** React 18, TypeScript (strict), Vite 6, Tailwind CSS, TanStack Query v5, Recharts, Lucide, Vitest
- **GPU Tooling:** `nvidia-ml-py` (optional), `psutil` (optional), POSIX dedicated-session process-tree lifecycle management

---

## Quick Start (CPU-Only Development)

### 1. Backend Setup & Migrations

```powershell
python -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -e "backend[dev]"

Set-Location backend
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\alembic.exe current   # Expect: 0005_experimentation_and_quality (head)
```

- Default SQLite path resolves deterministically to `backend/ai_perf_intel.db` regardless of process CWD.
- Override via `AIPI_DATABASE_URL` (relative SQLite URLs resolve against `backend/`).
- Alembic is the single schema authority (`create_all()` is never called at startup).

### 2. Start Backend & Frontend

```powershell
# Backend (from backend/)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Frontend (from frontend/)
npm install
npm run dev   # http://127.0.0.1:5173 proxying /api -> http://127.0.0.1:8000
```

### 3. Health vs. Readiness

- **`GET /api/v1/health`** — Liveness and DB connectivity (`SELECT 1`). Returns `200` even if unmigrated.
- **`GET /api/v1/ready`** — Readiness check. Returns `200` (`status: "ready"`) only when DB connects, `alembic_version` exists, all **11** application tables exist, and schema matches the single Alembic head (`0005_experimentation_and_quality`). Returns `503` otherwise without exposing credentials or paths.

---

## Key API Endpoints (`/api/v1`)

- **System:** `GET /health`, `GET /ready`
- **Catalog & Diagnostics:** `GET /benchmarks`, `GET /benchmarks/{id}`, `GET /benchmarks/{id}/metrics`, `GET /benchmarks/{id}/findings`, `GET /benchmarks/{id}/diagnostics`, `GET /benchmarks/{id}/roofline`, `GET /experiments`, `GET /hardware`, `GET /models`
- **Optimization & Quality:** `POST /recommendations/generate`, `GET /recommendations`, `POST /config/validate`, `POST /experiments`, `GET /experiments/optimization`, `POST /experiments/optimization/{id}/export`, `POST /experiments/optimization/{id}/attach-candidate`, `POST /experiments/optimization/{id}/compare`, `POST /experiments/optimization/{id}/outcome`, `GET /quality/datasets/{id}`, `POST /quality/evaluations`, `GET /outcomes`

---

## CLI Examples

### CPU-Safe Runtime-Aware Experiment Plan

```bash
python scripts/run_real_gpu_optimization_experiment.py plan \
  --execution-mode sequential \
  --finding-id 83684785-a0dc-40b1-9333-72d280d809e4 \
  --baseline-config-json '{"dtype":"float16","max-num-seqs":128}' \
  --candidate-delta-json '{"max-num-seqs":64}' \
  --runtime-context-json '{"vllm_version":"0.10.2","gpu_model":"NVIDIA Tesla T4","compute_capability":"7.5","memory_capacity_gb":14.56,"gpu_count":1,"model_name":"Qwen/Qwen2.5-1.5B-Instruct"}' \
  --repetitions 3 --seed 42
```

### Real-GPU Remote Linux Host Setup

See [deployment/gpu/README.md](./deployment/gpu/README.md) for pinned setup (`setup.sh`, `verify_environment.sh`, `start_vllm.sh`, `stop_vllm.sh`), model fit checks, environment snapshots, and cost tracking.

### Sequential Single-GPU Experiment (Linux CUDA Host)

```bash
python scripts/run_real_gpu_optimization_experiment.py run \
  --execution-mode sequential \
  --baseline-url http://127.0.0.1:8000 \
  --baseline-launch-command "vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 127.0.0.1 --port 8000 --dtype float16 --max-num-seqs 128" \
  --candidate-launch-command "vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 127.0.0.1 --port 8000 --dtype float16 --max-num-seqs 64" \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --expected-diff-flag max-num-seqs \
  --repetitions 3 --seed 42 \
  --confirm-colocation --i-confirm-managed-lifecycle
```

---

## Real Benchmark Evidence Currently in Repository

The persisted runtime database (`backend/ai_perf_intel.db`) contains **7 real Google Colab runs** imported from `artifacts/colab_experiments/`:

- **Hardware:** `NVIDIA Tesla T4`, UUID `GPU-cfc63cec-e5d6-08dd-681c-20671a9be988`
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Reported vLLM version:** `0.34.0` (externally supplied session metadata)
- **Runs:** `RUN_B2_REPEAT_KV_PRESSURE_C80` (`P=3054, O=512, c=80`), `RUN_C_BASELINE_R2..R4` (`P=3055, O=512, c=80`), `RUN_C_CANDIDATE_R1, R5, R6` (`P=1024, O=512, c=80`)
- **Samples:** `61,486` (`61,472 MEASURED`, `14 UNAVAILABLE` for non-streaming client TTFT/TPOT)
- **Observed baseline output throughput (`RUN_C_BASELINE_R2..R4`):** `148.91`, `148.87`, `149.20 tokens/s` (`MEASURED`)
- **Observed short-prompt output throughput (`RUN_C_CANDIDATE_R6`, inspected via dashboard):** `536.16 tokens/s`, `P95 = 76.09 s` (`MEASURED`)
- **Persisted findings:** `7` `CAPACITY_RELATED_SCHEDULER_QUEUING` (`DETECTED`, `MEASURED`; `preemptions_total` delta = `0.0` on all 7 runs)
- **Completed vLLM-flag candidate optimization outcomes:** **0** (pending live Linux GPU host execution; see [LIMITATIONS.md](./docs/LIMITATIONS.md)).

> Note: No A100/H100 captures or fake screenshots are included. See [INDEPENDENT_AUDIT_REPORT.md](./docs/INDEPENDENT_AUDIT_REPORT.md) for full verification details.

---

## Verification

```powershell
Set-Location backend
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\python.exe -m pytest tests -v

Set-Location frontend
npm run typecheck
npm test
npm run build
```

---

## Documentation Index

- [ARCHITECTURE.md](./docs/ARCHITECTURE.md)
- [DATA_MODEL.md](./docs/DATA_MODEL.md)
- [MEASUREMENT_METHODOLOGY.md](./docs/MEASUREMENT_METHODOLOGY.md)
- [ROOFLINE_MODEL.md](./docs/ROOFLINE_MODEL.md)
- [DIAGNOSTIC_RULES.md](./docs/DIAGNOSTIC_RULES.md)
- [EXPERIMENT_DESIGN.md](./docs/EXPERIMENT_DESIGN.md)
- [QUALITY_EVALUATION.md](./docs/QUALITY_EVALUATION.md)
- [INTELLIGENCE_ENGINE_VALIDATION_REPORT.md](./docs/INTELLIGENCE_ENGINE_VALIDATION_REPORT.md)
- [REAL_GPU_VALIDATION_REPORT.md](./docs/REAL_GPU_VALIDATION_REPORT.md)
- [REAL_GPU_OPTIMIZATION_VALIDATION_REPORT.md](./docs/REAL_GPU_OPTIMIZATION_VALIDATION_REPORT.md)
- [LIMITATIONS.md](./docs/LIMITATIONS.md)
- [TEST_STRATEGY.md](./docs/TEST_STRATEGY.md)
- [INDEPENDENT_AUDIT_REPORT.md](./docs/INDEPENDENT_AUDIT_REPORT.md)
- [FUTURE_SAAS_ARCHITECTURE.md](./docs/FUTURE_SAAS_ARCHITECTURE.md)
- [IMPLEMENTATION_PLAN.md](./docs/IMPLEMENTATION_PLAN.md)

---

## Roadmap

1. Execute single-dimension sequential vLLM optimization (`max-num-seqs`, `gpu-memory-utilization`) with paired `aipi_eval_v1` real model quality evaluation on rented Linux NVIDIA GPU hardware.
2. Capture healthy negative-control (`Run E`), positive preemption (`Run B`), open-loop queueing (`Run D`), and profiler-counter achieved DRAM bandwidth (`Run C`) traces.
3. Add larger workload-representative quality evaluation suites beyond the 15-item regression probe.
4. Optional future commercial extensions documented in [FUTURE_SAAS_ARCHITECTURE.md](./docs/FUTURE_SAAS_ARCHITECTURE.md).
