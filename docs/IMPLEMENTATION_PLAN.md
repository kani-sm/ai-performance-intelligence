# Implementation Plan

Staged roadmap following the permanent workflow in `AGENTS.md`. Each stage requires tests, actual output inspection, diff review, and a scoped commit.

| Step | Stage | Status | Key Deliverables |
| --- | --- | --- | --- |
| 0 | Permanent engineering rules | Done (`852a29b`) | `AGENTS.md`, `CONTRIBUTING.md` |
| 1 | Architecture & monorepo foundation | Done (`ca29618`, `7fbe73f`) | `docs/*.md`, FastAPI + SQLAlchemy + Alembic + SQLite backend, deterministic DB path, `GET /api/v1/health` & `/api/v1/ready`, React shell, Pytest + Vitest + Ruff |
| 2 | Measurement Engine (adapters, discovery, telemetry) | Done (`c97101a`) | `SyntheticAdapter` (`SIMULATED`), `OpenAICompatibleAdapter` (streaming SSE + usage-only tokens), `VLLMAdapter` (`/version` + raw-first `/metrics`), Prometheus parser, `ModelSpec` & `HardwareProfile` discovery, explicit co-location verifier, `TelemetrySampler`, `MetricAvailabilityReport` |
| 3 | Benchmark runner, arrival rates & statistics | Done (`c947d53`) | Closed-loop & open-loop (`FIXED`/`POISSON`) `BenchmarkRunner`, `BLOCK`/`DROP` overload policies, `QUEUED` status migration (`0002_add_queued_benchmark_status`), descriptive statistics + 95% CI, repetition protocol (≥3 independent runs) |
| 3.5 | GPU setup scripts & trace capture tooling | Done (`8551399`, `1f328ca`, `8a1c134`) | `deployment/gpu/` scripts (`requirements-gpu.txt` pinned to `vllm==0.7.3` + `transformers>=4.45.0,<4.50.0`), `scripts/capture_real_gpu.py` (process-tree co-location, `ncu --csv` parser w/ preamble skipping, Run E evaluator) |
| 4 / 4.1 / 4.2 | Intelligence Engine, Roofline & experiment integration | Done (`be514ee`, `54d4245`, `8741153`) | Migrations `0003` & `0004`, idempotent Colab importer (`7` T4 runs, `61,486` samples, `7` findings), catalog APIs, analytical roofline, 9 diagnostic rules, `docs/INTELLIGENCE_ENGINE_VALIDATION_REPORT.md` |
| 5 / 5.1 / 5.2 | Experimentation Engine, export mode & sequential single-GPU runner | Done (`c28db75`..`85be3da`, `e092641`, `6f159f3`) | Migration `0005` (`11` app tables), capability registry, recommendations, export mode, `aipi_eval_v1` quality gate, sequential single-GPU runner (`start_new_session=True`, `psutil` tree shutdown, isolated DB, startup log capture/redaction) |
| 6 | Four-page dark-first dashboard | Done (`b99404f`) | Live API-backed Overview, Benchmarks, Profiler, and Experiments views with provenance badges and honest empty states |
| 7 | Independent engineering audit & showcase release | Done (`9452604`) | `docs/INDEPENDENT_AUDIT_REPORT.md`, `docs/LIMITATIONS.md`, `docs/TEST_STRATEGY.md`, updated `README.md` |
| 7.5–7.11 / Stage 1 / Stage 2A | Pre-GPU safety, histogram hardening & NCU importer | Done locally & committed (`4c73dd4`, `4f64808`, `8a1c134`); Colab Py `3.12.3` sync pending | Measured-only acceptance, unknown-provenance fail-closed, alias conflict checks, SQLite driver URL guard, Run E false-positive fixes, fail-closed histogram windowing, strict `ncu_importer.py` + `Rule C` unit/aggregate guard |
| Validation Agent | Read-only autonomous validation agent (Stages 1–6) | Done (`7c4aa0b`) | `validation_agent/` (9-stage DAG, `WriteFence`, `CommandAllowlist`, SHA-256 integrity verifier, `FailureInvestigator`, `106` self-tests passing) |
| L4 Live Validation | Real Google Colab NVIDIA L4 validation | **Partial** (`cccaf53`, `6188b7b`) | Compact reports archived under `data/validation_runs_l4_20270102/` + `SHA256_MANIFEST.json`. Run E (`NEGATIVE_CONTROL_PARTIAL_EVIDENCE`), Run C (`238.59–244.19 GB/s` GEMV), Run B high-pressure (`kv_max = 97.83%–99.02%`, `preemption_delta = 0.0`), and Run F (`INCONCLUSIVE`, `QUALITY_PASS`) completed on Drive. **Pending:** Stage 0A `vllm==0.7.3` source inspection, positive preemption trace, FLOP/s compute counters, streaming latency Run F with more reps, Colab Py `3.12.3` re-check of Stage 1/2A. |

> See [CURRENT_STATE.md](../CURRENT_STATE.md), [PROJECT_PROGRESS.md](../PROJECT_PROGRESS.md), and [NEXT_STEPS.md](../NEXT_STEPS.md) for the live authoritative status snapshot and prioritized backlog.

## Verification Policy

- No stage claims test success without executing commands and inspecting output.
- No stage claims real-GPU validation unless run on physical NVIDIA hardware.
- Zero fabricated benchmark values in source code, fixtures shown as real data, or UI views.
