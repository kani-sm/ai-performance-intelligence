# Implementation Plan

Staged roadmap following the permanent workflow in `AGENTS.md`. Each stage requires tests, actual output inspection, diff review, and a scoped commit.

| Step | Stage | Status | Key Deliverables |
| --- | --- | --- | --- |
| 0 | Permanent engineering rules | Done | `AGENTS.md`, `CONTRIBUTING.md` |
| 1 | Architecture & monorepo foundation | Done | `docs/*.md`, FastAPI + SQLAlchemy + Alembic + SQLite backend, initial 7 models + migration, `GET /api/v1/health` & `/api/v1/ready`, dark-first React shell (4 routes), Pytest + Vitest + Ruff |
| 2 | Measurement Engine (adapters, discovery, telemetry) | Done (unit-tested; real GPU unverified) | `SyntheticAdapter` (`SIMULATED`), `OpenAICompatibleAdapter` (streaming SSE + usage-only tokens), `VLLMAdapter` (`/version` + raw-first `/metrics`), Prometheus parser, `ModelSpec` & `HardwareProfile` discovery, explicit co-location verifier, `TelemetrySampler` (500 ms default), `MetricAvailabilityReport` |
| 3 | Benchmark runner, arrival rates & statistics | Done (unit-tested; real GPU unverified) | Closed-loop & open-loop (`FIXED`/`POISSON`) `BenchmarkRunner`, `BLOCK`/`DROP` overload policies, `QUEUED` status migration (`0002_add_queued_benchmark_status`), lifecycle/timeout/cancel, hand-verified descriptive statistics + 95% CI, repetition protocol (≥3 independent runs) |
| 4 | Experiment integration & first diagnostic | Done (Colab Tesla T4 traces imported; UI deferred) | Migration `0003_experiment_artifact_fields`, idempotent Colab importer (`artifacts/colab_experiments/`, 7 runs, 61,486 deduplicated samples, 10,644 `MEASURED` GPU samples, 14 `UNAVAILABLE` samples), read-only catalog APIs (`/benchmarks`, `/metrics`, `/findings`, `/experiments`, `/hardware`, `/models`), `CAPACITY_RELATED_SCHEDULER_QUEUING` diagnostic |
| 5 | Experimentation Engine (export mode) | Planned | Flag allowlists, hardware compatibility checks, launch command + `flag_diff_json` export, ≥3 independent repetition statistics, quality-gated outcomes |
| 6 | Dashboard views & reporting | Planned | Live API-backed Overview, Benchmarks, Profiler, and Experiments views with provenance badges and honest empty states |
| 7 | Real Linux NVIDIA GPU validation | Planned | End-to-end verification on physical CUDA + vLLM host (recorded explicitly as unverified until executed on real hardware) |

## Verification Policy

- No stage claims test success without executing commands and inspecting output.
- No stage claims real-GPU validation unless run on physical NVIDIA hardware.
- Zero fabricated benchmark values in source code, fixtures shown as real data, or UI views.
