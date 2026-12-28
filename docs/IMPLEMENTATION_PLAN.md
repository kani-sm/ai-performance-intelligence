# Implementation Plan

Staged roadmap following the permanent workflow in `AGENTS.md`. Each stage requires tests, actual output inspection, diff review, and a scoped commit.

| Step | Stage | Status | Key Deliverables |
| --- | --- | --- | --- |
| 0 | Permanent engineering rules | Done | `AGENTS.md`, `CONTRIBUTING.md` |
| 1 | Architecture & monorepo foundation | Done | `docs/*.md`, FastAPI + SQLAlchemy + Alembic + SQLite backend, initial 7 models + migration, `GET /api/v1/health` & `/api/v1/ready`, dark-first React shell (4 routes), Pytest + Vitest + Ruff |
| 2 | Measurement Engine (adapters, discovery, telemetry) | Done (unit-tested; real GPU unverified) | `SyntheticAdapter` (`SIMULATED`), `OpenAICompatibleAdapter` (streaming SSE + usage-only tokens), `VLLMAdapter` (`/version` + raw-first `/metrics`), Prometheus parser, `ModelSpec` & `HardwareProfile` discovery, explicit co-location verifier, `TelemetrySampler` (500 ms default), `MetricAvailabilityReport` |
| 3 | vLLM & OpenAI-compatible measurement adapters | Planned | Version capture, raw `/metrics` snapshot storage, prefix-cache control, credential-safe launch command handling, explicit co-location checks |
| 4 | Intelligence Engine & roofline modeling | Planned | Roofline estimates (`ESTIMATED`), hardware ceilings (`THEORETICAL`), bottleneck rules citing `MetricSample` IDs, `INSUFFICIENT_EVIDENCE` / `NO_SIGNIFICANT_BOTTLENECK_DETECTED` |
| 5 | Experimentation Engine (export mode) | Planned | Flag allowlists, hardware compatibility checks, launch command + `flag_diff_json` export, ≥3 independent repetition statistics, quality-gated outcomes |
| 6 | Dashboard views & reporting | Planned | Live API-backed Overview, Benchmarks, Profiler, and Experiments views with provenance badges and honest empty states |
| 7 | Real Linux NVIDIA GPU validation | Planned | End-to-end verification on physical CUDA + vLLM host (recorded explicitly as unverified until executed on real hardware) |

## Verification Policy

- No stage claims test success without executing commands and inspecting output.
- No stage claims real-GPU validation unless run on physical NVIDIA hardware.
- Zero fabricated benchmark values in source code, fixtures shown as real data, or UI views.
