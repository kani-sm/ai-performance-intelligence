# Test Strategy

AI Performance Intelligence separates fast deterministic CPU tests from real-GPU hardware validation so every subsystem boundary and honesty invariant is enforced continuously without fabricating GPU evidence.

## Test Layers

| Layer | Location | Tool | What It Verifies |
| --- | --- | --- | --- |
| Architecture boundaries | `backend/tests/test_architecture_boundaries.py` | Pytest + AST | `intelligence` and `experimentation` never import `measurement`; `data`/`core` stay framework-independent |
| Schema, ORM, migrations | `test_models.py`, `test_schemas.py`, `test_migrations.py`, `test_finding_enrichment_persistence.py`, `test_database_config.py` | Pytest + Alembic | Check constraints, provenance honesty, secret rejection, CWD-independent SQLite path, upgrade/downgrade reversibility |
| Measurement Engine | `test_measurement_*.py`, `test_benchmark_runner.py`, `test_statistics.py`, `test_colab_importer.py`, `test_trace_capture_and_import.py` | Pytest | Adapters, Prometheus parsing, NVML/DCGM semantics, co-location refusal, open/closed-loop pacing, BLOCK/DROP, stats, atomic idempotent import |
| Intelligence Engine | `test_roofline.py`, `test_intelligence_queuing.py`, `test_intelligence_rules_and_validation.py`, `test_intelligence_diagnostics.py` | Pytest | Hand-calculated roofline bounds, Rules A/B/C, compute saturation, KV-cache pressure, decode/prefill, CPU bottleneck, reliability checks, disjoint splits |
| Experimentation & Safety | `test_optimization_workflow.py`, `test_real_gpu_opt_script.py`, `test_sequential_real_gpu_opt.py`, `test_gpu_deployment_helpers.py` | Pytest | Capability registry (FP8/BF16/prefix-cache/version guards), Export Mode, runtime context separation, process-tree shutdown, PID reuse & races, quality gates |
| REST API | `test_health_api.py`, `test_readiness_api.py`, `test_catalog_api.py`, `test_optimization_workflow.py` | FastAPI `TestClient` | Liveness vs readiness (`200`/`503`), pagination, filtering, `404` handling, read-only diagnostics/roofline, end-to-end outcomes API |
| Frontend UI | `frontend/src/App.test.tsx` | Vitest + Testing Library | Four-page navigation, empty/error states, provenance badges, `UNAVAILABLE` roofline, NVML labeling, `QUALITY_REJECTED` rendering |
| Visual QA | Live browser against `:5173` → `:8000` | Browser automation | Desktop (`1440×900`) and mobile (`390×844`) overflow, chart rendering, clipping, API/console health |
| Real-GPU Validation | `scripts/capture_real_gpu.py`, `scripts/run_real_gpu_optimization_experiment.py` | Manual Linux CUDA host | Physical NVML discovery, live vLLM execution, quality probes (status documented in `REAL_GPU_VALIDATION_REPORT.md` & `REAL_GPU_OPTIMIZATION_VALIDATION_REPORT.md`) |

## Provenance Honesty in Tests

- Unit tests use deterministic `SIMULATED` fixtures or isolated temporary SQLite databases — they never modify `backend/ai_perf_intel.db`.
- Read-only checks against `backend/ai_perf_intel.db` open SQLite with `mode=ro&uri=true`.
- Synthetic tests are **never** reported as real-GPU hardware validation.

## Running Verification

```powershell
# Backend lint, format check, and full test suite
Set-Location backend
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\python.exe -m pytest tests -v

# Frontend typecheck, unit tests, and production build
Set-Location frontend
npm run typecheck
npm test
npm run build
```
