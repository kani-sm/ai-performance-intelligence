# Independent Engineering Audit Report (Prompt 07)

**Audit Verdict:** `ENGINEERING FOUNDATION VERIFIED — FULL LIVE REAL-GPU CANDIDATE VALIDATION PENDING`

> [!IMPORTANT]
> This audit reports exact observed state without exaggeration. All automated CPU, API, migration, frontend, security, and browser visual checks pass. **Real-GPU validation criteria requiring a live candidate vLLM-flag experiment with paired real model quality evaluation (`Run F`, `Run E`, positive preemption `Run B`, achieved DRAM bandwidth `Run C`) remain `INCOMPLETE / PENDING`** because this workstation has no NVIDIA GPU and no rented Linux GPU host is currently attached.

---

## 1. Subsystem-by-Subsystem Audit Results

| Section | Area | Status | Verified Findings |
| --- | --- | --- | --- |
| 1 | Architecture boundaries | **PASS** | AST tests verify `intelligence` and `experimentation` never import `measurement`; `data` and `core` stay framework-independent. |
| 2 | Data integrity (`backend/ai_perf_intel.db`) | **PASS** | `alembic = 0005_experimentation_and_quality`; `integrity_check = ok`; `7` runs, `61,486` samples (`61,472 MEASURED`, `14 UNAVAILABLE`), `7` findings; `0` null units/sources/timestamps/provenance, `0` bad `UNAVAILABLE`/value pairs, `0` broken FKs. |
| 3 | Measurement correctness | **PASS** | Monotonic timing, usage-payload token extraction, raw Prometheus `/metrics` preservation, explicit `localhost` co-location refusal, open/closed-loop `BLOCK`/`DROP`, NVML vs. DCGM vs. achieved DRAM BW separation. |
| 4 | Roofline audit | **PASS** | Hand-calculated tests verified decimal SI bounds, ridge point, prefill/decode intensity, precision check, `peak_memory_bandwidth_gbps` naming, and strict `UNAVAILABLE` return when specs are missing. NVML utilization is rejected as achieved BW. |
| 5 | Diagnostic audit | **PASS (code) / PARTIAL (real HW)** | All 9 rules in `run_diagnostic_suite()` require corroborating evidence, preserve provenance, handle non-finite/negative counters, and return `INSUFFICIENT_EVIDENCE` when incomplete. Real Colab Tesla T4 split (`n=2` cal / `n=5` held-out) validates negative no-preemption & server-side waiting only; positive preemption, client open-loop, Rule C, `Run E`, and `CPU_HOST_BOTTLENECK` remain unverified on real hardware. |
| 6 | Optimization & safety audit | **PASS (code) / PENDING (real HW)** | Recommendations require real `DETECTED` finding IDs and emit `"Unknown — requires experiment"`. Capability registry blocks FP8 on SM < `8.9`, BF16 on SM < `8.0`, and redundant `--enable-prefix-caching` on vLLM >= `0.8.0`. Export Mode never restarts external servers. Runtime context stays separate from historical DB records. Quality gates block `QUALITY_REJECTED` / `QUALITY_UNVERIFIED`. Zero completed real-GPU candidate outcomes exist yet. |
| 7 | End-to-end workflow | **PARTIAL** | Steps 1–22 verified against isolated temporary DBs (`test_optimization_workflow.py`) and steps 1–9 + 21–22 verified read-only against real Colab Tesla T4 DB via API and live dashboard. Live steps 14–19 require a rented Linux NVIDIA GPU host. |
| 8 | Failure testing | **PASS** | Covered across Pytest for missing GPU/NVML/DCGM, non-co-located remote host, invalid SHA-256, secret rejection, atomic rollback, startup failure, health timeout, surviving descendant, PID-reuse `create_time` mismatch, `NoSuchProcess`/`AccessDenied` races, config mismatch, benchmark/quality failure, and `QUALITY_REJECTED`. |
| 9 | Security audit | **PASS** | Regex scan confirmed zero hardcoded API keys/tokens, zero `shell=True`, zero `eval()`/`exec()` in `backend/app/`, `scripts/`, and `deployment/gpu/`. CORS restricted to localhost Vite origins (`allow_credentials=False`). `load_quality_dataset()` guards against path traversal. Launch commands validated via `validate_launch_command_no_secrets` and built with `shlex.join`. |

---

## 2. Exact Verification Results (Executed 2026-12-29)

- **Backend tests (`pytest tests -v`):** `107 passed, 1 warning in 26.54s` (`PYTEST_EXIT=0`; single `StarletteDeprecationWarning` for `httpx` vs `httpx2` in `TestClient`).
- **Backend lint (`ruff check .`):** `All checks passed!` (`RUFF_CHECK_EXIT=0`).
- **Backend format (`ruff format --check .`):** fixed 1 indentation line in `backend/tests/test_sequential_real_gpu_opt.py:538` → `84 files already formatted` (exit `0`).
- **Frontend typecheck (`tsc --noEmit`):** `TSC_EXIT=0`.
- **Frontend unit tests (`vitest run`):** `3 passed (3)` in `6.55s` (`VITEST_EXIT=0`).
- **Frontend production build (`npm run build`):** `BUILD_EXIT=0` (`dist/assets/index-B4h-emdg.js`, `691.65 kB`, built in `7.01s`).
- **Live Browser Visual QA (`1440×900` & `390×844`):** verified all 4 pages against live FastAPI on `:8000` with `0` console errors, `0` failed requests (`HTTP >= 400`), `0` horizontal overflow, and real Colab Tesla T4 data rendered accurately.

---

## 3. Issues Found & Fixed During Step 7 Audit

1. **Stale table count in `README.md`:** updated from `"all 7 application tables"` to `"all 11 application tables"` and expanded `README.md` into the complete portfolio guide.
2. **Missing required docs:** created `docs/LIMITATIONS.md`, `docs/TEST_STRATEGY.md`, and `docs/INDEPENDENT_AUDIT_REPORT.md`.
3. **Cross-reference clarity in `docs/REAL_GPU_VALIDATION_REPORT.md`:** clarified that Run A–F via `capture_real_gpu.py` are `NOT_RUN` while 7 separate Google Colab Tesla T4 runs are persisted in `backend/ai_perf_intel.db`.
4. **Minor formatting drift:** ran `ruff format` on `backend/tests/test_sequential_real_gpu_opt.py`.

---

## 4. Prompt 07 Acceptance Criteria Scorecard

| Criterion | Status | Notes |
| --- | --- | --- |
| End-to-end workflow is reproducible | **PASS** | Scripts + API + docs verified locally; live GPU steps documented for Linux CUDA host. |
| At least one real GPU benchmark exists | **PASS** | 7 real Google Colab Tesla T4 runs (`61,472 MEASURED` samples) persisted in `backend/ai_perf_intel.db`. |
| At least one evidence-supported diagnosis is validated | **PARTIAL** | `CAPACITY_RELATED_SCHEDULER_QUEUING` + Rules A (negative path) & B (server waiting path) validated on single-session Tesla T4 traces; cross-hardware/session validation pending. |
| At least one candidate experiment is completed | **PENDING (GPU REQUIRED)** | No single-dimension vLLM-flag candidate server run executed yet on physical GPU. |
| Quality evaluation is recorded | **PENDING (GPU REQUIRED)** | `aipi_eval_v1` deterministic suite & APIs verified via tests; zero real model quality eval rows in runtime DB yet. |
| Dashboard and CLI use actual backend data | **PASS** | Verified via live browser QA + `plan` CLI smoke tests; zero fake metrics. |
| All critical issues are fixed | **PASS** | Zero critical/high security or integrity defects found; doc & format drifts fixed. |
| Remaining limitations are documented | **PASS** | Recorded honestly in `docs/LIMITATIONS.md`, `README.md`, and this report. |
| Clean installation is verified | **PARTIAL** | Verified inside existing `backend/.venv` and `frontend/node_modules`; fresh clean-VM install not re-run in this audit pass. |
