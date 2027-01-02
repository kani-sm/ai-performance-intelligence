# AI Performance Intelligence — Architectural & Technical Decisions

> **Rule:** Never overwrite historical decisions without preserving why they changed. Record trade-offs, rejected approaches, and rationale clearly.

---

## DEC-001 — Strict Unidirectional Engine Boundaries
- **Decision:** Separate `measurement/`, `intelligence/`, `experimentation/`, and API/CLI/UI layers. `intelligence/` and `experimentation/` must never import `measurement/` collectors or adapters (enforced via AST tests in `backend/tests/test_architecture_boundaries.py`).
- **Rationale:** Ensures diagnostic reasoning and statistical comparison are reproducible, independently testable, and consume only persisted normalized facts.

## DEC-002 — Five-Tag Provenance Taxonomy & Diagnostic Honesty
- **Decision:** Every metric and finding carries exactly one of `MEASURED`, `SIMULATED`, `ESTIMATED`, `THEORETICAL`, `UNAVAILABLE`.
- **Rationale:** Prevents substituting zeros/defaults for missing signals, presenting synthetic fixtures as real hardware, or treating theoretical spec limits as achieved performance.
- **Rejected alternative:** Implicit defaults or single "estimated" bucket.

## DEC-003 — Physical Separation of GPU Memory Metrics
- **Decision:** Keep six concepts strictly separate across schema, units, analytics, and UI: SM utilization (`%`), VRAM capacity (`MiB`/`GB`/`%`), NVML memory-controller activity (`%`), DCGM `DRAM_ACTIVE` (ratio/`%`), achieved DRAM bandwidth (`GB/s`), and theoretical peak memory bandwidth (`peak_memory_bandwidth_gbps`, **never** `peak_hbm_bandwidth_gbps`).
- **Rationale:** Supported NVIDIA GPUs include GDDR6 parts (T4, L4) alongside HBM parts (A100, H100), and NVML activity `%` is not throughput in `GB/s`.

## DEC-004 — Alembic as Sole Schema Authority & Deterministic SQLite Resolution
- **Decision:** Never run `Base.metadata.create_all()` on startup. Resolve default SQLite path relative to `backend/` (honoring `AIPI_DATABASE_URL`). Separate `GET /api/v1/health` (liveness + connectivity) from `GET /api/v1/ready` (table existence + Alembic revision).
- **Rationale:** Prevents silent creation of empty 0-byte DB files depending on process working directory and avoids schema drift.

## DEC-005 — Explicit Host Co-Location Verification & Process-Tree Discovery
- **Decision:** Require explicit `--confirm-colocation` plus GPU UUID and NVML PID matching; expand vLLM parent PIDs recursively via `psutil` (`discover_process_tree_pids`) because vLLM spawns worker child processes that actually hold GPU contexts (e.g., L4 PID `2807` → GPU worker PID `2866`).
- **Rejected alternative:** Treating `localhost` / `127.0.0.1` as proof of co-location (breaks under SSH tunnels/port forwards) or matching only the parent launcher PID.

## DEC-006 — Raw-First vLLM Prometheus Ingestion & Histogram Unit Corrections
- **Decision:** Inspect and persist raw vLLM `/metrics` names, labels, values, and timestamps before canonical mapping. In Stage 1, fix all 7 histogram families so `_sum` → `"seconds"`, `_count` → `"count"`, `_bucket` → `"count"`.
- **Rationale:** Prometheus metric names/labels vary across vLLM versions (e.g., `0.7.3` vs `0.34.0`), and incorrect units corrupt downstream window calculations.

## DEC-007 — Fail-Closed Histogram Window Aggregation (Stage 1)
- **Decision:** Replace `_histogram_mean_seconds()` with `compute_histogram_window_mean()` rejecting lifetime-average fallbacks (`c_delta <= 0`), unpaired timestamps, intermediate resets, incomplete bucket coverage, changing bucket boundaries, incompatible multi-series windows, overlapping/ambiguous label sets, and `_vllm_version` discontinuities.
- **Trade-off:** More `INSUFFICIENT_EVIDENCE` outcomes when scrapes are incomplete, preferred over silently fabricating skewed mean queue/latency numbers.

## DEC-008 — Activity Is Not Compute Saturation; Phase Dominance Is Not a Bottleneck (Run E Fixes)
- **Decision:** `RULE_GPU_COMPUTE_SATURATION` returns `INSUFFICIENT_EVIDENCE` when only SM `%`/power/throughput activity exist (no validated compute/FLOPs profiler counters). `RULE_DECODE_VS_PREFILL` returns `NO_SIGNIFICANT_BOTTLENECK_DETECTED` when decode dominates without actual bottleneck criteria.
- **Rationale:** Real Colab L4 Run E healthy baseline hit `92%–94%` SM util and `100%` NVML mem-ctrl activity without saturation; flagging it was a false positive.

## DEC-009 — Measured-Only Acceptance, Fail-Closed Provenance & Alias Conflict Rejection (Prompts 07.6–07.10)
- **Decision:** Only strictly `MEASURED` benchmark metrics and `MEASURED` quality evaluations can yield `OPTIMIZATION_ACCEPTED`. `_dominant_provenance()` fails closed on any unknown provenance mixed with `MEASURED`. Conflicting metric aliases beyond tolerance return unavailable/ambiguous instead of picking the first alias.
- **Statistical choice (current):** Retain unpaired Welch's t-test/95% CI even for counterbalanced sequential blocks; explicitly document `simultaneous_paired_trials: false` (paired/block-aware stats deferred out of Prompt 07.6 scope).

## DEC-010 — NCU Importer Disables Multi-Kernel Canonical Aggregation (Stage 2A)
- **Decision:** Persist individual kernel NCU samples under `dram_bandwidth_kernel_achieved_gbps` for auditability, enforce at most one canonical `dram_bandwidth_achieved_gbps` per benchmark, and disable multi-kernel canonical aggregation (`multi_kernel_aggregation_disabled_missing_execution_evidence`) until reliable execution-order, stream, and replay-pass evidence exists. Reject split-batch captures containing any `UNAVAILABLE` rows.
- **Rejected alternative:** Trusting caller-supplied `kernel_execution_model` or feeding unweighted kernel averages into Rule C.

## DEC-011 — `ncu --csv` Preamble Seeking (2027-01-02)
- **Decision:** Seek forward in `parse_ncu_dram_bandwidth_csv()` to the first line containing all required NCU CSV column headers instead of assuming row 0 is the header.
- **Rationale:** Live `ncu 2025.3.1.0` emits `==PROF==` and process stdout lines prior to the CSV header.

## DEC-012 — Sequential Single-GPU Experiment Mode with Dedicated Process Groups
- **Decision:** Support `sequential` mode alongside `concurrent` for single-GPU hosts lacking VRAM for two live vLLM servers. Use POSIX `start_new_session=True`, `shell=False`, `psutil` recursive tree tracking, verified termination before next launch, and isolated SQLite databases (never default runtime DB).
- **Guardrail:** Never silently restart unmanaged external inference servers.

## DEC-013 — SQLite Driver URL Canonicalization
- **Decision:** Protect default database in `capture_real_gpu.py` via SQLAlchemy URL parsing and canonical filesystem path comparison (handles `sqlite+pysqlite:///`, `file:` URIs, query params, fragments, percent-encoding).
- **Rejected alternative:** Literal `startswith("sqlite:///")` prefix matching (bypassable).

## DEC-014 — Autonomous Validation Agent Read-Only Path Separation (`7c4aa0b`)
- **Decision:** Keep `validation_agent/` isolated from the target working copy using a four-way path split (agent source, read-only target checked by pre/post SHA-256, persistent evidence root, ephemeral staging) with `WriteFence` and `CommandAllowlist`.
- **Rationale:** Enables safe, auditable Colab validation without mutating the project under test or persistent databases.

## DEC-015 — Python 3.12 Target Constraint vs. Local Python 3.13 Reality
- **Decision:** Keep **Python `3.12`** as the mandatory runtime version for AIPI implementation and real-GPU validation (matching Colab `3.12.3` and `deployment/gpu/requirements-gpu.txt`). Do not upgrade the project to Python `3.13` without explicit approval.
- **Open note:** Local Windows venvs (`backend/.venv`, `.venv`) currently run Python `3.13.3`; they remain untouched until the user explicitly approves recreating them on Python `3.12`.

## DEC-016 — Pinning `transformers>=4.45.0,<4.50.0` for `vllm==0.7.3` (Observed, Pending Repo Pin)
- **Status:** Observed/applied in Colab L4 runtime (`2027-01-02`), **not yet added to `deployment/gpu/requirements-gpu.txt`**.
- **Rationale:** `uv` resolved `transformers==5.27.1`, removing `all_special_tokens_extended` and breaking `vllm==0.7.3` startup.

## DEC-017 — Intentional MVP Non-Goals
- **Decision:** Do **not** implement TGI, Ollama, or SGLang adapters, authentication, multi-tenancy, billing, or customer-side remote agents in the initial release.
