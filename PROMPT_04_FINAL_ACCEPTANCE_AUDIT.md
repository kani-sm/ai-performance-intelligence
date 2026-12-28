# Prompt 04 Final Acceptance Audit (Read-Only)

**Audited commit:** `be514ee6542c79e112a68cd25e0b4d3350938862` (`be514ee`)  
**Date:** 2026-12-28  
**Mode:** Strictly read-only. No code, documentation, tests, database records, or Git history were modified.

---

## 1. Requirement-by-Requirement Verdict

| # | Prompt 04 Requirement / Acceptance Criterion | Verdict | Verified Evidence / Gap |
| --- | --- | :---: | --- |
| 1 | `docs/DIAGNOSTIC_RULES.md` created with rule-to-metric mapping before rules | **PASS** | Exists and maps `CAPACITY_RELATED_SCHEDULER_QUEUING`, Rule A, Rule B, Rule C, required/optional metrics, units, sources, provenance, thresholds, categorical confidence, alternatives, missing evidence, and `INSUFFICIENT_EVIDENCE` conditions. |
| 2 | `docs/INTELLIGENCE_ENGINE_VALIDATION_REPORT.md` exists | **FAIL** | File does **not** exist (`Test-Path` returned `False`). |
| 3 | Intelligence Engine has no collector, runner, or adapter imports | **PASS** | AST audit of all 5 files in `backend/app/intelligence/` and `test_architecture_boundaries.py` confirm zero imports of `app.measurement`, HTTP, CLI, or collectors. |
| 4 | Roofline model implements `min(peak_compute, peak_memory_bandwidth_gbps × I)` and hand-verified tests | **PASS** | Implemented in `backend/app/intelligence/roofline.py` using `peak_memory_bandwidth_gbps` (never `peak_hbm_bandwidth_gbps`); passes `test_hand_calculated_roofline_bounds` (`ridge=203.125`, below=`32.0 TFLOP/s`, above=`65.0 TFLOP/s`). |
| 5 | Separate prefill/decode `ESTIMATED` arithmetic intensity; `UNAVAILABLE` if `ModelSpec` incomplete | **PASS** | Verified by `test_prefill_vs_decode_and_batch_reuse` and `test_missing_specs_and_unverified_precision_return_unavailable`. |
| 6 | Rejects NVML `%` and DCGM `DRAM_ACTIVE` as achieved DRAM bandwidth (`GB/s`) | **PASS** | `validate_achieved_bandwidth_source()` raises `ValueError` for NVML memory-controller %, DCGM `DRAM_ACTIVE`, and VRAM capacity %. Verified by `test_rejects_nvml_and_dcgm_as_achieved_bandwidth`. |
| 7 | Never compares `tokens/sec` directly against theoretical `FLOP/s` | **PASS** | `observed_tflops` from `tokens/sec` uses documented decode FLOPs/token estimate and is tagged `ESTIMATED`. |
| 8 | Roofline runs to completion on persisted real Colab records | **PARTIAL** | Returns `UNAVAILABLE` honestly because persisted `model_specs` (12 null fields) and `hardware_profiles` (8 null fields) lack architecture and peak hardware specs. |
| 9 | Every finding links to persisted `MetricSample` IDs with coverage-based confidence, alternatives, limitations, missing evidence, and next measurement | **PARTIAL** | `DiagnosticAssessment` (Rules A/B/C) includes all required fields. Persisted `bottleneck_findings` rows (7 `CAPACITY_RELATED_SCHEDULER_QUEUING` rows) all have 16 valid `supporting_metric_ids` (`0` missing, `0` cross-run), `limitations_json`, and `missing_evidence_json`, **but** the ORM schema lacks dedicated columns for `alternative_explanations` and `suggested_next_measurement` (those live only in the in-memory `DiagnosticAssessment` DTO). |
| 10 | Missing evidence produces `INSUFFICIENT_EVIDENCE` | **PASS** | Verified in unit tests for Phase 1 rule, Rule A, Rule B, Rule C, and on all 7 real Colab runs for Rule C (`5/5` held-out `INSUFFICIENT_EVIDENCE`). |
| 11 | Disjoint calibration vs. held-out validation runner | **PASS** (code) / **PARTIAL** (data independence) | `validate_rule_on_splits()` enforces disjoint run IDs (`ValueError` on overlap). However, all 7 real runs share the same Colab session, GPU (`Tesla T4`), model, server, and concurrency (`80`). |
| 12 | At least one diagnostic validated against actual GPU traces | **PARTIAL** | `RULE_A` (negative no-preemption outcome only) and `RULE_B` (server-side waiting only) returned `VALIDATED_PARTIAL` on held-out Tesla T4 traces. Positive preemption (Rule A), open-loop/TTFT-TPOT (Rule B), and all of Rule C remain **unverified / inconclusive** on real hardware. |
| 13 | Negative control (`Run E`) tested on real healthy trace | **FAIL** (real trace) / **PASS** (unit fixture) | No real `Run E` trace exists in `data/traces/` or `backend/ai_perf_intel.db`. Tested only via in-memory `SIMULATED` unit-test fixture (`test_negative_control_run_e_no_false_positives`). |
| 14 | All failed and inconclusive rule validations documented | **PASS** | `docs/DIAGNOSTIC_RULES.md` documents Rule C as `INCONCLUSIVE` / `INSUFFICIENT_EVIDENCE`, Rule A positive preemption as unverified, and Rule B open-loop/TTFT-TPOT as unverified. |
| 15 | Trace archives under `data/traces/` | **FAIL** | `data/traces/` contains only `.gitkeep`. Real Colab traces are imported into `backend/ai_perf_intel.db` from untracked `artifacts/colab_experiments/`. |
| 16 | Rule A / B / C findings persisted in DB | **PARTIAL** | Only `CAPACITY_RELATED_SCHEDULER_QUEUING` (`7` rows) is persisted in `bottleneck_findings`. Rule A, B, and C assessments are evaluated read-only and not persisted. |
| 17 | Clean commit scope for Step 4 | **PARTIAL** | Commit `be514ee` combined uncommitted Phase 1 work (migration `0003`, importer, catalog API, Phase 1 rule, prior audit docs) with Step 4 files in a single commit. |

---

## 2. Implemented Diagnostic Rules & Exact Evidence Requirements

AST import audit confirmed **every** module in `backend/app/intelligence/` imports only stdlib, `pydantic`, `sqlalchemy.orm`, `app.core.enums`, `app.data.models`, `app.data.schemas`, and sibling `app.intelligence.*` modules:

- `__init__.py`: `app.intelligence.{roofline,rules,scheduler_queuing,validation}`
- `roofline.py`: `__future__`, `app.core.enums`, `app.data.models`, `math`, `pydantic`, `typing`
- `rules.py`: `__future__`, `app.core.enums`, `app.data.models`, `app.data.schemas`, `collections.abc`, `pydantic`, `sqlalchemy.orm`, `typing`
- `scheduler_queuing.py`: `__future__`, `app.core.enums`, `app.data.models`, `app.data.schemas`, `collections.abc`, `datetime`, `sqlalchemy.orm`, `typing`
- `validation.py`: `__future__`, `app.intelligence.rules`, `collections.abc`, `pydantic`, `sqlalchemy.orm`, `typing`

| Rule / Category | Required Metrics | Optional Metrics | Hard Constraint | Current Validation Status |
| --- | --- | --- | --- | --- |
| `CAPACITY_RELATED_SCHEDULER_QUEUING` | `vllm_kv_cache_usage_ratio`, `vllm_requests_running`, `vllm_requests_waiting_by_reason[reason=capacity]`, `vllm_preemptions_total` | `vllm_requests_waiting_by_reason[reason=deferred]`, `vllm_requests_waiting`, `client_ttft_mean_ms` | No universal KV threshold; no preemption inferred when delta = `0.0` | Persisted on all 7 Colab runs (`DETECTED`, `MEDIUM`, `preempt_delta=0.0`) |
| `RULE_A_KV_CACHE_PRESSURE_AND_PREEMPTION` | `vllm_kv_cache_usage_ratio`, `vllm_preemptions_total` | `vllm_requests_waiting_by_reason[reason=capacity]`, `vllm_requests_running`, `gpu_vram_used_mib` / `bytes` | Preemption requires counter delta `> 0`; never from VRAM or histogram count | **No-preemption path** `VALIDATED_PARTIAL` on held-out Colab traces; **positive preemption unverified** |
| `RULE_B_QUEUEING_AND_SCHEDULING_SATURATION` | Server path (`vllm_requests_waiting` or `waiting_by_reason`) OR client path (`client_queue_delay_ms`, `dropped_rate`, `target_arrival_rate_rps`) | `client_ttft_mean_ms`, `client_tpot_mean_ms`, `vllm_requests_running` | Separates client vs. server queueing; TTFT/TPOT ratio is supporting only | **Server-side path** `VALIDATED_PARTIAL` on held-out Colab traces; **client/open-loop & TTFT/TPOT unverified** |
| `RULE_C_MEMORY_BANDWIDTH_BOUND_DECODE` | `dram_bandwidth_achieved_gbps` (`MEASURED`), `HardwareProfile.peak_memory_bandwidth_gbps` (`THEORETICAL`), `gpu_sm_utilization_pct` | `gpu_dcgm_dram_active_ratio` | Rejects NVML memory-controller `%` alone; DCGM `DRAM_ACTIVE` corroborating only | **`INCONCLUSIVE`** (`5/5` held-out `INSUFFICIENT_EVIDENCE`) — **NOT validated** |

---

## 3. Calibration & Held-Out Trace IDs (Independence Assessment)

- **Calibration split (`n=2`):** `RUN_C_CANDIDATE_R1`, `RUN_C_BASELINE_R2`
- **Held-out validation split (`n=5`):** `RUN_C_BASELINE_R3`, `RUN_C_BASELINE_R4`, `RUN_C_CANDIDATE_R5`, `RUN_C_CANDIDATE_R6`, `RUN_B2_REPEAT_KV_PRESSURE_C80`
- **Overlap check:** Zero overlapping run IDs (`validate_rule_on_splits()` enforces strict disjointness).
- **True statistical independence:** **PARTIAL (run-disjoint only, not session-independent).** All 7 runs come from the **same single Google Colab session**, same physical `Tesla T4` (`GPU-cfc63cec-e5d6-08dd-681c-20671a9be988`), same `Qwen/Qwen2.5-1.5B-Instruct` model, same vLLM `0.34.0` server instance, and same concurrency (`80`). Cross-GPU, cross-model, and cross-session generalization remain unverified.
- **Note on outcomes:** All 5 held-out runs yield the exact same outcome per rule (`RULE_A`: `NO_SIGNIFICANT_BOTTLENECK_DETECTED`; `RULE_B`: `DETECTED`; `RULE_C`: `INSUFFICIENT_EVIDENCE`), so positive/negative discrimination has **not** yet been exercised across real held-out hardware runs.

---

## 4. Negative-Control Availability & Result

- **Real hardware `Run E` negative control:** **NOT AVAILABLE** (neither in `data/traces/` nor in `backend/ai_perf_intel.db`).
- **Synthetic unit-test fixture (`test_negative_control_run_e_no_false_positives`):** **PASS** (`SIMULATED` provenance; Rules A, B, and C all returned `NO_SIGNIFICANT_BOTTLENECK_DETECTED`). Does **not** substitute for real-hardware Run E validation.

---

## 5. Roofline Calculation Coverage & Unavailable Inputs

- **Code coverage:** Complete core equation, ridge point, prefill/decode intensity formulas, precision-support check, achieved-bandwidth guard, and `ESTIMATED` FLOP/token conversion guard. Verified by 4 unit tests in `backend/tests/test_roofline.py`.
- **Persisted Colab `model_specs` missing (NULL) fields (12):** `model_revision`, `tokenizer_revision`, `num_layers`, `hidden_size`, `num_attention_heads`, `num_kv_heads`, `head_dim`, `intermediate_size`, `vocab_size`, `param_count_b`, `weight_dtype`, `kv_dtype`.
- **Persisted Colab `hardware_profiles` missing (NULL) fields (8):** `gpu_architecture`, `compute_capability`, `memory_type`, `memory_capacity_gb`, `peak_memory_bandwidth_gbps`, `peak_compute_tflops`, `precision_support`, `hardware_spec_source`.
- **Result on persisted Colab DB:** `evaluate_roofline()` returns `provenance = UNAVAILABLE`, `bound_classification = UNAVAILABLE`, with all missing fields explicitly enumerated.

---

## 6. Evidence-Linked Finding Verification (Read-Only SQLite Audit)

Inspected all **`7`** persisted rows in `bottleneck_findings` (`backend/ai_perf_intel.db`, opened via `?mode=ro`):

| `benchmark_id` | Finding UUID | Category | Status / Sev / Prov | `supporting_ids` | Missing Refs | Wrong Bench | `confidence` |
| --- | --- | --- | --- | ---: | ---: | ---: | :---: |
| `RUN_B2_REPEAT_KV_PRESSURE_C80` | `59ca140d-6838-49f2-b6cc-87506b989694` | `CAPACITY_RELATED_SCHEDULER_QUEUING` | `DETECTED` / `MEDIUM` / `MEASURED` | 16 | 0 | 0 | `None` |
| `RUN_C_BASELINE_R2` | `83684785-a0dc-40b1-9333-72d280d809e4` | `CAPACITY_RELATED_SCHEDULER_QUEUING` | `DETECTED` / `MEDIUM` / `MEASURED` | 16 | 0 | 0 | `None` |
| `RUN_C_BASELINE_R3` | `c106d262-5823-4d89-a671-8581d5374075` | `CAPACITY_RELATED_SCHEDULER_QUEUING` | `DETECTED` / `MEDIUM` / `MEASURED` | 16 | 0 | 0 | `None` |
| `RUN_C_BASELINE_R4` | `75ec712a-5486-4011-816d-cc650763f4b9` | `CAPACITY_RELATED_SCHEDULER_QUEUING` | `DETECTED` / `MEDIUM` / `MEASURED` | 16 | 0 | 0 | `None` |
| `RUN_C_CANDIDATE_R1` | `ca058f57-8d5b-4120-ac3b-44ebf41dd4c8` | `CAPACITY_RELATED_SCHEDULER_QUEUING` | `DETECTED` / `MEDIUM` / `MEASURED` | 16 | 0 | 0 | `None` |
| `RUN_C_CANDIDATE_R5` | `02ea44cf-86cd-4e48-97d8-21078b8ac557` | `CAPACITY_RELATED_SCHEDULER_QUEUING` | `DETECTED` / `MEDIUM` / `MEASURED` | 16 | 0 | 0 | `None` |
| `RUN_C_CANDIDATE_R6` | `c1ed40cd-bf8e-48c6-ab4c-f7b72f005088` | `CAPACITY_RELATED_SCHEDULER_QUEUING` | `DETECTED` / `MEDIUM` / `MEASURED` | 16 | 0 | 0 | `None` |

- **Total broken `supporting_metric_ids` references:** **`0 / 112`**
- **Total cross-benchmark references:** **`0 / 112`**
- **Referenced metric families (all `MEASURED`):** `vllm_kv_cache_usage_ratio`, `vllm_preemptions_total`, `vllm_requests_running`, `vllm_requests_waiting`, `vllm_requests_waiting_by_reason`
- **`universal_kv_threshold_applied`:** `False` on all 7 rows
- **`limitations_json`:** `5` explicit caveats on every row
- **`missing_evidence_json`:** `['collector_host_id', 'full_vllm_launch_command', 'client_ttft_mean_ms']` on every row

---

## 7. Existing Finding Audit Note

Only `CAPACITY_RELATED_SCHEDULER_QUEUING` (`7` rows) is persisted in `bottleneck_findings`. Findings from Rules A, B, and C have **not** been persisted to the database (and Rule C is `INCONCLUSIVE`, so it must not be represented as a validated bottleneck).

---

## 8. Actual Test Results (Full Suite vs. Targeted Runs)

- **Fresh full-suite run executed during this audit** (`Set-Location backend; .\.venv\Scripts\python.exe -m pytest tests -v`):
  - **`75 passed, 1 warning in 39.20s`** (warning: `StarletteDeprecationWarning` recommending `httpx2` over `httpx` in `TestClient`).
- **Previously reported Step 4 runs (for traceability):**
  - Pre-edit full suite: `75 passed, 1 warning in 10.16s` (with 10 `E501` Ruff lint errors).
  - Post-edit Ruff check: `All checks passed!`, Ruff format check: `68 files already formatted`.
  - Post-edit targeted Pytest (`test_roofline.py`, `test_intelligence_rules_and_validation.py`, `test_intelligence_queuing.py`, `test_architecture_boundaries.py`): `15 passed, 1 warning in 4.99s`.
  - *(Note: Now confirmed by the fresh full 75-test suite run above — all 75 tests pass post-edit.)*

---

## 9. Exact Files Included in Commit `be514ee`

Verified via `git show --stat be514ee` (`24 files changed, 4542 insertions(+), 27 deletions(-)`):

- `IMPLEMENTATION_PHASE_1_REPORT.md`
- `POST_IMPORT_DATABASE_AUDIT.md`
- `backend/alembic/versions/0003_experiment_artifact_fields.py`
- `backend/app/api/catalog.py`
- `backend/app/api/router.py`
- `backend/app/api/schemas/catalog.py`
- `backend/app/data/models.py`
- `backend/app/data/schemas.py`
- `backend/app/intelligence/__init__.py`
- `backend/app/intelligence/roofline.py`
- `backend/app/intelligence/rules.py`
- `backend/app/intelligence/scheduler_queuing.py`
- `backend/app/intelligence/validation.py`
- `backend/app/measurement/colab_importer.py`
- `backend/app/measurement/prometheus.py`
- `backend/tests/test_catalog_api.py`
- `backend/tests/test_colab_importer.py`
- `backend/tests/test_intelligence_queuing.py`
- `backend/tests/test_intelligence_rules_and_validation.py`
- `backend/tests/test_migrations.py`
- `backend/tests/test_roofline.py`
- `docs/DATA_MODEL.md`
- `docs/DIAGNOSTIC_RULES.md`
- `docs/IMPLEMENTATION_PLAN.md`

---

## 10. Outstanding Issues & Unsatisfied Acceptance Criteria

1. **Missing deliverable:** `docs/INTELLIGENCE_ENGINE_VALIDATION_REPORT.md` does not exist.
2. **Missing real `Run E` negative control trace** (and missing real traces under `data/traces/`).
3. **Rule C (`MEMORY_BANDWIDTH_BOUND_DECODE`) is `INCONCLUSIVE`** on all 7 real runs due to missing `dram_bandwidth_achieved_gbps` profiler counters and missing Tesla T4 `peak_memory_bandwidth_gbps`.
4. **Rule A positive preemption trigger (`delta > 0`) is unverified on real hardware** (only the zero-preemption negative path was observed).
5. **Rule B open-loop client queueing & TTFT-vs-TPOT corroboration are unverified on real hardware** (Colab runs were closed-loop non-streaming).
6. **Calibration/held-out split lacks cross-session/cross-hardware independence** (all 7 runs share one Colab Tesla T4 / vLLM `0.34.0` session at `c=80`).
7. **Roofline cannot evaluate real Colab records yet** because `model_specs` and `hardware_profiles` lack verified architecture and peak spec fields (correctly returns `UNAVAILABLE`).
8. **ORM persistence gap for Rule A/B/C enrichment:** `alternative_explanations` and `suggested_next_measurement` exist only on `DiagnosticAssessment`, not as persisted columns on `BottleneckFinding`.
9. **Commit bundling:** `be514ee` combined Phase 1 and Step 4 changes into one commit.
