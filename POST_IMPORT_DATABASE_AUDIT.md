# Post-Import Database Audit (Read-Only)

**Date:** 2026-12-28  
**Project:** `C:\ai-performance-intelligence`  
**Database inspected:** `C:\ai-performance-intelligence\backend\ai_perf_intel.db` (`42,561,536` bytes, opened strictly with SQLite URI `?mode=ro`)  
**Alembic revision:** `0003_experiment_artifact_fields` (`head`)  
**Integrity checks:** `PRAGMA integrity_check` = `ok`; `PRAGMA foreign_key_check` = `[]`

No code was modified, no migrations were run, no importer was executed, and no database records were changed during this audit.

---

## 1. Exact Table Row Counts (Verified)

| Table | Row Count |
| --- | ---: |
| `alembic_version` | 1 (`0003_experiment_artifact_fields`) |
| `model_specs` | 1 |
| `hardware_profiles` | 1 |
| `workloads` | 3 |
| `benchmark_runs` | 7 |
| `metric_samples` | 61,486 |
| `bottleneck_findings` | 7 |
| `experiment_comparisons` | 0 |

---

## 2. All Seven `BenchmarkRun` Records (Verified)

All 7 rows reference:
- `model_spec_id`: `2100cf3e-c453-431e-8aaa-0712dc3d3385` (`Qwen/Qwen2.5-1.5B-Instruct`)
- `hardware_profile_id`: `d04eb487-a9d9-4619-aacc-b28e9f823a3a` (`Tesla T4`, `gpu_uuid`: `GPU-cfc63cec-e5d6-08dd-681c-20671a9be988`)
- `status`: `COMPLETED`
- `vllm_version`: `0.34.0` *(recorded with `environment_snapshot_json.vllm_version_provenance = "EXTERNALLY_SUPPLIED_COLAB_SESSION_METADATA"` — NOT independently verified inside exported JSON)*
- `collector_host_id`: `NULL`
- `full_vllm_launch_command`: `NULL`
- `measured_request_count`: `80` (`raw_requests` length in `environment_snapshot_json`: `80`)

| ID | `experiment_id` | `configuration_label` | `repetition_group_id` / `idx` | `artifact_filename` | `artifact_sha256` | `started_at` → `completed_at` (UTC) |
| --- | --- | --- | --- | --- | --- | --- |
| `RUN_B2_REPEAT_KV_PRESSURE_C80` | `RUN_B2_REPEAT_KV_PRESSURE_C80` | `CONSTRAINED_C80` | `RUN_B2_REPEAT_KV_PRESSURE_C80` / `0` | `run_b2_repeat_results.json` | `799083dab069d437c52f881dc79c5fc583582c2857d892bb0d76aed708832e07` | `07:49:29.597` → `07:54:04.906` |
| `RUN_C_BASELINE_R2` | `EXPERIMENT_C_PROMPT_LENGTH` | `BASELINE` | `EXPERIMENT_C_PROMPT_LENGTH_BASELINE` / `0` | `experiment_c_results.json` | `5ce4b133cc0ce74cf09c397c194cc17b9134e9a4b7924219541999f61a945f5b` | `08:22:37.726` → `08:27:12.781` |
| `RUN_C_BASELINE_R3` | `EXPERIMENT_C_PROMPT_LENGTH` | `BASELINE` | `EXPERIMENT_C_PROMPT_LENGTH_BASELINE` / `1` | `experiment_c_results.json` | `5ce4b133cc0ce74cf09c397c194cc17b9134e9a4b7924219541999f61a945f5b` | `08:27:12.793` → `08:31:47.918` |
| `RUN_C_BASELINE_R4` | `EXPERIMENT_C_PROMPT_LENGTH` | `BASELINE` | `EXPERIMENT_C_PROMPT_LENGTH_BASELINE` / `2` | `experiment_c_results.json` | `5ce4b133cc0ce74cf09c397c194cc17b9134e9a4b7924219541999f61a945f5b` | `08:31:47.932` → `08:36:22.457` |
| `RUN_C_CANDIDATE_R1` | `EXPERIMENT_C_PROMPT_LENGTH` | `CANDIDATE` | `EXPERIMENT_C_PROMPT_LENGTH_CANDIDATE` / `0` | `experiment_c_results.json` | `5ce4b133cc0ce74cf09c397c194cc17b9134e9a4b7924219541999f61a945f5b` | `08:21:20.079` → `08:22:37.715` |
| `RUN_C_CANDIDATE_R5` | `EXPERIMENT_C_PROMPT_LENGTH` | `CANDIDATE` | `EXPERIMENT_C_PROMPT_LENGTH_CANDIDATE` / `1` | `experiment_c_results.json` | `5ce4b133cc0ce74cf09c397c194cc17b9134e9a4b7924219541999f61a945f5b` | `08:36:22.473` → `08:37:38.564` |
| `RUN_C_CANDIDATE_R6` | `EXPERIMENT_C_PROMPT_LENGTH` | `CANDIDATE` | `EXPERIMENT_C_PROMPT_LENGTH_CANDIDATE` / `2` | `experiment_c_results.json` | `5ce4b133cc0ce74cf09c397c194cc17b9134e9a4b7924219541999f61a945f5b` | `08:37:38.587` → `08:38:54.973` |

---

## 3. `MetricSample` Breakdown by Source & Provenance (Verified)

Total rows: **`61,486`** (`75 + 14 + 10,644 + 5,516 + 45,237 = 61,486`).

| `source` | `provenance` | Count | `value IS NULL` Count |
| --- | --- | ---: | ---: |
| `colab_experiment_results` | `MEASURED` | 75 | 0 |
| `colab_experiment_results` | `UNAVAILABLE` | 14 | 14 |
| `colab_nvml_telemetry` | `MEASURED` | 10,644 | 0 |
| `colab_vllm_metrics_snapshot` | `MEASURED` | 5,516 | 0 |
| `colab_vllm_telemetry` | `MEASURED` | 45,237 | 0 |

- Distinct `provenance` values: `['MEASURED', 'UNAVAILABLE']`
- Distinct `source` values: `['colab_experiment_results', 'colab_nvml_telemetry', 'colab_vllm_metrics_snapshot', 'colab_vllm_telemetry']`
- `UNAVAILABLE` rows with non-`NULL` value: **`0`**
- Non-`UNAVAILABLE` rows with `NULL` value: **`0`**
- Rows with missing/empty `unit`: **`0`**
- `UNAVAILABLE` rows consist exclusively of non-streaming `client_ttft_mean_ms` (`7` rows, `ms`) and `client_tpot_mean_ms` (`7` rows, `ms`), one each per benchmark run.
- Per-run `vllm_raw.*` preservation (verified `915` total `(benchmark_id, metric_name, provenance, source)` groups):
  - `colab_vllm_metrics_snapshot`: `74` distinct `vllm_raw.*` metric names (`422` rows per run).
  - `colab_vllm_telemetry`: `4` distinct `vllm_raw.*` metric names per run (`RUN_B2_REPEAT_KV_PRESSURE_C80`: `6,061`, `R2`: `6,050`, `R3`: `6,050`, `R4`: `6,039`, `R1`: `1,716`, `R5`: `1,672`, `R6`: `1,683`).
- Representative `RUN_C_CANDIDATE_R6` counts (verified directly; total `4,014`):
  - `colab_experiment_results`: `11` `MEASURED` + `2` `UNAVAILABLE` (`client_ttft_mean_ms`, `client_tpot_mean_ms`).
  - `colab_nvml_telemetry`: `153` each of `gpu_sm_utilization_pct`, `gpu_nvml_memory_controller_utilization_pct`, `gpu_vram_used_mib`, `gpu_power_watts` (`612` total).
  - `colab_vllm_telemetry`: `153` each of `vllm_kv_cache_usage_ratio`, `vllm_preemptions_total`, `vllm_requests_running`, `vllm_requests_waiting`; `306` of `vllm_requests_waiting_by_reason` (both `capacity` and `deferred`); `1,683` `vllm_raw.*`.
  - `colab_vllm_metrics_snapshot`: `before` + `after` canonical + histogram buckets + `422` `vllm_raw.*`.

*(Note: `RUN_B2_REPEAT_KV_PRESSURE_C80` has `9` `MEASURED` rows in `colab_experiment_results` because `elapsed_seconds` and `output_tokens_per_sec` were not present in `run_b2_repeat_results.json`, unlike the 6 Experiment C entries which have `11` each → `9 + 6*11 = 75`.)*

---

## 4. Representative Sample Verification (Timestamps, Units, Nulls, Labels)

Exact rows inspected from `metric_samples`:

- **GPU SM utilization:** `gpu_sm_utilization_pct`, `value=100.0`, `unit="%"`, `timestamp="2026-12-28 08:38:54.610607"`, `provenance="MEASURED"`, `source="colab_nvml_telemetry"`, `raw_metric_name="gpu_util_percent"`, `labels_json={"raw_field": "gpu_util_percent", "gpu_uuid": "GPU-cfc63cec-e5d6-08dd-681c-20671a9be988", "gpu_index": 0, "group_id": "RUN_C_CANDIDATE_R6"}`.
- **NVML memory-controller activity:** `gpu_nvml_memory_controller_utilization_pct`, `value=53.0`, `unit="%"`, `semantics="nvml_memory_controller_activity_pct_not_bandwidth"` (correctly **not** labeled as GB/s).
- **VRAM used:** `gpu_vram_used_mib`, `value=12487.0`, `unit="MiB"`, `raw_metric_name="memory_used_mib"`.
- **Power:** `gpu_power_watts`, `value=67.08`, `unit="W"`, `raw_metric_name="power_watts"`.
- **vLLM KV-cache ratio:** `vllm_kv_cache_usage_ratio`, `value=0.0745187331815359`, `unit="ratio"`, `raw_metric_name="vllm:kv_cache_usage_perc"`.
- **vLLM waiting by reason:** `vllm_requests_waiting_by_reason`, `unit="requests"`, `labels_json` explicitly includes `"reason": "capacity"` (kept distinct from `"deferred"`).
- **vLLM preemptions:** `vllm_preemptions_total`, `value=0.0`, `unit="count"`, `provenance="MEASURED"` (zero preserved honestly).
- **Non-streaming unavailable latencies:** `client_ttft_mean_ms` and `client_tpot_mean_ms`, `value=null`, `unit="ms"`, `provenance="UNAVAILABLE"`, `labels_json={"non_streaming": true, "group_id": "RUN_C_CANDIDATE_R6"}`.

---

## 5. Cumulative Telemetry Deduplication & Historical Group Exclusion (Verified)

- **Exact duplicate identity keys in `metric_samples`:** **`0`** (checked `(benchmark_id, group_id, timestamp, metric_name, source, raw_metric_name, canonical_labels_json)` across all `61,486` rows).
- **Unrelated historical groups present in DB (`TELEMETRY_VALIDATION_C4`, `RUN_B_KV_PRESSURE_C8`, `RUN_B2_KV_PRESSURE_C80`):** **`{}` (0 rows)**.
- **Per-run distinct DB telemetry timestamps vs. raw canonical `RUN_C_CANDIDATE_R6_telemetry.json` tick counts:**

| Run ID | Raw Canonical Ticks | DB Distinct NVML Timestamps | DB Distinct vLLM Timestamps | Match |
| --- | ---: | ---: | ---: | :---: |
| `RUN_B2_REPEAT_KV_PRESSURE_C80` | 551 | 551 | 551 | Exact |
| `RUN_C_BASELINE_R2` | 550 | 550 | 550 | Exact |
| `RUN_C_BASELINE_R3` | 550 | 550 | 550 | Exact |
| `RUN_C_BASELINE_R4` | 549 | 549 | 549 | Exact |
| `RUN_C_CANDIDATE_R1` | 156 | 156 | 156 | Exact |
| `RUN_C_CANDIDATE_R5` | 152 | 152 | 152 | Exact |
| `RUN_C_CANDIDATE_R6` | 153 | 153 | 153 | Exact |

Total unique telemetry ticks: `551 + 550 + 550 + 549 + 156 + 152 + 153 = 2,661` (`2,661 × 4 GPU fields = 10,644 MEASURED GPU samples`).

---

## 6. Atomic Rollback & Idempotency Code Review (Verified Statically + Observed)

Inspected [colab_importer.py](file:///c:/ai-performance-intelligence/backend/app/measurement/colab_importer.py):
- **Atomic rollback:** Lines `755–1022` wrap all run creation, `flush()`, `MetricSample` staging (`pending_samples`), and final `session.commit()` inside a single `try ... except Exception: session.rollback(); raise` block. Zero intermediate `commit()` calls exist inside the import loop.
- **Idempotency:** `_load_existing_dedup_keys()` (lines `298–332`) normalizes SQLite naive UTC timestamps back to `+00:00` and hashes `(benchmark_id, group_id, timestamp_iso, metric_name, source, raw_metric_name, canonical_labels_json)` — independent of floating-point equality. Consistent with the importer summary you observed (`runs_created: 0`, `runs_skipped: 7`, `metric_samples_inserted: 0`, `duplicate_samples_skipped: 61486`).

---

## 7. Missing Metadata & Data-Integrity Concerns

### Missing metadata (correctly left `NULL` / `UNAVAILABLE`, not fabricated)
- **`model_specs`:** `num_layers`, `hidden_size`, `param_count_b`, `model_revision`, `tokenizer_revision` are `NULL`.
- **`hardware_profiles`:** `compute_capability`, `memory_capacity_gb`, `peak_memory_bandwidth_gbps`, `peak_compute_tflops` are `NULL`; `hardware_spec_provenance = "UNAVAILABLE"`.
- **`workloads`:** `seed` and `cache_control` are `NULL`.
- **`benchmark_runs`:** `collector_host_id` and `full_vllm_launch_command` are `NULL`; `vllm_version = "0.34.0"` is tagged as `EXTERNALLY_SUPPLIED_COLAB_SESSION_METADATA` rather than verified inside the JSON artifacts.
- **Streaming latencies:** `client_ttft_mean_ms` and `client_tpot_mean_ms` are `UNAVAILABLE` (`NULL`) because the Colab runs used non-streaming requests.
- **Hardware counters:** Temperature, clocks, throttling, PCIe info, DCGM `DRAM_ACTIVE`, achieved DRAM bandwidth, and CPU/RAM telemetry were not exported.

### Minor observations (no integrity corruption)
- **SQLite naive timestamp storage:** SQLAlchemy/SQLite strips `+00:00` offsets when persisting `DateTime(timezone=True)`, storing `"2026-12-28 08:38:54.610607"`. All values remain UTC and `_load_existing_dedup_keys()` normalizes them back cleanly on re-import.
- **`vllm_raw.*` volume:** Histogram buckets and `_created` epoch metrics from `metrics_before`/`metrics_after` account for `2,954` (`7 × 422`) rows, plus `4` telemetry-stream raw families per tick — harmless and faithful to the raw-first preservation rule.
- **Planned vs. actual `prompt_tokens`:** Preserved separately without silent reconciliation (e.g., B2 planned `3054` vs. actual API usage `3084`).
- **Pre-`0003` backup:** `backend/ai_perf_intel.db.pre0003.bak` remains safely on disk (gitignored).

---

## Verified Facts vs. Assumptions

- **Verified facts:** Every row count, run attribute, SHA-256 value, sample grouping, NULL/provenance invariant, zero-duplicate check, zero-historical-group check, and per-run timestamp match above came directly from read-only SQLite `?mode=ro` queries and read-only JSON parsing of `RUN_C_CANDIDATE_R6_telemetry.json`.
- **Assumptions / unverified external facts:** `vllm_version = "0.34.0"` and physical GPU/server co-location in Google Colab were reported outside the JSON artifacts and cannot be independently proven from the database or exported JSON alone.

---

## Read-Only Queries Used

Executed via Python `sqlite3.connect("file:.../backend/ai_perf_intel.db?mode=ro", uri=True)`:

```sql
PRAGMA integrity_check;
PRAGMA foreign_key_check;
SELECT version_num FROM alembic_version;

SELECT COUNT(*) FROM "<table>"; -- for all 8 tables

SELECT br.*, ms.model_name, hp.gpu_model, hp.gpu_uuid AS hw_gpu_uuid, wl.workload_name
FROM benchmark_runs br
LEFT JOIN model_specs ms ON br.model_spec_id = ms.id
LEFT JOIN hardware_profiles hp ON br.hardware_profile_id = hp.id
LEFT JOIN workloads wl ON br.workload_id = wl.id
ORDER BY br.id ASC;

SELECT source, provenance, COUNT(*) AS cnt,
       SUM(CASE WHEN value IS NULL THEN 1 ELSE 0 END) AS null_vals
FROM metric_samples GROUP BY source, provenance ORDER BY source, provenance;

SELECT benchmark_id, metric_name, provenance, source, COUNT(*) AS cnt
FROM metric_samples
GROUP BY benchmark_id, metric_name, provenance, source
ORDER BY benchmark_id, source, provenance, metric_name;

SELECT COUNT(*) FROM metric_samples WHERE provenance = 'UNAVAILABLE' AND value IS NOT NULL;
SELECT COUNT(*) FROM metric_samples WHERE provenance != 'UNAVAILABLE' AND value IS NULL;
SELECT COUNT(*) FROM metric_samples WHERE unit IS NULL OR TRIM(unit) = '';
SELECT DISTINCT provenance FROM metric_samples ORDER BY provenance;
SELECT DISTINCT source FROM metric_samples ORDER BY source;
```
