# AIPI Validation Report — `aipi_val_l4_static_20270102T072412Z`

> **Hardware Validation Verdict:** `GPU_PRESENT_READ_ONLY` — GPU DETECTED (READ-ONLY PROBE ONLY) — Live GPU benchmarks/experiments were not executed.
> **Honesty Statement:** Profile mode: static_validation; live workload execution approved: False; live workloads executed: False.

## 1. Execution Summary

| Field | Value |
| --- | --- |
| Run ID | `aipi_val_l4_static_20270102T072412Z` |
| Profile | `colab_gpu_py312` |
| Execution Mode | `read_only` |
| Overall Status | `FAILED` |
| Hardware Verdict | `GPU_PRESENT_READ_ONLY` |
| Started At (UTC) | `2027-01-02T07:24:13.797164+00:00` |
| Completed At (UTC) | `2027-01-02T07:27:02.772958+00:00` |
| Total Duration | `168.976 s` |
| Schema Version | `1.0.0` |

## 2. Environment Details

- **Agent Source Root:** `/content/aipi_validation_agent`
- **Authoritative Target Project Root:** `/content/drive/MyDrive/AIPI/experiments/stage_2b_new_ncu_importer/working_project_from_backup`
- **Persistent Evidence Output Dir:** `/tmp/aipi_validation/aipi_val_l4_static_20270102T072412Z`
- **Python Version:** `3.12.3`
- **executed_nodes:** `safety_preflight, environment, database_readiness, backend_tests, gpu, inference, performance, evidence_manifest`
- **live_execution_approved:** `False`
- **profile_mode:** `static_validation`
- **reused_nodes:** `none`

## 3. Target Project Integrity

- **Target Root:** `/content/drive/MyDrive/AIPI/experiments/stage_2b_new_ncu_importer/working_project_from_backup`
- **Unchanged:** `True`
- **Files Checked:** `235`
- **Pre-Run Digest (`sha256`):** `2c3892e1a7f9f696e9136024dcc56c292123e43716396f49773869714d26489c`
- **Post-Run Digest (`sha256`):** `2c3892e1a7f9f696e9136024dcc56c292123e43716396f49773869714d26489c`
- **Modified Files:** `0`
- **Added Files:** `0`
- **Removed Files:** `0`
- **Skipped Symlinks:** `0`

## 4. Validation Stage Results

| Stage | Status | Provenance | Duration (s) | Evidence IDs | Summary |
| --- | --- | --- | --- | --- | --- |
| `bootstrap` | `PASSED` | `MEASURED` | `3.2859` | — | Safety preflight passed; target integrity baseline captured. |
| `environment` | `PASSED` | `MEASURED` | `12.6076` | `env-host-snapshot`, `env-validation-summary` | Environment verified: Python 3.12.3, target markers present, 9 core packages available. |
| `database_readiness` | `PASSED` | `MEASURED` | `0.0161` | `db-readiness-summary` | Read-only DB verified at Alembic head (0005_experimentation_and_quality). |
| `backend_tests` | `FAILED` | `MEASURED` | `115.2397` | `backend-ruff-check`, `backend-ruff-format-check`, `backend-pytest-log`, `backend-pytest-summary`, `backend-target-integrity` | Backend test validation failed (2 error(s)). |
| `gpu` | `PASSED` | `MEASURED` | `14.3264` | `gpu-validation-summary` | GPU verified: NVIDIA L4 (UUID=GPU-4081f7b8-e0b2-d476-a7b5-b1dc8adb7778, SM 8.9, NVML=AVAILABLE). |
| `inference` | `UNAVAILABLE` | `UNAVAILABLE` | `0.1314` | `inference-validation-summary` | Inference service unavailable at http://127.0.0.1:8000; no server was started or modified. |
| `performance` | `PASSED` | `MEASURED` | `0.3483` | `performance-validation-summary` | Validated 0 trace archive(s) and 1 experiment bundle(s) read-only. |
| `evidence_manifest` | `PASSED` | `MEASURED` | `0.2213` | — | Finalized manifest.json (11 artifact(s)). |

## 5. Failure, Block & Warning Explanations

### `backend_tests` (`FAILED` / `MEASURED`)
- **Summary:** Backend test validation failed (2 error(s)).
- **Error:** ruff check failed with exit code 1.
- **Error:** ruff format --check failed with exit code 1.

### `inference` (`UNAVAILABLE` / `UNAVAILABLE`)
- **Summary:** Inference service unavailable at http://127.0.0.1:8000; no server was started or modified.
- **Warning:** No running inference service detected; read-only validator did not start one.

### `performance` (`PASSED` / `MEASURED`)
- **Summary:** Validated 0 trace archive(s) and 1 experiment bundle(s) read-only.
- **Warning:** artifacts/colab_experiments/experiment_c_results.json: Baseline and candidate runs are not directly comparable (differences=['prompt_tokens_target']); performance improvement not claimed.
- **Warning:** No Nsight Compute (.csv) kernel-level evidence found.
- **Warning:** No Nsight Systems (.nsys-rep/.txt) CUDA API trace evidence found.

## 6. Evidence References & SHA-256 Hashes

| Evidence ID | Stage | Kind | Relative Path | Size (B) | Provenance | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| `env-host-snapshot` | `environment` | `env_snapshot` | `environment/host_snapshot.json` | `2291` | `MEASURED` | `0e4e408624c84be8b387141250da9c3efda7753c37890111f0b7d4264a28e0b5` |
| `env-validation-summary` | `environment` | `json_artifact` | `environment/environment_validation.json` | `1228` | `MEASURED` | `37243c0bb72a6e37261e65e799517df773e5f843e1bca820f24b00bda497a84d` |
| `db-readiness-summary` | `database_readiness` | `json_artifact` | `database/db_readiness.json` | `329` | `MEASURED` | `7409f70fb33803111a056a45df42e043e17947ac20fcc6fb4da0ee3de0b1e403` |
| `backend-ruff-check` | `backend_tests` | `command_output` | `backend_tests/ruff_check.log` | `3395` | `MEASURED` | `c8a0e71a0130f08939f4cf943a0e76b6772781743a53064b253b32dd2c26580e` |
| `backend-ruff-format-check` | `backend_tests` | `command_output` | `backend_tests/ruff_format_check.log` | `13355` | `MEASURED` | `15215bcf29c85b7f0882e006be6f4058257a7f45f2637dbd864bff108786fbbd` |
| `backend-pytest-log` | `backend_tests` | `command_output` | `backend_tests/pytest_output.log` | `863` | `MEASURED` | `f7dde05ca4f27e1128d1a9de411805a98a90064020e033c5cf5bf8f1ed19ea5c` |
| `backend-pytest-summary` | `backend_tests` | `test_report` | `backend_tests/pytest_summary.json` | `224` | `MEASURED` | `3ba0df5b98555656910366317f036d4238bc11ebe9da6e154790c92e52a0be5f` |
| `backend-target-integrity` | `backend_tests` | `integrity_manifest` | `backend_tests/target_integrity.json` | `465` | `MEASURED` | `7c6d167f4c244d96d525208ceac696f95d8509892309014439ee2c57fadf89f2` |
| `gpu-validation-summary` | `gpu` | `json_artifact` | `gpu/gpu_validation.json` | `6199` | `MEASURED` | `7cc343d74fed05ce1976554f444a7f5405ba419aeba71463ad733b9b212b92da` |
| `inference-validation-summary` | `inference` | `json_artifact` | `inference/inference_validation.json` | `944` | `UNAVAILABLE` | `57113fe66698418b0076793238cb63a21ba727784b3d9bc51ecc6d3db635024e` |
| `performance-validation-summary` | `performance` | `json_artifact` | `performance/performance_validation.json` | `2968` | `MEASURED` | `5a7fc206c923dce35bd1db439846cc5bfbc85a2900a13eb1f0d655c8fcfd4e1a` |

## 7. Recommendations

No remediation recommendations generated.
