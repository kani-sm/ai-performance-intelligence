# AIPI Validation Report — `aipi_val_20270102T070018Z_d47ccb96`

> **Hardware Validation Verdict:** `CPU_ONLY_VERIFIED_NO_GPU` — CPU-ONLY VALIDATION ONLY — No physical NVIDIA GPU was attached; GPU/inference/hardware claims are UNAVAILABLE.
> **Honesty Statement:** Profile mode: static_validation; live workload execution approved: False; live workloads executed: False.

## 1. Execution Summary

| Field | Value |
| --- | --- |
| Run ID | `aipi_val_20270102T070018Z_d47ccb96` |
| Profile | `colab_cpu_py312` |
| Execution Mode | `read_only` |
| Overall Status | `FAILED` |
| Hardware Verdict | `CPU_ONLY_VERIFIED_NO_GPU` |
| Started At (UTC) | `2027-01-02T07:00:18.633316+00:00` |
| Completed At (UTC) | `2027-01-02T07:03:05.016384+00:00` |
| Total Duration | `166.383 s` |
| Schema Version | `1.0.0` |

## 2. Environment Details

- **Agent Source Root:** `/content/aipi_validation_agent`
- **Authoritative Target Project Root:** `/content/drive/MyDrive/AIPI/experiments/stage_2b_new_ncu_importer/working_project_from_backup`
- **Persistent Evidence Output Dir:** `/tmp/aipi_validation/aipi_val_20270102T070018Z_d47ccb96`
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
| `bootstrap` | `PASSED` | `MEASURED` | `7.9855` | — | Safety preflight passed; target integrity baseline captured. |
| `environment` | `PASSED` | `MEASURED` | `13.9083` | `env-host-snapshot`, `env-validation-summary` | Environment verified: Python 3.12.3, target markers present, 9 core packages available. |
| `database_readiness` | `PASSED` | `MEASURED` | `0.0241` | `db-readiness-summary` | Read-only DB verified at Alembic head (0005_experimentation_and_quality). |
| `backend_tests` | `FAILED` | `MEASURED` | `95.0667` | `backend-ruff-check`, `backend-ruff-format-check`, `backend-pytest-log`, `backend-pytest-summary`, `backend-target-integrity` | Backend test validation failed (2 error(s)). |
| `gpu` | `SKIPPED_NO_GPU` | `UNAVAILABLE` | `0.1105` | `gpu-validation-summary` | No NVIDIA GPU attached; GPU validation skipped cleanly. |
| `inference` | `UNAVAILABLE` | `UNAVAILABLE` | `0.1994` | `inference-validation-summary` | Inference service unavailable at http://127.0.0.1:8000; no server was started or modified. |
| `performance` | `PASSED` | `MEASURED` | `0.4838` | `performance-validation-summary` | Validated 0 trace archive(s) and 1 experiment bundle(s) read-only. |
| `evidence_manifest` | `PASSED` | `MEASURED` | `0.3574` | — | Finalized manifest.json (11 artifact(s)). |

## 5. Failure, Block & Warning Explanations

### `environment` (`PASSED` / `MEASURED`)
- **Summary:** Environment verified: Python 3.12.3, target markers present, 9 core packages available.
- **Warning:** Optional GPU packages not installed in CPU profile: ['nvidia-ml-py', 'psutil', 'torch', 'vllm']

### `backend_tests` (`FAILED` / `MEASURED`)
- **Summary:** Backend test validation failed (2 error(s)).
- **Error:** ruff check failed with exit code 1.
- **Error:** ruff format --check failed with exit code 1.

### `gpu` (`SKIPPED_NO_GPU` / `UNAVAILABLE`)
- **Summary:** No NVIDIA GPU attached; GPU validation skipped cleanly.
- **Warning:** PyTorch is not installed in this runtime.
- **Warning:** No NVIDIA GPU attached; GPU checks skipped cleanly (CPU-only runtime).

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
| `env-host-snapshot` | `environment` | `env_snapshot` | `environment/host_snapshot.json` | `1474` | `MEASURED` | `588b9aa439df98a28e640b4bb3bcba6c3511f406b16029bd1e9d0aeebb583f0f` |
| `env-validation-summary` | `environment` | `json_artifact` | `environment/environment_validation.json` | `1212` | `MEASURED` | `e23ef4e90120a681a910fe8a0baa7abfe9a3412ed3713e83c91c0aa511bedd40` |
| `db-readiness-summary` | `database_readiness` | `json_artifact` | `database/db_readiness.json` | `329` | `MEASURED` | `7409f70fb33803111a056a45df42e043e17947ac20fcc6fb4da0ee3de0b1e403` |
| `backend-ruff-check` | `backend_tests` | `command_output` | `backend_tests/ruff_check.log` | `3395` | `MEASURED` | `c8a0e71a0130f08939f4cf943a0e76b6772781743a53064b253b32dd2c26580e` |
| `backend-ruff-format-check` | `backend_tests` | `command_output` | `backend_tests/ruff_format_check.log` | `13355` | `MEASURED` | `15215bcf29c85b7f0882e006be6f4058257a7f45f2637dbd864bff108786fbbd` |
| `backend-pytest-log` | `backend_tests` | `command_output` | `backend_tests/pytest_output.log` | `1378` | `MEASURED` | `6b6b9c31076427be016fb79ca0eef6d617e3d31c631433592e79de6143c257ca` |
| `backend-pytest-summary` | `backend_tests` | `test_report` | `backend_tests/pytest_summary.json` | `224` | `MEASURED` | `e62c468936478f67a43f5503639ca2e3f44ffe0eff159d937a0f66340a25b021` |
| `backend-target-integrity` | `backend_tests` | `integrity_manifest` | `backend_tests/target_integrity.json` | `465` | `MEASURED` | `7c6d167f4c244d96d525208ceac696f95d8509892309014439ee2c57fadf89f2` |
| `gpu-validation-summary` | `gpu` | `json_artifact` | `gpu/gpu_validation.json` | `2230` | `UNAVAILABLE` | `1cb8c511ee952fa2461d54a0cab3f5e30bb4338789fc16cd55688b7760bfefaf` |
| `inference-validation-summary` | `inference` | `json_artifact` | `inference/inference_validation.json` | `944` | `UNAVAILABLE` | `d71b64d49cb02a5558dee3badc2d179c9824bdf168acf2a57994426f9ad486a8` |
| `performance-validation-summary` | `performance` | `json_artifact` | `performance/performance_validation.json` | `2968` | `MEASURED` | `91afe9f5278b886679135cedc25a0d9d2bb6d4ec559c211f7f79cf9d06e800c3` |

## 7. Recommendations

No remediation recommendations generated.
