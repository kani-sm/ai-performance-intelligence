# AIPI Validation Report — `aipi_preflight_20270102T063706Z_5126cfa6`

> **Hardware Validation Verdict:** `CPU_ONLY_VERIFIED_NO_GPU` — CPU-ONLY VALIDATION ONLY — No physical NVIDIA GPU was attached; GPU/inference/hardware claims are UNAVAILABLE.
> **Honesty Statement:** First-run preflight only; backend tests, inference checks, and GPU benchmarks were NOT executed. Explicit user approval is required before full static validation.

## 1. Execution Summary

| Field | Value |
| --- | --- |
| Run ID | `aipi_preflight_20270102T063706Z_5126cfa6` |
| Profile | `colab_cpu_py312` |
| Execution Mode | `read_only` |
| Overall Status | `PASSED` |
| Hardware Verdict | `CPU_ONLY_VERIFIED_NO_GPU` |
| Started At (UTC) | `2027-01-02T06:37:06.738358+00:00` |
| Completed At (UTC) | `2027-01-02T06:37:28.296781+00:00` |
| Total Duration | `21.558 s` |
| Schema Version | `1.0.0` |

## 2. Environment Details

- **Agent Source Root:** `/content/aipi_validation_agent`
- **Authoritative Target Project Root:** `/content/drive/MyDrive/AIPI/experiments/stage_2b_new_ncu_importer/working_project_from_backup`
- **Persistent Evidence Output Dir:** `/tmp/aipi_validation/aipi_preflight_20270102T063706Z_5126cfa6`
- **Python Version:** `3.12.3`
- **canonical_agent_root:** `/content/aipi_validation_agent`
- **canonical_evidence_root:** `/content/drive/MyDrive/AIPI/validation_runs`
- **canonical_target:** `/content/drive/MyDrive/AIPI/experiments/stage_2b_new_ncu_importer/working_project_from_backup`
- **entrypoint_command:** `preflight`
- **full_static_validation_approved:** `False`
- **local_staging_root:** `/tmp/aipi_validation`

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
| `bootstrap` | `PASSED` | `MEASURED` | `0.01` | `preflight-dependency-inspection` | First-run preflight dependency inspection complete (no installs performed). |
| `environment` | `PASSED` | `MEASURED` | `5.8256` | `env-host-snapshot`, `env-validation-summary` | Environment verified: Python 3.12.3, target markers present, 9 core packages available. |

## 5. Failure, Block & Warning Explanations

### `environment` (`PASSED` / `MEASURED`)
- **Summary:** Environment verified: Python 3.12.3, target markers present, 9 core packages available.
- **Warning:** Optional GPU packages not installed in CPU profile: ['nvidia-ml-py', 'psutil', 'torch', 'vllm']

## 6. Evidence References & SHA-256 Hashes

| Evidence ID | Stage | Kind | Relative Path | Size (B) | Provenance | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| `preflight-dependency-inspection` | `bootstrap` | `json_artifact` | `preflight/dependency_inspection.json` | `1054` | `MEASURED` | `ff989879e1ffaac9ffb6e7866a96fd8902d3d8a463ca4e8a026b170d7ec2fe2b` |
| `env-host-snapshot` | `environment` | `env_snapshot` | `environment/host_snapshot.json` | `1474` | `MEASURED` | `8d26d803db5dcca359a52e523aed2a6d862d14005d9a9916290d69f1a5421566` |
| `env-validation-summary` | `environment` | `json_artifact` | `environment/environment_validation.json` | `1212` | `MEASURED` | `e23ef4e90120a681a910fe8a0baa7abfe9a3412ed3713e83c91c0aa511bedd40` |

## 7. Recommendations

No remediation recommendations generated.
