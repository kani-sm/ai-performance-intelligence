# AIPI Validation Report — `aipi_preflight_20270102T071912Z_b78c0017`

> **Hardware Validation Verdict:** `CPU_ONLY_VERIFIED_NO_GPU` — CPU-ONLY VALIDATION ONLY — No physical NVIDIA GPU was attached; GPU/inference/hardware claims are UNAVAILABLE.
> **Honesty Statement:** First-run preflight only; backend tests, inference checks, and GPU benchmarks were NOT executed. Explicit user approval is required before full static validation.

## 1. Execution Summary

| Field | Value |
| --- | --- |
| Run ID | `aipi_preflight_20270102T071912Z_b78c0017` |
| Profile | `colab_gpu_py312` |
| Execution Mode | `read_only` |
| Overall Status | `PASSED` |
| Hardware Verdict | `CPU_ONLY_VERIFIED_NO_GPU` |
| Started At (UTC) | `2027-01-02T07:19:12.180391+00:00` |
| Completed At (UTC) | `2027-01-02T07:22:10.783541+00:00` |
| Total Duration | `178.603 s` |
| Schema Version | `1.0.0` |

## 2. Environment Details

- **Agent Source Root:** `/content/aipi_validation_agent`
- **Authoritative Target Project Root:** `/content/drive/MyDrive/AIPI/experiments/stage_2b_new_ncu_importer/working_project_from_backup`
- **Persistent Evidence Output Dir:** `/tmp/aipi_validation/aipi_preflight_20270102T071912Z_b78c0017`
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
| `environment` | `PASSED` | `MEASURED` | `13.5557` | `env-host-snapshot`, `env-validation-summary` | Environment verified: Python 3.12.3, target markers present, 9 core packages available. |

## 5. Failure, Block & Warning Explanations

No failures, blocks, or warnings reported.
## 6. Evidence References & SHA-256 Hashes

| Evidence ID | Stage | Kind | Relative Path | Size (B) | Provenance | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| `preflight-dependency-inspection` | `bootstrap` | `json_artifact` | `preflight/dependency_inspection.json` | `994` | `MEASURED` | `84b09634060e453e5e8d492f7aa1128fbeadeb056223d9a90eb87a5077aa1851` |
| `env-host-snapshot` | `environment` | `env_snapshot` | `environment/host_snapshot.json` | `2291` | `MEASURED` | `a7f8a822d9828a1411d65f13107f0b625a455e8548fd976d076ff989084b60ef` |
| `env-validation-summary` | `environment` | `json_artifact` | `environment/environment_validation.json` | `1228` | `MEASURED` | `37243c0bb72a6e37261e65e799517df773e5f843e1bca820f24b00bda497a84d` |

## 7. Recommendations

No remediation recommendations generated.
