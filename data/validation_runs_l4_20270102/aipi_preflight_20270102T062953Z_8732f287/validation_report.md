# AIPI Validation Report — `aipi_preflight_20270102T062953Z_8732f287`

> **Hardware Validation Verdict:** `CPU_ONLY_VERIFIED_NO_GPU` — CPU-ONLY VALIDATION ONLY — No physical NVIDIA GPU was attached; GPU/inference/hardware claims are UNAVAILABLE.
> **Honesty Statement:** First-run preflight only; backend tests, inference checks, and GPU benchmarks were NOT executed. Explicit user approval is required before full static validation.

## 1. Execution Summary

| Field | Value |
| --- | --- |
| Run ID | `aipi_preflight_20270102T062953Z_8732f287` |
| Profile | `colab_cpu_py312` |
| Execution Mode | `read_only` |
| Overall Status | `FAILED` |
| Hardware Verdict | `CPU_ONLY_VERIFIED_NO_GPU` |
| Started At (UTC) | `2027-01-02T06:29:53.695648+00:00` |
| Completed At (UTC) | `2027-01-02T06:31:32.563745+00:00` |
| Total Duration | `98.868 s` |
| Schema Version | `1.0.0` |

## 2. Environment Details

- **Agent Source Root:** `/content/aipi_validation_agent`
- **Authoritative Target Project Root:** `/content/drive/MyDrive/AIPI/experiments/stage_2b_new_ncu_importer/working_project_from_backup`
- **Persistent Evidence Output Dir:** `/tmp/aipi_validation/aipi_preflight_20270102T062953Z_8732f287`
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
| `bootstrap` | `NEEDS_REVIEW` | `MEASURED` | `0.01` | `preflight-dependency-inspection` | First-run preflight dependency inspection complete (no installs performed). |
| `environment` | `FAILED` | `MEASURED` | `7.989` | `env-host-snapshot`, `env-validation-summary` | Environment validation failed (1 error(s)). |

## 5. Failure, Block & Warning Explanations

### `bootstrap` (`NEEDS_REVIEW` / `MEASURED`)
- **Summary:** First-run preflight dependency inspection complete (no installs performed).
- **Warning:** Missing dependencies require explicit user approval before installation.

### `environment` (`FAILED` / `MEASURED`)
- **Summary:** Environment validation failed (1 error(s)).
- **Error:** Missing required core backend packages: ['alembic', 'fastapi', 'pydantic-settings', 'pytest', 'ruff', 'sqlalchemy', 'uvicorn']
- **Warning:** Optional GPU packages not installed in CPU profile: ['nvidia-ml-py', 'psutil', 'torch', 'vllm']

## 6. Evidence References & SHA-256 Hashes

| Evidence ID | Stage | Kind | Relative Path | Size (B) | Provenance | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| `preflight-dependency-inspection` | `bootstrap` | `json_artifact` | `preflight/dependency_inspection.json` | `1404` | `MEASURED` | `07fe849fb17f85b6c72edde49267e46f62fcdfe63ab562fea7e9f875eefdb6f8` |
| `env-host-snapshot` | `environment` | `env_snapshot` | `environment/host_snapshot.json` | `1474` | `MEASURED` | `ad9ff72526ecf85f175047d95424c0dba53d503fad06718dfe36ebd20fe363bc` |
| `env-validation-summary` | `environment` | `json_artifact` | `environment/environment_validation.json` | `1184` | `MEASURED` | `b7a9161fb6ff940331c51a2fcbfd643e9a156904caf95c0fde6db941ec935245` |

## 7. Recommendations

No remediation recommendations generated.
