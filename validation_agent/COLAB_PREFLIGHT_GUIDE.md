# Google Colab First-Run Preflight Integration Guide

> **Scope:** Controlled first-run preflight for `validation_agent/` against the authoritative Google Drive working copy. **Do not** run full static validation, backend tests, inference requests, or GPU benchmarks until the preflight report has been reviewed and explicitly approved.

---

## 1. Expected Colab Directory Layout

| Role | Path | Access |
| --- | --- | --- |
| **Agent source (ephemeral local SSD)** | `/content/aipi_validation_agent/validation_agent/` | Read-only source (never inside Drive target) |
| **Authoritative AIPI working copy** | `/content/drive/MyDrive/AIPI/experiments/stage_2b_new_ncu_importer/working_project_from_backup/` | **Strictly read-only** (SHA-256 verified before & after) |
| **Local temporary staging & caches** | `/tmp/aipi_validation/<run_id>/` | Writable ephemeral staging |
| **Persistent validation evidence** | `/content/drive/MyDrive/AIPI/validation_runs/<run_id>/` | Writable persistent archive (synced atomically) |

---

## 2. Exact Colab Setup & Source Provisioning Commands

### Step 1 — Mount Google Drive (Interactive Notebook Cell)

```python
from google.colab import drive

drive.mount("/content/drive")
```

### Step 2 — Verify Python 3.12 (Read-Only Check)

```bash
python3.12 --version
# Expected: Python 3.12.x (mandatory for this validation cycle)
```

### Step 3 — Provision `validation_agent/` Outside the Authoritative Drive Copy

Use **either** Option A (sparse Git checkout at a pinned commit) or Option B (pre-staged release archive). Neither option touches `working_project_from_backup/`.

**Option A — Isolated sparse checkout into `/content/aipi_validation_agent`:**

```bash
rm -rf /content/aipi_validation_agent
git clone --filter=blob:none --sparse <YOUR_AIPI_REPO_URL> /content/aipi_validation_agent
cd /content/aipi_validation_agent
git sparse-checkout set validation_agent
git checkout <PINNED_COMMIT_SHA>
```

**Option B — Extract versioned archive from Drive into `/content/aipi_validation_agent`:**

```bash
rm -rf /content/aipi_validation_agent
mkdir -p /content/aipi_validation_agent
sha256sum /content/drive/MyDrive/AIPI/validation_agent_releases/validation_agent-<SHA>.tar.gz
tar -xzf /content/drive/MyDrive/AIPI/validation_agent_releases/validation_agent-<SHA>.tar.gz -C /content/aipi_validation_agent
```

### Step 4 — Execute First-Run Preflight (Read-Only, Zero Installs, Zero Benchmarks)

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=/content/aipi_validation_agent \
python3.12 -m validation_agent.colab_entrypoint preflight \
  --profile colab_cpu_py312 \
  --python-executable python3.12
```

*(For a GPU-attached Colab runtime where you also want GPU package compatibility inspected read-only, use `--profile colab_gpu_py312`. Preflight still runs **zero** backend tests, **zero** inference requests, and **zero** GPU benchmarks.)*

---

## 3. Expected Preflight Output & Report Locations

### Expected CLI JSON Output (stdout)

```json
{
  "run_id": "aipi_preflight_YYYYMMDDTHHMMSSZ_<8hex>",
  "overall_status": "PASSED",
  "report_json": "/tmp/aipi_validation/<run_id>/validation_report.json",
  "report_md": "/tmp/aipi_validation/<run_id>/validation_report.md",
  "dependencies_compatible": true,
  "proposed_install_commands": []
}
```

### Persisted Artifacts on Google Drive

When Drive is mounted, `preflight` atomically syncs and SHA-256-verifies all staged artifacts to:

```text
/content/drive/MyDrive/AIPI/validation_runs/<run_id>/
├── preflight/
│   └── dependency_inspection.json
├── environment/
│   ├── host_snapshot.json
│   └── environment_validation.json
├── manifest.json
├── validation_report.json
└── validation_report.md
```

Inspect the persisted report read-only at any time:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=/content/aipi_validation_agent \
python3.12 -m validation_agent.colab_entrypoint report \
  --report /content/drive/MyDrive/AIPI/validation_runs/<run_id>/validation_report.json
```

---

## 4. Preflight vs. Full Static Validation

| Capability | `preflight` (First Run) | `validate --approve-full-static-validation` |
| --- | --- | --- |
| Drive mount & canonical target check | Yes | Yes |
| Agent / target / evidence path separation | Yes | Yes |
| Mandatory Python 3.12 check | Yes | Yes |
| Read-only dependency inspection (`pyproject.toml`, `requirements-gpu.txt`) | Yes (proposes commands only) | Yes |
| Target SHA-256 pre/post integrity check | Yes | Yes (verified after every stage) |
| Read-only SQLite DB readiness (`mode=ro`) | Yes | Yes |
| Backend `ruff` & `pytest` (isolated DB & `/tmp` cache) | **No** | Yes |
| Read-only GPU & vLLM readiness probes | **No** | Yes |
| Read-only existing performance/trace evidence audit | **No** | Yes |
| Live GPU benchmarks / server launch / model downloads | **Never** | **Never** (`static_validation`) |
| Explicit approval required | No (safe first step) | **Yes** (`--approve-full-static-validation`) |

---

## 5. Recovery Instructions

- **Missing Python 3.12 (`overall_status: "BLOCKED"`):**
  Do not override the version check. Select a Python 3.12 Colab runtime or activate an approved Python 3.12 virtual environment (stored under `/content/`, never inside Drive `working_project_from_backup/`), then pass `--python-executable /path/to/python3.12`.
- **Unmounted Google Drive (`overall_status: "BLOCKED"`):**
  Run `from google.colab import drive; drive.mount("/content/drive")` in a notebook cell, confirm `ls /content/drive/MyDrive/AIPI`, and re-run `preflight` with a new run ID.
- **Incompatible or Missing Dependencies (`dependencies_compatible: false`):**
  Review `proposed_install_commands` in stdout or `preflight/dependency_inspection.json`. Only after explicit human approval, execute the exact proposed command in an isolated Colab Python 3.12 environment (never inside the authoritative Drive project), then re-run `preflight`.
- **Missing Project Markers (`AGENTS.md`, `backend/pyproject.toml`, `backend/alembic.ini`, `scripts/capture_real_gpu.py`):**
  Verify `/content/drive/MyDrive/AIPI/experiments/stage_2b_new_ncu_importer/working_project_from_backup/` was not moved, renamed, or partially synced in Google Drive. Do not run `validate` until all markers are present.
- **Investigating Any Blocked/Failed Preflight Stage (Read-Only):**
  ```bash
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=/content/aipi_validation_agent \
  python3.12 -m validation_agent.colab_entrypoint investigate \
    --report /content/drive/MyDrive/AIPI/validation_runs/<run_id>/validation_report.json \
    --evidence-dir /content/drive/MyDrive/AIPI/validation_runs/<run_id> \
    --output-dir /content/drive/MyDrive/AIPI/validation_runs/<run_id>
  ```
