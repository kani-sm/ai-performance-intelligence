# AIPI Validation Agent (`validation_agent/`)

> **Status:** Stage 6 Implemented — Read-Only Failure Investigation Agent & Safe Google Colab Entrypoint (all 6 stages implemented; ready for Stage 6 review).
>
> **Governing Rules:** All work in this module strictly follows [AGENTS.md](../AGENTS.md), including provenance honesty (`MEASURED`, `SIMULATED`, `ESTIMATED`, `THEORETICAL`, `UNAVAILABLE`), physical metric semantics, explicit GPU co-location verification, statistical rigor, and experiment safety.

---

## 1. Purpose

`validation_agent/` is an independent, read-only autonomous validation module for **AI Performance Intelligence (AIPI)**. It orchestrates structured verification of an AIPI working copy—specifically targeting Google Colab runtimes (both CPU-only and NVIDIA GPU runtimes) backed by Google Drive persistence—without modifying application code, tests, dependencies, databases, or historical baselines.

### Strict Path & Role Separation

The validation agent enforces a hard four-way separation of paths (validated mechanically by `ValidationProfileConfig` and `WriteFence`):

| Role | Canonical Colab Path | Access Mode |
| --- | --- | --- |
| **Agent source code** | `/content/aipi_validation_agent` *(provisioned outside Drive working copy)* | Read-only execution source |
| **Authoritative AIPI working directory** | `/content/drive/MyDrive/AIPI/experiments/stage_2b_new_ncu_importer/working_project_from_backup/` | **Strictly read-only** (verified by SHA-256 pre/post snapshots) |
| **Persistent validation evidence** | `/content/drive/MyDrive/AIPI/validation_runs/` | Writable output root (inside timestamped `<run_id>/`) |
| **Ephemeral local staging** | `/tmp/aipi_validation/` | Writable local fast staging synced to Drive |

The agent **never** assumes its own source directory is the project being validated.

---

## 2. Making Agent Source Available in Google Colab (Reproducible, Zero Target Mutation)

To run `validation_agent/` in Colab without ever copying files into or modifying the authoritative Drive working directory:

1. **Option A — Isolated sparse checkout (recommended):**
   Clone only `validation_agent/` from the AIPI Git repository into Colab's ephemeral local filesystem (`/content/aipi_validation_agent`) at a pinned commit SHA, leaving `/content/drive/MyDrive/AIPI/experiments/.../working_project_from_backup/` completely untouched.
2. **Option B — Versioned Drive archive:**
   Store a read-only release tarball (e.g., `/content/drive/MyDrive/AIPI/validation_agent_releases/validation_agent-<sha>.tar.gz`) and extract it into `/content/aipi_validation_agent` at runtime, verifying its SHA-256 digest before importing.

In both modes, `PYTHONPATH=/content/aipi_validation_agent` runs the agent from `/content/aipi_validation_agent` while passing `--target-project-root /content/drive/MyDrive/AIPI/experiments/stage_2b_new_ncu_importer/working_project_from_backup` and `--evidence-root /content/drive/MyDrive/AIPI/validation_runs`.

---

## 3. Safety Boundaries (Non-Negotiable)

The validation agent is strictly an **observer, verifier, investigator, and advisor**. It must **never**:

- Modify existing application source code (`backend/`, `frontend/`, `deployment/`, `scripts/`).
- Automatically edit or fix failing tests.
- Install, upgrade, or change dependency versions without explicit user approval.
- Write to or migrate persistent databases (such as `backend/ai_perf_intel.db`) without explicit user approval.
- Run `git commit`, `git push`, or other repository-mutating Git operations.
- Deploy services or silently restart/terminate unmanaged external inference servers.
- Overwrite existing benchmark baselines (`artifacts/colab_experiments/`, `data/traces/`).
- Fabricate missing metrics or present CPU/synthetic results as real NVIDIA GPU validation.

---

## 4. Current Module Layout (Stages 1–2)

```text
validation_agent/
├── __init__.py
├── colab_entrypoint.py             # Safe Colab CLI/notebook entrypoint (preflight, validate, investigate, report, resume)
├── agents/
│   ├── __init__.py
│   └── investigator.py             # Read-only FailureInvestigator (CONFIRMED/LIKELY/POSSIBLE/UNRESOLVED findings)
├── config/
│   ├── __init__.py
│   ├── schema.py                   # ValidationProfileConfig, SafetyPolicyConfig, path separation
│   ├── profiles.py                 # Built-in & JSON profile loader
│   ├── colab_cpu_py312.json        # Python 3.12 CPU-only Colab profile
│   └── colab_gpu_py312.json        # Python 3.12 GPU-enabled Colab profile (default read-only)
├── evidence/
│   ├── __init__.py
│   ├── integrity.py                # Deterministic SHA-256 pre/post target verifier + symlink metadata
│   ├── collector.py                # Secret-scanned evidence collector & immutable SHA-256 manifests
│   ├── sync.py                     # Local staging -> atomic Google Drive sync with checksum verification
│   └── checkpoint.py               # Tamper-evident checkpoints & strict GPU/target/Python resume checks
├── orchestrator/
│   ├── __init__.py
│   ├── approval.py                 # Per-run live execution approval gate & execution plan contract
│   ├── contracts.py                # Stage/status, provenance, evidence, and report schemas
│   ├── dag.py                      # Deterministic 9-stage ValidationOrchestrator DAG & resume logic
│   └── safety.py                   # Secret redaction, WriteFence, CommandAllowlist, SafeSubprocessRunner
├── reporting/
│   ├── __init__.py
│   └── generator.py                # Secret-checked validation_report.json & validation_report.md writer
├── tests/
│   ├── __init__.py
│   ├── test_backend_test_validator.py
│   ├── test_checkpoint_and_sync.py
│   ├── test_colab_entrypoint.py
│   ├── test_config_profiles.py
│   ├── test_contracts_and_evidence.py
│   ├── test_environment_validator.py
│   ├── test_evidence_collector.py
│   ├── test_failure_investigator.py
│   ├── test_gpu_validator.py
│   ├── test_inference_validator.py
│   ├── test_integrity.py
│   ├── test_orchestrator_dag.py
│   ├── test_performance_validator.py
│   ├── test_process_tree.py
│   ├── test_reporting.py
│   └── test_safety_guardrails.py
├── validators/
│   ├── __init__.py
│   ├── base.py                     # Shared ValidatorContext & Validator protocol
│   ├── environment.py              # Drive mount, Python 3.12, packages, read-only DB & host snapshot
│   ├── backend_tests.py            # Read-only ruff + isolated pytest + pre/post target integrity gate
│   ├── gpu.py                      # GPU discovery, NVML/PyTorch CUDA, model-fit, ncu permission probe
│   ├── inference.py                # Strictly read-only vLLM probe & fail-closed co-location validator
│   ├── performance.py              # Read-only audit of benchmark, trace, manifest & profiler evidence
│   └── process_tree.py             # Read-only vLLM parent-to-child PID expansion for co-location
└── README.md
```

---

## 5. Running Stage 1 Agent Self-Tests

Run only the isolated `validation_agent` self-tests (without touching the AIPI backend suite or persistent DB):

```powershell
# From repository root (using existing backend venv — no new packages installed)
backend\.venv\Scripts\python.exe -m pytest validation_agent/tests -v
backend\.venv\Scripts\ruff.exe check validation_agent
```

---

## 6. Colab First-Run Workflow (Safe Preflight First)

```bash
# Step 1: Safe first-run preflight (Drive mount, Python 3.12, dependency inspection, target SHA-256)
PYTHONPATH=/content/aipi_validation_agent python3.12 -m validation_agent.colab_entrypoint preflight --profile colab_cpu_py312

# Step 2: Only after reviewing preflight report and approving full static validation
PYTHONPATH=/content/aipi_validation_agent python3.12 -m validation_agent.colab_entrypoint validate --profile colab_cpu_py312 --approve-full-static-validation

# Step 3: Investigate any failed/blocked stages (strictly read-only)
PYTHONPATH=/content/aipi_validation_agent python3.12 -m validation_agent.colab_entrypoint investigate --report <path/to/validation_report.json> --evidence-dir <run_dir> --output-dir <run_dir>
```
