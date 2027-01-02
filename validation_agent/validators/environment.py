"""Environment Validator: Drive mount, Python 3.12, packages, read-only DB & host snapshot."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import re
import shutil
import sqlite3
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from validation_agent.evidence.integrity import capture_directory_snapshot
from validation_agent.orchestrator.contracts import (
    EvidenceKind,
    ProvenanceTag,
    StageResult,
    ValidationStageId,
    ValidationStatus,
)
from validation_agent.orchestrator.safety import PathSafetyError
from validation_agent.validators.base import ValidatorContext

EXPECTED_PROJECT_MARKERS: tuple[str, ...] = (
    "AGENTS.md",
    "backend/pyproject.toml",
    "backend/alembic.ini",
    "scripts/capture_real_gpu.py",
)

CORE_BACKEND_PACKAGES: tuple[str, ...] = (
    "fastapi",
    "uvicorn",
    "pydantic",
    "pydantic-settings",
    "sqlalchemy",
    "alembic",
    "httpx",
    "pytest",
    "ruff",
)

OPTIONAL_GPU_PACKAGES: tuple[str, ...] = (
    "nvidia-ml-py",
    "psutil",
    "torch",
    "vllm",
)

EXPECTED_APPLICATION_TABLES: tuple[str, ...] = (
    "model_specs",
    "hardware_profiles",
    "workloads",
    "benchmark_runs",
    "metric_samples",
    "bottleneck_findings",
    "experiment_comparisons",
    "optimization_recommendations",
    "optimization_experiments",
    "quality_evaluations",
    "optimization_outcomes",
)

_PY_VERSION_RE = re.compile(r"Python\s+(\d+)\.(\d+)\.(\d+)")
_REVISION_RE = re.compile(
    r"""^revision(?:\s*:\s*[^=]+)?\s*=\s*['"]([^'"]+)['"]""", re.MULTILINE
)
_DOWN_REVISION_RE = re.compile(
    r"""^down_revision(?:\s*:\s*[^=]+)?\s*=\s*(None|['"][^'"]+['"])""",
    re.MULTILINE,
)


def _default_package_version(package_name: str) -> str | None:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _parse_python_version_output(
    text: str,
) -> tuple[str | None, tuple[int, int] | None]:
    match = _PY_VERSION_RE.search(text)
    if not match:
        return None, None
    major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3))
    return f"{major}.{minor}.{patch}", (major, minor)


def _discover_expected_alembic_heads(alembic_versions_dir: Path) -> list[str]:
    """Read Alembic migration files read-only to identify expected head revision(s)."""
    if not alembic_versions_dir.is_dir():
        return []
    revisions: set[str] = set()
    referenced_parents: set[str] = set()
    for py_file in sorted(alembic_versions_dir.glob("*.py")):
        if py_file.name == "__init__.py":
            continue
        text = py_file.read_text(encoding="utf-8", errors="replace")
        rev_match = _REVISION_RE.search(text)
        if not rev_match:
            continue
        rev = rev_match.group(1).strip()
        revisions.add(rev)
        down_match = _DOWN_REVISION_RE.search(text)
        if down_match:
            raw_down = down_match.group(1).strip()
            if raw_down != "None":
                referenced_parents.add(raw_down.strip("'\""))
    return sorted(revisions - referenced_parents)


def inspect_sqlite_read_only(
    db_path: Path,
    *,
    alembic_versions_dir: Path,
) -> dict[str, Any]:
    """Inspect an existing SQLite DB using ``mode=ro`` URI without creating or mutating it."""
    expected_heads = _discover_expected_alembic_heads(alembic_versions_dir)
    if not db_path.is_file():
        return {
            "database_present": False,
            "status": "UNAVAILABLE",
            "provenance": ProvenanceTag.UNAVAILABLE.value,
            "expected_heads": expected_heads,
            "current_revision": None,
            "schema_at_head": False,
            "missing_tables": list(EXPECTED_APPLICATION_TABLES),
            "issues": ["database_file_not_present"],
        }

    issues: list[str] = []
    present_tables: set[str] = set()
    current_revision: str | None = None
    alembic_present = False
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"

    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        try:
            conn.execute("SELECT 1").fetchone()
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            present_tables = {str(row[0]) for row in rows}
            alembic_present = "alembic_version" in present_tables
            if alembic_present:
                rev_rows = conn.execute(
                    "SELECT version_num FROM alembic_version"
                ).fetchall()
                if len(rev_rows) == 1:
                    current_revision = str(rev_rows[0][0])
                elif len(rev_rows) == 0:
                    issues.append("alembic_version_empty")
                else:
                    issues.append("multiple_alembic_revisions_in_db")
            else:
                issues.append("alembic_version_table_missing")
        finally:
            conn.close()
    except sqlite3.Error as exc:
        issues.append(f"sqlite_readonly_error:{type(exc).__name__}")
        return {
            "database_present": True,
            "status": "FAILED",
            "provenance": ProvenanceTag.MEASURED.value,
            "expected_heads": expected_heads,
            "current_revision": None,
            "schema_at_head": False,
            "missing_tables": list(EXPECTED_APPLICATION_TABLES),
            "issues": issues,
        }

    missing_tables = [t for t in EXPECTED_APPLICATION_TABLES if t not in present_tables]
    if missing_tables:
        issues.append(f"missing_tables:{','.join(missing_tables)}")

    schema_at_head = False
    if len(expected_heads) == 1 and current_revision == expected_heads[0]:
        schema_at_head = True
    elif len(expected_heads) != 1:
        issues.append(f"unexpected_alembic_head_count:{len(expected_heads)}")
    elif current_revision is not None:
        issues.append(
            f"alembic_revision_mismatch:current={current_revision},expected={expected_heads[0]}"
        )

    return {
        "database_present": True,
        "status": "READY" if not issues else "NOT_READY",
        "provenance": ProvenanceTag.MEASURED.value,
        "expected_heads": expected_heads,
        "current_revision": current_revision,
        "schema_at_head": schema_at_head,
        "present_table_count": len(
            [t for t in EXPECTED_APPLICATION_TABLES if t in present_tables]
        ),
        "expected_table_count": len(EXPECTED_APPLICATION_TABLES),
        "missing_tables": missing_tables,
        "issues": issues,
    }


def _fallback_host_snapshot(
    target_root: Path, python_version: str | None
) -> dict[str, Any]:
    try:
        usage = shutil.disk_usage(target_root)
        storage: dict[str, Any] = {
            "total_gb": round(usage.total / (1024**3), 3),
            "free_gb": round(usage.free / (1024**3), 3),
            "provenance": ProvenanceTag.MEASURED.value,
        }
    except OSError:
        storage = {
            "total_gb": None,
            "free_gb": None,
            "provenance": ProvenanceTag.UNAVAILABLE.value,
        }

    return {
        "captured_at": datetime.now(UTC).isoformat(),
        "source": "validation_agent_fallback",
        "host": {
            "os": platform.system(),
            "os_release": platform.release(),
            "machine": platform.machine(),
            "cpu_count_logical": os.cpu_count(),
        },
        "software": {"python_version": python_version},
        "storage": storage,
    }


class EnvironmentValidator:
    """Read-only validator for Drive mount, target layout, Python 3.12, packages, and DB."""

    stage_id = ValidationStageId.ENVIRONMENT

    def __init__(
        self,
        *,
        package_version_resolver: Callable[[str], str | None] | None = None,
    ) -> None:
        self._resolve_pkg = package_version_resolver or _default_package_version

    def run(self, context: ValidatorContext) -> StageResult:
        """Execute read-only environment validation and persist evidence artifacts."""
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()
        errors: list[str] = []
        warnings: list[str] = []
        evidence_ids: list[str] = []
        blocked = False

        # 1. Drive mount check (when required by profile).
        drive_root = Path(context.profile.drive_mount_root)
        drive_mounted = drive_root.exists() and drive_root.is_dir()
        if context.profile.require_drive_mount and not drive_mounted:
            blocked = True
            errors.append(
                f"Google Drive mount root not found: {context.profile.drive_mount_root}"
            )

        # 2. Authoritative target working directory & marker check.
        target_valid = False
        missing_markers: list[str] = []
        target_digest: str | None = None
        target_file_count = 0
        try:
            resolved_target = context.write_fence.validate_read_only_target(
                context.target_project_root
            )
            target_valid = True
            for marker in EXPECTED_PROJECT_MARKERS:
                if not (resolved_target / marker).exists():
                    missing_markers.append(marker)
            if missing_markers:
                errors.append(
                    f"Target project missing required AIPI markers: {missing_markers}"
                )
            snap = capture_directory_snapshot(resolved_target)
            target_digest = snap.aggregate_sha256
            target_file_count = snap.file_count
        except PathSafetyError as exc:
            blocked = True
            errors.append(f"Target project validation failed: {exc}")

        # 3. Mandatory Python version check (e.g. Python 3.12).
        py_res = context.runner.run(
            [context.python_executable, "--version"], timeout_s=15.0
        )
        py_raw_out = (py_res.stdout_redacted + "\n" + py_res.stderr_redacted).strip()
        py_version_str, py_major_minor = _parse_python_version_output(py_raw_out)
        required_mm = context.profile.required_python_major_minor
        python_compatible = py_major_minor == required_mm
        if py_res.returncode != 0 or py_major_minor is None:
            blocked = True
            errors.append(
                f"Failed to determine Python version from {context.python_executable!r}."
            )
        elif not python_compatible:
            blocked = True
            errors.append(
                f"Python {required_mm[0]}.{required_mm[1]} is mandatory, "
                f"but detected {py_version_str!r}. Do not auto-install; prepare a Python "
                f"{required_mm[0]}.{required_mm[1]} runtime."
            )

        # 4. Read-only package inventory (never installs or upgrades packages).
        core_packages = {pkg: self._resolve_pkg(pkg) for pkg in CORE_BACKEND_PACKAGES}
        missing_core = sorted(pkg for pkg, ver in core_packages.items() if ver is None)
        if missing_core:
            errors.append(f"Missing required core backend packages: {missing_core}")

        gpu_packages = {pkg: self._resolve_pkg(pkg) for pkg in OPTIONAL_GPU_PACKAGES}
        missing_gpu_pkgs = sorted(
            pkg for pkg, ver in gpu_packages.items() if ver is None
        )
        if missing_gpu_pkgs:
            if context.profile.require_gpu:
                errors.append(
                    f"Missing GPU profile packages (require_gpu=True): {missing_gpu_pkgs}"
                )
            else:
                warnings.append(
                    f"Optional GPU packages not installed in CPU profile: {missing_gpu_pkgs}"
                )

        # 5. Read-only persistent SQLite DB readiness check.
        db_report: dict[str, Any]
        if target_valid:
            db_path = context.target_project_root / "backend" / "ai_perf_intel.db"
            alembic_dir = (
                context.target_project_root / "backend" / "alembic" / "versions"
            )
            db_report = inspect_sqlite_read_only(
                db_path, alembic_versions_dir=alembic_dir
            )
            if db_report["database_present"] and db_report["status"] != "READY":
                errors.append(
                    f"Read-only DB schema readiness check failed: {db_report['issues']}"
                )
            elif not db_report["database_present"]:
                warnings.append(
                    "Persistent backend/ai_perf_intel.db not present in target (UNAVAILABLE)."
                )
        else:
            db_report = {
                "database_present": False,
                "status": "UNAVAILABLE",
                "provenance": ProvenanceTag.UNAVAILABLE.value,
                "issues": ["target_project_unavailable"],
            }

        # 6. Host environment snapshot (reuse capture_env_snapshot.py when present).
        host_snapshot: dict[str, Any]
        snapshot_script = (
            context.target_project_root
            / "deployment"
            / "gpu"
            / "capture_env_snapshot.py"
        )
        if target_valid and snapshot_script.is_file():
            staged_snap = context.write_fence.resolve_writable_child(
                context.staging_run_dir, "environment/_raw_host_snapshot.json"
            )
            snap_res = context.runner.run(
                [
                    context.python_executable,
                    str(snapshot_script),
                    "--output",
                    str(staged_snap),
                    "--storage-path",
                    str(context.target_project_root),
                ],
                timeout_s=30.0,
            )
            if snap_res.returncode == 0 and staged_snap.is_file():
                try:
                    host_snapshot = json.loads(staged_snap.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    warnings.append(
                        "capture_env_snapshot.py output was not valid JSON; using fallback."
                    )
                    host_snapshot = _fallback_host_snapshot(
                        context.target_project_root, py_version_str
                    )
                finally:
                    staged_snap.unlink(missing_ok=True)
            else:
                warnings.append(
                    "capture_env_snapshot.py failed or timed out; recorded fallback host snapshot."
                )
                host_snapshot = _fallback_host_snapshot(
                    context.target_project_root, py_version_str
                )
        else:
            host_snapshot = _fallback_host_snapshot(
                context.target_project_root
                if target_valid
                else context.staging_run_dir,
                py_version_str,
            )

        ev_snap = context.evidence_collector.collect_json(
            stage_id=self.stage_id,
            kind=EvidenceKind.ENV_SNAPSHOT,
            relative_path="environment/host_snapshot.json",
            payload=host_snapshot,
            provenance=ProvenanceTag.MEASURED,
            evidence_id="env-host-snapshot",
        )
        evidence_ids.append(ev_snap.evidence_id)

        summary_payload = {
            "drive_mount_required": context.profile.require_drive_mount,
            "drive_mounted": drive_mounted,
            "target_valid": target_valid,
            "target_project_root": context.target_project_root.as_posix(),
            "target_file_count": target_file_count,
            "target_project_digest": target_digest,
            "missing_markers": missing_markers,
            "python_version": py_version_str,
            "required_python_major_minor": list(required_mm),
            "python_compatible": python_compatible,
            "core_packages": core_packages,
            "gpu_packages": gpu_packages,
            "database_readiness": db_report,
        }
        ev_summary = context.evidence_collector.collect_json(
            stage_id=self.stage_id,
            kind=EvidenceKind.JSON_ARTIFACT,
            relative_path="environment/environment_validation.json",
            payload=summary_payload,
            provenance=ProvenanceTag.MEASURED,
            evidence_id="env-validation-summary",
        )
        evidence_ids.append(ev_summary.evidence_id)

        if blocked:
            status = ValidationStatus.BLOCKED
            summary_msg = (
                f"Environment validation blocked ({len(errors)} blocking issue(s))."
            )
        elif errors:
            status = ValidationStatus.FAILED
            summary_msg = f"Environment validation failed ({len(errors)} error(s))."
        else:
            status = ValidationStatus.PASSED
            summary_msg = (
                f"Environment verified: Python {py_version_str}, target markers present, "
                f"{len(CORE_BACKEND_PACKAGES)} core packages available."
            )

        completed_at = datetime.now(UTC)
        return StageResult(
            stage_id=self.stage_id,
            status=status,
            provenance=ProvenanceTag.MEASURED,
            started_at=started_at,
            completed_at=completed_at,
            duration_s=round(time.perf_counter() - t0, 4),
            summary=summary_msg,
            evidence_ids=evidence_ids,
            warnings=warnings,
            errors=errors,
            details=summary_payload,
        )
