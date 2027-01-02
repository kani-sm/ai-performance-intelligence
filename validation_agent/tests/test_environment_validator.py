"""Isolated unit tests for Stage 3 EnvironmentValidator."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path

from validation_agent.config.schema import (
    AgentDistributionMode,
    AgentSourceDistribution,
    EnvironmentType,
    ValidationProfileConfig,
)
from validation_agent.evidence.collector import EvidenceCollector, compute_sha256_file
from validation_agent.orchestrator.contracts import ProvenanceTag, ValidationStatus
from validation_agent.orchestrator.safety import (
    CommandExecutionResult,
    SafeSubprocessRunner,
    WriteFence,
)
from validation_agent.validators.base import ValidatorContext
from validation_agent.validators.environment import (
    CORE_BACKEND_PACKAGES,
    EXPECTED_APPLICATION_TABLES,
    EnvironmentValidator,
)


class _StubRunner(SafeSubprocessRunner):
    """Deterministic SafeSubprocessRunner stub for Python version & snapshot probes."""

    def __init__(self, python_version_stdout: str = "Python 3.12.3\n") -> None:
        super().__init__()
        self.python_version_stdout = python_version_stdout
        self.calls: list[list[str]] = []

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None = None,
        timeout_s: float | None = None,
        extra_env: Mapping[str, str] | None = None,
    ) -> CommandExecutionResult:
        validated = self.allowlist.validate(argv)
        self.calls.append(validated)
        if "--version" in validated:
            return CommandExecutionResult(
                argv_redacted=validated,
                returncode=0,
                duration_s=0.01,
                stdout_redacted=self.python_version_stdout,
                stderr_redacted="",
                provenance=ProvenanceTag.MEASURED,
            )
        return CommandExecutionResult(
            argv_redacted=validated,
            returncode=0,
            duration_s=0.01,
            stdout_redacted="ok\n",
            stderr_redacted="",
            provenance=ProvenanceTag.MEASURED,
        )


def _seed_target_project(
    root: Path,
    *,
    create_db: bool = True,
    db_revision: str = "0005_experimentation_and_quality",
    include_all_tables: bool = True,
) -> Path:
    (root / "backend" / "alembic" / "versions").mkdir(parents=True)
    (root / "scripts").mkdir(parents=True)
    (root / "AGENTS.md").write_text("# AGENTS\n", encoding="utf-8")
    (root / "backend" / "pyproject.toml").write_text(
        "[project]\nname='aipi'\n", encoding="utf-8"
    )
    (root / "backend" / "alembic.ini").write_text("[alembic]\n", encoding="utf-8")
    (root / "scripts" / "capture_real_gpu.py").write_text(
        "# script\n", encoding="utf-8"
    )
    (root / "backend" / "alembic" / "versions" / "0005_exp.py").write_text(
        'revision = "0005_experimentation_and_quality"\ndown_revision = None\n',
        encoding="utf-8",
    )

    db_path = root / "backend" / "ai_perf_intel.db"
    if create_db:
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "CREATE TABLE alembic_version (version_num VARCHAR(64) NOT NULL)"
            )
            conn.execute(
                "INSERT INTO alembic_version (version_num) VALUES (?)", (db_revision,)
            )
            tables = (
                EXPECTED_APPLICATION_TABLES
                if include_all_tables
                else EXPECTED_APPLICATION_TABLES[:3]
            )
            for table in tables:
                conn.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY)")
            conn.commit()
        finally:
            conn.close()
    return db_path


def _build_context(
    tmp_path: Path,
    *,
    require_drive_mount: bool = True,
    create_drive_mount: bool = True,
    require_gpu: bool = False,
    runner: SafeSubprocessRunner | None = None,
    create_db: bool = True,
    db_revision: str = "0005_experimentation_and_quality",
    include_all_tables: bool = True,
) -> tuple[ValidatorContext, Path]:
    drive_root = tmp_path / "drive_root"
    if create_drive_mount:
        drive_root.mkdir(parents=True, exist_ok=True)
    target_root = drive_root / "working_project_from_backup"
    if create_drive_mount:
        db_path = _seed_target_project(
            target_root,
            create_db=create_db,
            db_revision=db_revision,
            include_all_tables=include_all_tables,
        )
    else:
        db_path = target_root / "backend" / "ai_perf_intel.db"

    evidence_root = drive_root / "validation_runs"
    staging_root = tmp_path / "staging"
    agent_root = tmp_path / "agent_src"
    agent_root.mkdir(parents=True, exist_ok=True)
    staging_run = staging_root / "run_env_test"
    staging_run.mkdir(parents=True)

    profile = ValidationProfileConfig(
        profile_name="test_env_profile",
        environment_type=EnvironmentType.COLAB_GPU_PY312
        if require_gpu
        else EnvironmentType.COLAB_CPU_PY312,
        require_gpu=require_gpu,
        require_drive_mount=require_drive_mount,
        drive_mount_root=drive_root.resolve().as_posix(),
        agent_source=AgentSourceDistribution(
            mode=AgentDistributionMode.LOCAL_PATH,
            agent_root=agent_root.resolve().as_posix(),
        ),
        target_project_root=target_root.resolve().as_posix(),
        evidence_root=evidence_root.resolve().as_posix(),
        local_staging_root=staging_root.resolve().as_posix(),
    )

    fence = WriteFence(
        allowed_write_roots=[staging_root, evidence_root],
        forbidden_roots=[target_root, agent_root],
    )
    collector = EvidenceCollector(
        run_id="run_env_test", run_dir=staging_run, write_fence=fence
    )
    ctx = ValidatorContext(
        profile=profile,
        target_project_root=target_root,
        staging_run_dir=staging_run,
        evidence_collector=collector,
        write_fence=fence,
        runner=runner or _StubRunner(),
        python_executable="python3.12",
    )
    return ctx, db_path


def test_environment_validator_passes_with_py312_and_readonly_db(
    tmp_path: Path,
) -> None:
    ctx, db_path = _build_context(tmp_path)
    db_sha_before, _ = compute_sha256_file(db_path)

    validator = EnvironmentValidator(
        package_version_resolver=lambda pkg: (
            "1.0.0" if pkg in CORE_BACKEND_PACKAGES else None
        )
    )
    result = validator.run(ctx)

    db_sha_after, _ = compute_sha256_file(db_path)
    assert db_sha_before == db_sha_after
    assert result.status == ValidationStatus.PASSED
    assert result.provenance == ProvenanceTag.MEASURED
    assert result.details["python_version"] == "3.12.3"
    assert result.details["database_readiness"]["status"] == "READY"
    assert len(result.evidence_ids) == 2


def test_environment_validator_blocks_on_wrong_python_version_or_missing_drive(
    tmp_path: Path,
) -> None:
    ctx_bad_py, _ = _build_context(
        tmp_path / "py_case", runner=_StubRunner("Python 3.11.9\n")
    )
    validator = EnvironmentValidator(package_version_resolver=lambda _pkg: "1.0.0")
    res_py = validator.run(ctx_bad_py)
    assert res_py.status == ValidationStatus.BLOCKED
    assert any("Python 3.12 is mandatory" in e for e in res_py.errors)

    ctx_no_drive, _ = _build_context(
        tmp_path / "drive_case", require_drive_mount=True, create_drive_mount=False
    )
    res_drive = validator.run(ctx_no_drive)
    assert res_drive.status == ValidationStatus.BLOCKED
    assert any("Google Drive mount root not found" in e for e in res_drive.errors)


def test_environment_validator_detects_missing_packages_and_db_schema_mismatch(
    tmp_path: Path,
) -> None:
    ctx, db_path = _build_context(
        tmp_path,
        require_gpu=True,
        db_revision="0003_old_rev",
        include_all_tables=False,
    )
    db_sha_before, _ = compute_sha256_file(db_path)

    validator = EnvironmentValidator(
        package_version_resolver=lambda pkg: "1.0.0" if pkg == "pydantic" else None
    )
    result = validator.run(ctx)

    # Read-only inspection must never alter the database file.
    db_sha_after, _ = compute_sha256_file(db_path)
    assert db_sha_before == db_sha_after
    assert result.status == ValidationStatus.FAILED
    assert any("Missing required core backend packages" in e for e in result.errors)
    assert any("Missing GPU profile packages" in e for e in result.errors)
    assert any("Read-only DB schema readiness check failed" in e for e in result.errors)


def test_environment_validator_handles_absent_db_without_creating_it(
    tmp_path: Path,
) -> None:
    ctx, db_path = _build_context(tmp_path, create_db=False)
    assert not db_path.exists()

    validator = EnvironmentValidator(package_version_resolver=lambda _pkg: "1.0.0")
    result = validator.run(ctx)

    assert not db_path.exists()
    assert result.status == ValidationStatus.PASSED
    assert result.details["database_readiness"]["status"] == "UNAVAILABLE"
    assert any("not present" in w for w in result.warnings)
