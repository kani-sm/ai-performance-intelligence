"""Isolated unit tests for Stage 6 Google Colab entrypoint and first-run safety gates."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from validation_agent.colab_entrypoint import (
    inspect_project_dependencies,
    main,
    run_colab_investigate,
    run_colab_preflight,
    run_colab_report,
    run_colab_resume,
    run_colab_validate,
)
from validation_agent.config.schema import (
    AgentDistributionMode,
    AgentSourceDistribution,
    EnvironmentType,
    ValidationProfileConfig,
)
from validation_agent.evidence.integrity import (
    capture_directory_snapshot,
    compare_directory_snapshots,
)
from validation_agent.orchestrator.contracts import (
    ProvenanceTag,
    ValidationStageId,
    ValidationStatus,
)
from validation_agent.orchestrator.safety import (
    CommandExecutionResult,
    SafeSubprocessRunner,
    WriteFence,
)


class _PyVersionRunner(SafeSubprocessRunner):
    def __init__(self, version_text: str = "Python 3.12.3\n") -> None:
        super().__init__()
        self.version_text = version_text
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
        return CommandExecutionResult(
            argv_redacted=validated,
            returncode=0,
            duration_s=0.01,
            stdout_redacted=self.version_text if "--version" in validated else "ok\n",
            stderr_redacted="",
            provenance=ProvenanceTag.MEASURED,
        )


def _seed_colab_workspace(
    tmp_path: Path, *, create_drive: bool = True
) -> tuple[ValidationProfileConfig, Path]:
    drive_root = tmp_path / "MyDrive"
    target_root = drive_root / "AIPI" / "working_project_from_backup"
    evidence_root = drive_root / "AIPI" / "validation_runs"
    staging_root = tmp_path / "tmp_aipi_validation"
    agent_root = tmp_path / "aipi_validation_agent"
    agent_root.mkdir(parents=True, exist_ok=True)

    if create_drive:
        (target_root / "backend" / "alembic" / "versions").mkdir(
            parents=True, exist_ok=True
        )
        (target_root / "deployment" / "gpu").mkdir(parents=True, exist_ok=True)
        (target_root / "scripts").mkdir(parents=True, exist_ok=True)
        (target_root / "AGENTS.md").write_text("# AGENTS\n", encoding="utf-8")
        (target_root / "backend" / "alembic.ini").write_text(
            "[alembic]\n", encoding="utf-8"
        )
        (target_root / "scripts" / "capture_real_gpu.py").write_text(
            "# stub\n", encoding="utf-8"
        )
        (target_root / "backend" / "pyproject.toml").write_text(
            '[project]\nname = "aipi"\ndependencies = ["fastapi>=0.115.0", "pydantic>=2.9.0"]\n'
            '[project.optional-dependencies]\ndev = ["pytest>=8.3.0"]\n',
            encoding="utf-8",
        )
        (target_root / "deployment" / "gpu" / "requirements-gpu.txt").write_text(
            "vllm==0.7.3\nnvidia-ml-py==12.560.30\n",
            encoding="utf-8",
        )

    profile = ValidationProfileConfig(
        profile_name="colab_test",
        environment_type=EnvironmentType.COLAB_CPU_PY312,
        require_gpu=False,
        require_drive_mount=True,
        drive_mount_root=drive_root.resolve().as_posix(),
        agent_source=AgentSourceDistribution(
            mode=AgentDistributionMode.LOCAL_PATH,
            agent_root=agent_root.resolve().as_posix(),
        ),
        target_project_root=target_root.resolve().as_posix(),
        evidence_root=evidence_root.resolve().as_posix(),
        local_staging_root=staging_root.resolve().as_posix(),
    )
    return profile, target_root


def test_dependency_inspection_reads_actual_files_without_installing(
    tmp_path: Path,
) -> None:
    _, target_root = _seed_colab_workspace(tmp_path)
    dep = inspect_project_dependencies(
        target_root,
        require_gpu=True,
        package_resolver=lambda pkg: "2.9.0" if pkg == "pydantic" else None,
    )
    assert dep.install_executed is False
    assert dep.compatible_as_is is False
    assert dep.requires_user_approval is True
    assert "fastapi>=0.115.0" in dep.missing_core_packages
    assert "vllm==0.7.3" in dep.missing_gpu_packages
    assert len(dep.proposed_install_commands) == 2


def test_first_run_preflight_enforces_py312_drive_mount_and_leaves_target_untouched(
    tmp_path: Path,
) -> None:
    # 1. Passing Python 3.12 preflight runs only bootstrap + environment (no backend tests/GPU).
    profile, target_root = _seed_colab_workspace(tmp_path / "ok")
    before = capture_directory_snapshot(target_root)
    report, generated, dep = run_colab_preflight(
        profile,
        run_id="preflight_001",
        runner=_PyVersionRunner("Python 3.12.3\n"),
        package_resolver=lambda _pkg: "1.0.0",
    )
    after = capture_directory_snapshot(target_root)
    assert compare_directory_snapshots(before, after).unchanged is True
    assert report.overall_status == ValidationStatus.PASSED
    assert dep.compatible_as_is is True
    assert [s.stage_id for s in report.stages] == [
        ValidationStageId.BOOTSTRAP,
        ValidationStageId.ENVIRONMENT,
    ]
    assert Path(generated.json_path).is_file()
    assert Path(generated.markdown_path).is_file()

    # Persistent Drive sync copied verified preflight evidence & reports under evidence_root.
    persistent_run_dir = Path(profile.evidence_root) / "preflight_001"
    assert (persistent_run_dir / "manifest.json").is_file()
    assert (persistent_run_dir / "validation_report.json").is_file()
    assert (persistent_run_dir / "validation_report.md").is_file()

    # Read-only report summary command works on generated report.
    summary = run_colab_report(Path(generated.json_path))
    assert summary["run_id"] == "preflight_001"
    assert summary["overall_status"] == "PASSED"

    # 2. Wrong Python version blocks preflight cleanly.
    profile_py, _ = _seed_colab_workspace(tmp_path / "bad_py")
    rep_py, gen_py, _ = run_colab_preflight(
        profile_py,
        run_id="preflight_bad_py",
        runner=_PyVersionRunner("Python 3.11.8\n"),
        package_resolver=lambda _pkg: "1.0.0",
    )
    assert rep_py.overall_status == ValidationStatus.BLOCKED

    # Investigate command analyzes the blocked preflight run without overwriting original files.
    out_dir = Path(profile_py.local_staging_root) / "preflight_bad_py"
    fence = WriteFence(
        allowed_write_roots=[Path(profile_py.local_staging_root)],
        forbidden_roots=[Path(profile_py.target_project_root)],
    )
    inv_outputs = run_colab_investigate(
        report_path=Path(gen_py.json_path),
        evidence_run_dir=out_dir,
        output_dir=out_dir,
        write_fence=fence,
    )
    assert len(inv_outputs) == 1
    inv_res, inv_json, inv_md = inv_outputs[0]
    assert inv_res.repair_actions_executed is False
    assert inv_json.is_file() and inv_md.is_file()

    # 3. Missing Drive mount blocks preflight cleanly.
    profile_nodrive, _ = _seed_colab_workspace(tmp_path / "nodrive", create_drive=False)
    rep_nd, _, _ = run_colab_preflight(
        profile_nodrive,
        run_id="preflight_nodrive",
        runner=_PyVersionRunner("Python 3.12.3\n"),
        package_resolver=lambda _pkg: "1.0.0",
    )
    assert rep_nd.overall_status == ValidationStatus.BLOCKED


def test_first_run_approval_gate_and_cli_behavior(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile, _ = _seed_colab_workspace(tmp_path)
    profile_file = tmp_path / "profile.json"
    profile_file.write_text(
        json.dumps(profile.model_dump(mode="json"), indent=2), encoding="utf-8"
    )

    # Full static validation refuses without explicit approval.
    with pytest.raises(PermissionError, match="explicit user approval"):
        run_colab_validate(profile, approve_full_static_validation=False)

    # CLI `validate` without approval flag exits 2 with blocked JSON message.
    rc = main(["validate", "--profile", str(profile_file)])
    assert rc == 2
    out = json.loads(capsys.readouterr().out)
    assert out["blocked"] is True

    # `resume` cannot bypass the approval gate either (both Python API and CLI).
    fake_ckpt = tmp_path / "checkpoint.json"
    fake_ckpt.write_text("{}", encoding="utf-8")
    with pytest.raises(PermissionError, match="cannot bypass the approval gate"):
        run_colab_resume(
            profile,
            checkpoint_path=fake_ckpt,
            approve_full_static_validation=False,
        )

    rc_resume = main(
        ["resume", "--profile", str(profile_file), "--checkpoint", str(fake_ckpt)]
    )
    assert rc_resume == 2
    out_resume = json.loads(capsys.readouterr().out)
    assert out_resume["blocked"] is True
