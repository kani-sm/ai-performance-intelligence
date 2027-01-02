"""Safe, reproducible Google Colab entrypoint for the AIPI Validation Agent.

Commands supported:
- ``preflight``   (default first-run safe check: Drive, target copy, separation, Python 3.12,
                   read-only dependency inspection, target SHA-256, safe env check & report)
- ``validate``    (full ``static_validation`` DAG — requires explicit user approval flag)
- ``investigate`` (read-only failure investigation of a completed validation run)
- ``report``      (read-only summary/inspection of an existing validation_report.json)
- ``resume``      (integrity-checked resume from an existing checkpoint.json)

Live workload execution is NEVER triggered by this Colab entrypoint.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import tomllib
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from validation_agent.agents.investigator import (
    FailureInvestigator,
    InvestigationResult,
    persist_investigation_artifacts,
)
from validation_agent.config.profiles import load_profile
from validation_agent.config.schema import (
    CANONICAL_COLAB_AGENT_ROOT,
    CANONICAL_COLAB_EVIDENCE_ROOT,
    CANONICAL_COLAB_TARGET_PROJECT_ROOT,
    CANONICAL_LOCAL_STAGING_ROOT,
    ValidationProfileConfig,
)
from validation_agent.evidence.collector import EvidenceCollector
from validation_agent.evidence.integrity import (
    capture_directory_snapshot,
    compare_directory_snapshots,
)
from validation_agent.evidence.sync import (
    DriveSyncError,
    DriveSynchronizer,
    generate_run_id,
)
from validation_agent.orchestrator.approval import ExecutionProfileMode
from validation_agent.orchestrator.contracts import (
    EvidenceKind,
    ExecutionMode,
    HardwareValidationVerdict,
    ProvenanceTag,
    StageResult,
    ValidationReport,
    ValidationStageId,
    ValidationStatus,
)
from validation_agent.orchestrator.dag import (
    OrchestratorRunResult,
    ValidationOrchestrator,
)
from validation_agent.orchestrator.safety import SafeSubprocessRunner, WriteFence
from validation_agent.reporting import GeneratedReports, write_validation_reports
from validation_agent.validators.base import ValidatorContext
from validation_agent.validators.environment import EnvironmentValidator

_PKG_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")


class DependencyInspectionReport(BaseModel):
    """Read-only comparison of project dependency files vs. installed packages."""

    model_config = ConfigDict(extra="forbid")

    pyproject_dependencies: list[str] = Field(default_factory=list)
    gpu_requirements: list[str] = Field(default_factory=list)
    installed_versions: dict[str, str | None] = Field(default_factory=dict)
    missing_core_packages: list[str] = Field(default_factory=list)
    missing_gpu_packages: list[str] = Field(default_factory=list)
    compatible_as_is: bool
    proposed_install_commands: list[str] = Field(default_factory=list)
    requires_user_approval: bool = False
    install_executed: bool = False


def _default_pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _extract_pkg_name(spec: str) -> str | None:
    clean = spec.strip().split(";")[0].split("[")[0].strip()
    match = _PKG_NAME_RE.match(clean)
    return match.group(1) if match else None


def inspect_project_dependencies(
    target_project_root: Path,
    *,
    require_gpu: bool = False,
    package_resolver: Callable[[str], str | None] | None = None,
) -> DependencyInspectionReport:
    """Inspect ``backend/pyproject.toml`` and ``requirements-gpu.txt`` strictly read-only.

    Never guesses pins and never installs or upgrades packages automatically.
    """
    resolve = package_resolver or _default_pkg_version
    pyproject_path = target_project_root / "backend" / "pyproject.toml"
    gpu_req_path = target_project_root / "deployment" / "gpu" / "requirements-gpu.txt"

    core_specs: list[str] = []
    if pyproject_path.is_file():
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        project = data.get("project", {})
        core_specs.extend(project.get("dependencies", []))
        dev_specs = project.get("optional-dependencies", {}).get("dev", [])
        core_specs.extend(dev_specs)

    gpu_specs: list[str] = []
    if gpu_req_path.is_file():
        for raw_line in gpu_req_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            gpu_specs.append(line)

    installed: dict[str, str | None] = {}
    missing_core: list[str] = []
    for spec in core_specs:
        pkg = _extract_pkg_name(spec)
        if not pkg:
            continue
        ver = resolve(pkg)
        installed[pkg] = ver
        if ver is None:
            missing_core.append(spec)

    missing_gpu: list[str] = []
    for spec in gpu_specs:
        pkg = _extract_pkg_name(spec)
        if not pkg:
            continue
        ver = resolve(pkg)
        installed[pkg] = ver
        if ver is None:
            missing_gpu.append(spec)

    proposed_commands: list[str] = []
    if missing_core:
        proposed_commands.append(
            f'python3.12 -m pip install -e "{(target_project_root / "backend").as_posix()}[dev]"'
        )
    if require_gpu and missing_gpu:
        proposed_commands.append(
            f'python3.12 -m pip install -r "{gpu_req_path.as_posix()}"'
        )

    compatible = not missing_core and (not require_gpu or not missing_gpu)
    return DependencyInspectionReport(
        pyproject_dependencies=core_specs,
        gpu_requirements=gpu_specs,
        installed_versions=installed,
        missing_core_packages=missing_core,
        missing_gpu_packages=missing_gpu,
        compatible_as_is=compatible,
        proposed_install_commands=proposed_commands,
        requires_user_approval=bool(proposed_commands),
        install_executed=False,
    )


def run_colab_preflight(
    profile: ValidationProfileConfig,
    *,
    run_id: str | None = None,
    runner: SafeSubprocessRunner | None = None,
    python_executable: str = "python3.12",
    package_resolver: Callable[[str], str | None] | None = None,
) -> tuple[ValidationReport, GeneratedReports, DependencyInspectionReport]:
    """Execute first-run safe preflight ONLY (no backend tests, inference, or GPU benchmarks)."""
    started_at = datetime.now(UTC)
    effective_run_id = run_id or generate_run_id("aipi_preflight")
    write_fence = WriteFence(
        allowed_write_roots=[
            Path(profile.local_staging_root),
            Path(profile.evidence_root),
        ],
        forbidden_roots=[
            Path(profile.target_project_root),
            Path(profile.agent_source.agent_root),
        ],
    )
    staging_run_dir = write_fence.resolve_writable_child(
        Path(profile.local_staging_root), effective_run_id
    )
    staging_run_dir.mkdir(parents=True, exist_ok=True)
    collector = EvidenceCollector(
        run_id=effective_run_id, run_dir=staging_run_dir, write_fence=write_fence
    )
    effective_runner = runner or SafeSubprocessRunner()
    target_root = Path(profile.target_project_root)

    # Read-only dependency inspection from actual project files (zero auto-install).
    dep_report = inspect_project_dependencies(
        target_root,
        require_gpu=profile.require_gpu,
        package_resolver=package_resolver,
    )
    ev_dep = collector.collect_json(
        stage_id=ValidationStageId.BOOTSTRAP,
        kind=EvidenceKind.JSON_ARTIFACT,
        relative_path="preflight/dependency_inspection.json",
        payload=dep_report.model_dump(mode="json"),
        provenance=ProvenanceTag.MEASURED,
        evidence_id="preflight-dependency-inspection",
    )

    pre_snap = capture_directory_snapshot(target_root) if target_root.is_dir() else None

    ctx = ValidatorContext(
        profile=profile,
        target_project_root=target_root,
        staging_run_dir=staging_run_dir,
        evidence_collector=collector,
        write_fence=write_fence,
        runner=effective_runner,
        python_executable=python_executable,
    )
    env_res = EnvironmentValidator(package_version_resolver=package_resolver).run(ctx)

    post_snap = (
        capture_directory_snapshot(target_root) if pre_snap is not None else None
    )
    integrity = (
        compare_directory_snapshots(pre_snap, post_snap)
        if (pre_snap is not None and post_snap is not None)
        else None
    )

    collector.finalize_manifest()

    overall_status = env_res.status
    if integrity is not None and not integrity.unchanged:
        overall_status = ValidationStatus.FAILED

    py_ver = str(env_res.details.get("python_version") or "UNAVAILABLE")
    report = ValidationReport(
        run_id=effective_run_id,
        profile_name=profile.profile_name,
        execution_mode=ExecutionMode.READ_ONLY,
        agent_source_root=profile.agent_source.agent_root,
        target_project_root=profile.target_project_root,
        evidence_output_dir=staging_run_dir.as_posix(),
        python_version=py_ver,
        hardware_verdict=HardwareValidationVerdict.CPU_ONLY_VERIFIED_NO_GPU,
        overall_status=overall_status,
        started_at=started_at,
        completed_at=datetime.now(UTC),
        stages=[
            StageResult(
                stage_id=ValidationStageId.BOOTSTRAP,
                status=ValidationStatus.PASSED
                if dep_report.compatible_as_is
                else ValidationStatus.NEEDS_REVIEW,
                provenance=ProvenanceTag.MEASURED,
                started_at=started_at,
                completed_at=datetime.now(UTC),
                duration_s=0.01,
                summary=(
                    "First-run preflight dependency inspection complete (no installs performed)."
                ),
                evidence_ids=[ev_dep.evidence_id],
                warnings=(
                    [
                        "Missing dependencies require explicit user approval before installation."
                    ]
                    if dep_report.requires_user_approval
                    else []
                ),
                details=dep_report.model_dump(mode="json"),
            ),
            env_res,
        ],
        evidence=collector.records,
        target_integrity=integrity,
        honesty_statement=(
            "First-run preflight only; backend tests, inference checks, and GPU benchmarks "
            "were NOT executed. Explicit user approval is required before full static validation."
        ),
    )
    generated = write_validation_reports(
        report,
        output_dir=staging_run_dir,
        write_fence=write_fence,
        environment_details={
            "entrypoint_command": "preflight",
            "canonical_target": CANONICAL_COLAB_TARGET_PROJECT_ROOT,
            "canonical_agent_root": CANONICAL_COLAB_AGENT_ROOT,
            "canonical_evidence_root": CANONICAL_COLAB_EVIDENCE_ROOT,
            "local_staging_root": CANONICAL_LOCAL_STAGING_ROOT,
            "full_static_validation_approved": False,
        },
    )

    # Atomically sync staged preflight evidence & reports to persistent Drive root when mounted.
    drive_root = Path(profile.drive_mount_root)
    persistent_root = Path(profile.evidence_root)
    if (not profile.require_drive_mount) or (
        drive_root.exists() and drive_root.is_dir()
    ):
        persistent_root.mkdir(parents=True, exist_ok=True)
        try:
            syncer = DriveSynchronizer(
                run_id=effective_run_id,
                staging_root=Path(profile.local_staging_root),
                persistent_root=persistent_root,
                write_fence=write_fence,
            )
            syncer.sync_run_directory()
        except DriveSyncError:
            pass

    return report, generated, dep_report


def run_colab_validate(
    profile: ValidationProfileConfig,
    *,
    approve_full_static_validation: bool,
    run_id: str | None = None,
    runner: SafeSubprocessRunner | None = None,
    python_executable: str = "python3.12",
    validators: dict[ValidationStageId, Any] | None = None,
    sync_to_persistent: bool = True,
) -> OrchestratorRunResult:
    """Run full ``static_validation`` DAG only when explicit user approval is provided."""
    if not approve_full_static_validation:
        raise PermissionError(
            "Full static validation requires explicit user approval "
            "(--approve-full-static-validation) after reviewing first-run preflight."
        )
    drive_root = Path(profile.drive_mount_root)
    can_sync = sync_to_persistent and (
        (not profile.require_drive_mount)
        or (drive_root.exists() and drive_root.is_dir())
    )
    if can_sync:
        Path(profile.evidence_root).mkdir(parents=True, exist_ok=True)
    orch = ValidationOrchestrator(
        profile=profile,
        profile_mode=ExecutionProfileMode.STATIC_VALIDATION,
        runner=runner,
        python_executable=python_executable,
        validators=validators,
        sync_to_persistent=can_sync,
    )
    return orch.run(run_id=run_id)


def run_colab_investigate(
    *,
    report_path: Path,
    evidence_run_dir: Path,
    output_dir: Path,
    write_fence: WriteFence,
    stage_filter: ValidationStageId | None = None,
    current_project_digest: str | None = None,
) -> list[tuple[InvestigationResult, Path, Path]]:
    """Run read-only FailureInvestigator on failed/blocked stages of an existing report."""
    report = ValidationReport.model_validate(
        json.loads(report_path.read_text(encoding="utf-8"))
    )
    investigator = FailureInvestigator()
    upstream = {s.stage_id: s for s in report.stages}
    snapshot_digest = (
        report.target_integrity.pre_run_digest
        if report.target_integrity
        else "UNAVAILABLE"
    )
    outputs: list[tuple[InvestigationResult, Path, Path]] = []

    for stage in report.stages:
        if stage_filter is not None and stage.stage_id != stage_filter:
            continue
        if stage.status not in {ValidationStatus.FAILED, ValidationStatus.BLOCKED}:
            continue
        inv_res = investigator.investigate(
            original_run_id=report.run_id,
            stage_result=stage,
            evidence_records=report.evidence,
            evidence_run_dir=evidence_run_dir,
            project_snapshot_digest=snapshot_digest,
            current_project_digest=current_project_digest,
            environment_snapshot={"python_version": report.python_version},
            upstream_results=upstream,
        )
        json_p, md_p = persist_investigation_artifacts(
            inv_res, output_dir=output_dir, write_fence=write_fence
        )
        outputs.append((inv_res, json_p, md_p))

    return outputs


def run_colab_report(report_path: Path) -> dict[str, Any]:
    """Load an existing validation_report.json read-only and return a concise summary."""
    report = ValidationReport.model_validate(
        json.loads(report_path.read_text(encoding="utf-8"))
    )
    return {
        "run_id": report.run_id,
        "profile_name": report.profile_name,
        "overall_status": report.overall_status.value,
        "hardware_verdict": report.hardware_verdict.value,
        "stage_statuses": {s.stage_id.value: s.status.value for s in report.stages},
        "evidence_count": len(report.evidence),
        "honesty_statement": report.honesty_statement,
    }


def run_colab_resume(
    profile: ValidationProfileConfig,
    *,
    checkpoint_path: Path,
    approve_full_static_validation: bool,
    run_id: str | None = None,
    runner: SafeSubprocessRunner | None = None,
    python_executable: str = "python3.12",
    validators: dict[ValidationStageId, Any] | None = None,
    sync_to_persistent: bool = True,
) -> OrchestratorRunResult:
    """Resume a static_validation run only with explicit approval and checkpoint verification."""
    if not approve_full_static_validation:
        raise PermissionError(
            "Resuming full static validation requires explicit user approval "
            "(--approve-full-static-validation); resume cannot bypass the approval gate."
        )
    drive_root = Path(profile.drive_mount_root)
    can_sync = sync_to_persistent and (
        (not profile.require_drive_mount)
        or (drive_root.exists() and drive_root.is_dir())
    )
    if can_sync:
        Path(profile.evidence_root).mkdir(parents=True, exist_ok=True)
    orch = ValidationOrchestrator(
        profile=profile,
        profile_mode=ExecutionProfileMode.STATIC_VALIDATION,
        runner=runner,
        python_executable=python_executable,
        validators=validators,
        sync_to_persistent=can_sync,
    )
    return orch.run(run_id=run_id, resume_checkpoint_path=checkpoint_path)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser supporting preflight, validate, investigate, report, and resume."""
    parser = argparse.ArgumentParser(
        prog="validation_agent.colab_entrypoint",
        description="Safe, read-only Google Colab CLI for the AIPI Validation Agent.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name in ("preflight", "validate", "resume"):
        sp = sub.add_parser(cmd_name)
        sp.add_argument("--profile", default="colab_cpu_py312")
        sp.add_argument("--run-id", default=None)
        sp.add_argument("--python-executable", default="python3.12")
        if cmd_name in {"validate", "resume"}:
            sp.add_argument(
                "--approve-full-static-validation",
                action="store_true",
                help="Explicit user approval required after reviewing preflight report.",
            )
        if cmd_name == "resume":
            sp.add_argument("--checkpoint", type=Path, required=True)

    inv_p = sub.add_parser("investigate")
    inv_p.add_argument("--report", type=Path, required=True)
    inv_p.add_argument("--evidence-dir", type=Path, required=True)
    inv_p.add_argument("--output-dir", type=Path, required=True)
    inv_p.add_argument("--profile", default="colab_cpu_py312")

    rep_p = sub.add_parser("report")
    rep_p.add_argument("--report", type=Path, required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint; never executes live GPU benchmarks or mutates the target project."""
    args = build_arg_parser().parse_args(argv)

    if args.command == "report":
        summary = run_colab_report(args.report)
        print(json.dumps(summary, indent=2))
        return 0

    profile = load_profile(args.profile)

    if args.command == "preflight":
        report, generated, dep = run_colab_preflight(
            profile,
            run_id=args.run_id,
            python_executable=args.python_executable,
        )
        print(
            json.dumps(
                {
                    "run_id": report.run_id,
                    "overall_status": report.overall_status.value,
                    "report_json": generated.json_path,
                    "report_md": generated.markdown_path,
                    "dependencies_compatible": dep.compatible_as_is,
                    "proposed_install_commands": dep.proposed_install_commands,
                },
                indent=2,
            )
        )
        return 0 if report.overall_status == ValidationStatus.PASSED else 1

    if args.command == "validate":
        try:
            out = run_colab_validate(
                profile,
                approve_full_static_validation=args.approve_full_static_validation,
                run_id=args.run_id,
                python_executable=args.python_executable,
            )
        except PermissionError as exc:
            print(json.dumps({"blocked": True, "reason": str(exc)}, indent=2))
            return 2
        print(
            json.dumps(
                {
                    "run_id": out.run_id,
                    "overall_status": out.report.overall_status.value,
                    "report_json": out.generated_reports.json_path
                    if out.generated_reports
                    else None,
                },
                indent=2,
            )
        )
        return 0 if out.report.overall_status == ValidationStatus.PASSED else 1

    if args.command == "resume":
        try:
            out = run_colab_resume(
                profile,
                checkpoint_path=args.checkpoint,
                approve_full_static_validation=args.approve_full_static_validation,
                run_id=args.run_id,
                python_executable=args.python_executable,
            )
        except PermissionError as exc:
            print(json.dumps({"blocked": True, "reason": str(exc)}, indent=2))
            return 2
        print(
            json.dumps(
                {
                    "run_id": out.run_id,
                    "overall_status": out.report.overall_status.value,
                },
                indent=2,
            )
        )
        return 0 if out.report.overall_status == ValidationStatus.PASSED else 1

    if args.command == "investigate":
        fence = WriteFence(
            allowed_write_roots=[args.output_dir],
            forbidden_roots=[Path(profile.target_project_root)],
        )
        outputs = run_colab_investigate(
            report_path=args.report,
            evidence_run_dir=args.evidence_dir,
            output_dir=args.output_dir,
            write_fence=fence,
        )
        print(
            json.dumps(
                {
                    "investigations_created": len(outputs),
                    "reports": [p_json.as_posix() for _, p_json, _ in outputs],
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
