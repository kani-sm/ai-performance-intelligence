"""Central Orchestrator DAG coordinating all AIPI Validation Agent stages."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from validation_agent import __version__ as AGENT_VERSION
from validation_agent.config.schema import ValidationProfileConfig
from validation_agent.evidence.checkpoint import (
    CheckpointCorruptionError,
    CheckpointManager,
    RuntimeIdentity,
    load_and_verify_checkpoint,
    validate_resume,
)
from validation_agent.evidence.collector import EvidenceCollector
from validation_agent.evidence.integrity import (
    DirectorySnapshot,
    capture_directory_snapshot,
    compare_directory_snapshots,
)
from validation_agent.evidence.sync import (
    DriveSyncError,
    DriveSynchronizer,
    generate_run_id,
)
from validation_agent.orchestrator.approval import (
    ExecutionProfileMode,
    LiveExecutionApproval,
    LiveExecutionPlan,
    verify_live_execution_approval,
)
from validation_agent.orchestrator.contracts import (
    EvidenceKind,
    ExecutionMode,
    HardwareValidationVerdict,
    ProvenanceTag,
    StageResult,
    TargetIntegritySummary,
    ValidationReport,
    ValidationStageId,
    ValidationStatus,
)
from validation_agent.orchestrator.safety import (
    PathSafetyError,
    SafeSubprocessRunner,
    WriteFence,
    redact_secrets,
)
from validation_agent.reporting import GeneratedReports, write_validation_reports
from validation_agent.validators.backend_tests import BackendTestValidator
from validation_agent.validators.base import Validator, ValidatorContext
from validation_agent.validators.environment import (
    EnvironmentValidator,
    inspect_sqlite_read_only,
)
from validation_agent.validators.gpu import GPUValidator
from validation_agent.validators.inference import InferenceValidator
from validation_agent.validators.performance import PerformanceValidator
from validation_agent.validators.process_tree import discover_vllm_process_tree


@dataclass(frozen=True, slots=True)
class DAGNode:
    """Declarative DAG node definition with stable ID and explicit dependencies."""

    node_id: str
    stage_id: ValidationStageId
    dependencies: tuple[str, ...] = ()
    hard_block_on_upstream_failure: bool = True


DEFAULT_VALIDATION_DAG: tuple[DAGNode, ...] = (
    DAGNode("safety_preflight", ValidationStageId.BOOTSTRAP, ()),
    DAGNode("environment", ValidationStageId.ENVIRONMENT, ("safety_preflight",)),
    DAGNode(
        "database_readiness", ValidationStageId.DATABASE_READINESS, ("environment",)
    ),
    DAGNode("backend_tests", ValidationStageId.BACKEND_TESTS, ("environment",)),
    DAGNode("gpu", ValidationStageId.GPU, ("environment",)),
    DAGNode(
        "inference",
        ValidationStageId.INFERENCE,
        ("gpu",),
        hard_block_on_upstream_failure=False,
    ),
    DAGNode("performance", ValidationStageId.PERFORMANCE, ("environment",)),
    DAGNode(
        "evidence_manifest",
        ValidationStageId.EVIDENCE_MANIFEST,
        ("database_readiness", "backend_tests", "gpu", "inference", "performance"),
        hard_block_on_upstream_failure=False,
    ),
    DAGNode(
        "reporting",
        ValidationStageId.REPORTING,
        ("evidence_manifest",),
        hard_block_on_upstream_failure=False,
    ),
)


def compute_topological_order(nodes: tuple[DAGNode, ...]) -> list[DAGNode]:
    """Return a deterministic topological ordering of ``nodes`` or raise ValueError on cycles."""
    by_id = {n.node_id: n for n in nodes}
    if len(by_id) != len(nodes):
        raise ValueError("Duplicate DAG node_id detected.")
    for node in nodes:
        for dep in node.dependencies:
            if dep not in by_id:
                raise ValueError(
                    f"DAG node {node.node_id!r} references unknown dependency {dep!r}."
                )

    visited: set[str] = set()
    visiting: set[str] = set()
    ordered: list[DAGNode] = []

    def _visit(node_id: str) -> None:
        if node_id in visited:
            return
        if node_id in visiting:
            raise ValueError(f"Cycle detected in validation DAG involving {node_id!r}.")
        visiting.add(node_id)
        for dep in by_id[node_id].dependencies:
            _visit(dep)
        visiting.remove(node_id)
        visited.add(node_id)
        ordered.append(by_id[node_id])

    for node in nodes:
        _visit(node.node_id)
    return ordered


def compute_invalidated_nodes(
    nodes: tuple[DAGNode, ...],
    *,
    prior_fingerprints: dict[str, str],
    current_fingerprints: dict[str, str],
) -> set[str]:
    """Return all node IDs whose input fingerprint changed plus their transitive dependents."""
    changed = {
        node.node_id
        for node in nodes
        if prior_fingerprints.get(node.node_id)
        != current_fingerprints.get(node.node_id)
    }
    invalidated = set(changed)
    growing = True
    while growing:
        growing = False
        for node in nodes:
            if node.node_id not in invalidated and any(
                dep in invalidated for dep in node.dependencies
            ):
                invalidated.add(node.node_id)
                growing = True
    return invalidated


@dataclass(slots=True)
class OrchestratorRunResult:
    """Complete result returned by ``ValidationOrchestrator.run()``."""

    run_id: str
    report: ValidationReport
    generated_reports: GeneratedReports | None
    live_execution_plan: LiveExecutionPlan
    executed_nodes: list[str] = field(default_factory=list)
    reused_nodes: list[str] = field(default_factory=list)
    invalidated_nodes: list[str] = field(default_factory=list)
    halted_for_integrity_violation: bool = False


class _DatabaseReadinessValidator:
    """Dedicated read-only database readiness stage reusing Stage 3 SQLite inspection."""

    stage_id = ValidationStageId.DATABASE_READINESS

    def run(self, context: ValidatorContext) -> StageResult:
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()
        db_path = context.target_project_root / "backend" / "ai_perf_intel.db"
        alembic_dir = context.target_project_root / "backend" / "alembic" / "versions"
        report = inspect_sqlite_read_only(db_path, alembic_versions_dir=alembic_dir)

        prov = ProvenanceTag(report["provenance"])
        ev = context.evidence_collector.collect_json(
            stage_id=self.stage_id,
            kind=EvidenceKind.JSON_ARTIFACT,
            relative_path="database/db_readiness.json",
            payload=report,
            provenance=prov,
            evidence_id="db-readiness-summary",
        )

        if not report["database_present"]:
            status = ValidationStatus.UNAVAILABLE
            summary = "Persistent backend/ai_perf_intel.db not present (UNAVAILABLE)."
            errors: list[str] = []
            warnings = ["No persistent SQLite database found in target project."]
        elif report["status"] == "READY":
            status = ValidationStatus.PASSED
            summary = (
                f"Read-only DB verified at Alembic head ({report['current_revision']})."
            )
            errors = []
            warnings = []
        else:
            status = ValidationStatus.FAILED
            summary = f"Read-only DB readiness failed: {report['issues']}"
            errors = list(report["issues"])
            warnings = []

        return StageResult(
            stage_id=self.stage_id,
            status=status,
            provenance=prov,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            duration_s=round(time.perf_counter() - t0, 4),
            summary=summary,
            evidence_ids=[ev.evidence_id],
            warnings=warnings,
            errors=errors,
            details=report,
        )


def _hash_dict(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class ValidationOrchestrator:
    """Deterministic DAG orchestrator with checkpoint resume, integrity checks & approval gate."""

    def __init__(
        self,
        *,
        profile: ValidationProfileConfig,
        profile_mode: ExecutionProfileMode = ExecutionProfileMode.STATIC_VALIDATION,
        runner: SafeSubprocessRunner | None = None,
        python_executable: str | None = None,
        validators: dict[ValidationStageId, Validator] | None = None,
        vllm_parent_pid: int | None = None,
        confirm_colocation: bool = False,
        psutil_module: Any | None = None,
        sync_to_persistent: bool = False,
        on_stage_complete: Callable[[str, StageResult], None] | None = None,
    ) -> None:
        self.profile = profile
        self.profile_mode = profile_mode
        self.runner = runner or SafeSubprocessRunner(
            default_timeout_s=profile.safety.default_timeout_s,
            max_timeout_s=profile.safety.max_timeout_s,
            max_output_bytes=profile.safety.max_output_bytes,
        )
        self.python_executable = python_executable or sys.executable
        self._custom_validators = dict(validators or {})
        self.vllm_parent_pid = vllm_parent_pid
        self.confirm_colocation = confirm_colocation
        self._psutil_module = psutil_module
        self.sync_to_persistent = sync_to_persistent
        self._on_stage_complete = on_stage_complete
        self.dag_order = compute_topological_order(DEFAULT_VALIDATION_DAG)

    def _build_write_fence(self) -> WriteFence:
        return WriteFence(
            allowed_write_roots=[
                Path(self.profile.local_staging_root),
                Path(self.profile.evidence_root),
            ],
            forbidden_roots=[
                Path(self.profile.target_project_root),
                Path(self.profile.agent_source.agent_root),
            ],
        )

    def _blocked_stage(self, stage_id: ValidationStageId, reason: str) -> StageResult:
        now = datetime.now(UTC)
        return StageResult(
            stage_id=stage_id,
            status=ValidationStatus.BLOCKED,
            provenance=ProvenanceTag.UNAVAILABLE,
            started_at=now,
            completed_at=now,
            duration_s=0.0,
            summary=reason,
            errors=[reason],
        )

    def _determine_hardware_verdict(
        self, results_by_node: dict[str, StageResult]
    ) -> HardwareValidationVerdict:
        gpu_res = results_by_node.get("gpu")
        if gpu_res is None or gpu_res.status in {
            ValidationStatus.SKIPPED_NO_GPU,
            ValidationStatus.UNAVAILABLE,
        }:
            return HardwareValidationVerdict.CPU_ONLY_VERIFIED_NO_GPU
        if (
            gpu_res.status == ValidationStatus.PASSED
            and gpu_res.provenance == ProvenanceTag.MEASURED
        ):
            return HardwareValidationVerdict.GPU_PRESENT_READ_ONLY
        return HardwareValidationVerdict.INCOMPLETE_OR_FAILED

    def _determine_overall_status(
        self,
        results_by_node: dict[str, StageResult],
        *,
        integrity_violated: bool,
    ) -> ValidationStatus:
        if integrity_violated:
            return ValidationStatus.FAILED
        statuses = [r.status for r in results_by_node.values()]
        if ValidationStatus.FAILED in statuses:
            return ValidationStatus.FAILED
        if ValidationStatus.BLOCKED in statuses:
            return ValidationStatus.BLOCKED
        if any(
            s
            in {
                ValidationStatus.SKIPPED_NO_GPU,
                ValidationStatus.SKIPPED,
                ValidationStatus.UNAVAILABLE,
            }
            for s in statuses
        ):
            return ValidationStatus.NEEDS_REVIEW
        return ValidationStatus.PASSED

    def run(
        self,
        *,
        run_id: str | None = None,
        live_approval: LiveExecutionApproval | None = None,
        resume_checkpoint_path: Path | None = None,
        prior_stage_results: dict[str, StageResult] | None = None,
        prior_input_fingerprints: dict[str, str] | None = None,
        stage_input_overrides: dict[str, dict[str, Any]] | None = None,
        current_python_version: str = "3.12.3",
    ) -> OrchestratorRunResult:
        """Execute the validation DAG deterministically with integrity & resume safeguards."""
        run_started_at = datetime.now(UTC)
        effective_run_id = run_id or generate_run_id()
        write_fence = self._build_write_fence()

        staging_root = write_fence.resolve_writable_path(
            Path(self.profile.local_staging_root)
        )
        staging_run_dir = write_fence.resolve_writable_child(
            staging_root, effective_run_id
        )
        staging_run_dir.mkdir(parents=True, exist_ok=True)
        collector = EvidenceCollector(
            run_id=effective_run_id,
            run_dir=staging_run_dir,
            write_fence=write_fence,
        )
        ckpt_mgr = CheckpointManager(run_dir=staging_run_dir, write_fence=write_fence)
        target_root = Path(self.profile.target_project_root)

        results_by_node: dict[str, StageResult] = {}
        executed_nodes: list[str] = []
        reused_nodes: list[str] = []
        invalidated_nodes: set[str] = set()
        halted_for_integrity = False
        pre_snapshot: DirectorySnapshot | None = None
        final_integrity: TargetIntegritySummary | None = None
        live_plan = LiveExecutionPlan(
            run_id=effective_run_id,
            approved=False,
            profile_mode=self.profile_mode,
            executed=False,
            blocking_reasons=["preflight_not_completed"],
        )

        # Stage 1: Safety preflight & target integrity baseline.
        pf_start = datetime.now(UTC)
        pf_t0 = time.perf_counter()
        pf_errors: list[str] = []
        try:
            resolved_target = write_fence.validate_read_only_target(target_root)
            pre_snapshot = capture_directory_snapshot(resolved_target)
        except PathSafetyError as exc:
            pf_errors.append(f"safety_preflight_failed:{exc}")

        if pre_snapshot is not None:
            live_plan = verify_live_execution_approval(
                profile_mode=self.profile_mode,
                run_id=effective_run_id,
                target_project_digest=pre_snapshot.aggregate_sha256,
                approval=live_approval,
            )
            if (
                self.profile_mode == ExecutionProfileMode.APPROVED_LIVE_VALIDATION
                and not live_plan.approved
            ):
                pf_errors.extend(live_plan.blocking_reasons)

        # Optional checkpoint resume verification.
        reusable_stages: dict[str, StageResult] = {}
        if (
            resume_checkpoint_path is not None
            and pre_snapshot is not None
            and not pf_errors
        ):
            try:
                ckpt = load_and_verify_checkpoint(resume_checkpoint_path)
                current_identity = RuntimeIdentity(
                    agent_source_version=AGENT_VERSION,
                    target_project_root=pre_snapshot.root_path,
                    target_project_digest=pre_snapshot.aggregate_sha256,
                    python_version=current_python_version,
                    gpu_uuid=ckpt.runtime_identity.gpu_uuid,
                )
                resume_check = validate_resume(
                    checkpoint_path=resume_checkpoint_path,
                    run_dir=resume_checkpoint_path.parent,
                    current_identity=current_identity,
                    planned_stages=[n.stage_id for n in self.dag_order],
                    required_python_major_minor=self.profile.required_python_major_minor,
                )
                if not resume_check.can_resume:
                    pf_errors.extend(resume_check.blocking_reasons)
                elif prior_stage_results:
                    # Compute current fingerprints and invalidate changed nodes + dependents.
                    overrides = stage_input_overrides or {}
                    current_fps = {
                        n.node_id: _hash_dict(
                            {
                                "target_digest": pre_snapshot.aggregate_sha256,
                                "profile": self.profile.profile_name,
                                "override": overrides.get(n.node_id, {}),
                            }
                        )
                        for n in self.dag_order
                    }
                    if prior_input_fingerprints is not None:
                        invalidated_nodes = compute_invalidated_nodes(
                            DEFAULT_VALIDATION_DAG,
                            prior_fingerprints=prior_input_fingerprints,
                            current_fingerprints=current_fps,
                        )
                    for node_id, prev_res in prior_stage_results.items():
                        if node_id not in invalidated_nodes:
                            reusable_stages[node_id] = prev_res
            except CheckpointCorruptionError as exc:
                pf_errors.append(f"checkpoint_corrupted:{exc}")

        pf_status = ValidationStatus.BLOCKED if pf_errors else ValidationStatus.PASSED
        results_by_node["safety_preflight"] = StageResult(
            stage_id=ValidationStageId.BOOTSTRAP,
            status=pf_status,
            provenance=ProvenanceTag.MEASURED
            if not pf_errors
            else ProvenanceTag.UNAVAILABLE,
            started_at=pf_start,
            completed_at=datetime.now(UTC),
            duration_s=round(time.perf_counter() - pf_t0, 4),
            summary=(
                "Safety preflight passed; target integrity baseline captured."
                if not pf_errors
                else f"Safety preflight blocked ({len(pf_errors)} issue(s))."
            ),
            errors=pf_errors,
            details={
                "profile_mode": self.profile_mode.value,
                "live_execution_approved": live_plan.approved,
                "target_pre_digest": pre_snapshot.aggregate_sha256
                if pre_snapshot
                else None,
            },
        )
        executed_nodes.append("safety_preflight")

        context = ValidatorContext(
            profile=self.profile,
            target_project_root=target_root,
            staging_run_dir=staging_run_dir,
            evidence_collector=collector,
            write_fence=write_fence,
            runner=self.runner,
            python_executable=self.python_executable,
        )

        # Execute remaining DAG nodes in deterministic topological order.
        for node in self.dag_order:
            if node.node_id == "safety_preflight":
                continue

            if node.node_id in {"evidence_manifest", "reporting"}:
                continue

            if halted_for_integrity:
                results_by_node[node.node_id] = self._blocked_stage(
                    node.stage_id, "Halted due to target-project integrity violation."
                )
                continue

            if results_by_node["safety_preflight"].status != ValidationStatus.PASSED:
                results_by_node[node.node_id] = self._blocked_stage(
                    node.stage_id,
                    "Blocked by failed/blocked safety_preflight.",
                )
                continue

            # Check upstream dependencies.
            blocking_dep = next(
                (
                    dep
                    for dep in node.dependencies
                    if dep in results_by_node
                    and results_by_node[dep].status
                    in {ValidationStatus.FAILED, ValidationStatus.BLOCKED}
                    and (
                        node.hard_block_on_upstream_failure or dep == "safety_preflight"
                    )
                ),
                None,
            )
            if blocking_dep is not None:
                results_by_node[node.node_id] = self._blocked_stage(
                    node.stage_id,
                    f"Blocked by upstream stage '{blocking_dep}' "
                    f"({results_by_node[blocking_dep].status.value}).",
                )
                continue

            # Reuse verified completed stage on valid resume.
            if node.node_id in reusable_stages:
                results_by_node[node.node_id] = reusable_stages[node.node_id]
                reused_nodes.append(node.node_id)
                continue

            validator = self._resolve_validator(node.stage_id, results_by_node)
            s_start = datetime.now(UTC)
            s_t0 = time.perf_counter()
            try:
                stage_res = validator.run(context)
            except Exception as exc:  # noqa: BLE001
                safe_msg, _ = redact_secrets(f"{type(exc).__name__}: {exc}")
                stage_res = StageResult(
                    stage_id=node.stage_id,
                    status=ValidationStatus.FAILED,
                    provenance=ProvenanceTag.MEASURED,
                    started_at=s_start,
                    completed_at=datetime.now(UTC),
                    duration_s=round(time.perf_counter() - s_t0, 4),
                    summary=f"Unexpected validator exception in {node.node_id}.",
                    errors=[f"unexpected_exception:{safe_msg}"],
                )

            results_by_node[node.node_id] = stage_res
            executed_nodes.append(node.node_id)
            if self._on_stage_complete is not None:
                self._on_stage_complete(node.node_id, stage_res)

            # Immediately verify target-project integrity after each stage.
            if pre_snapshot is not None:
                mid_snapshot = capture_directory_snapshot(target_root)
                mid_integrity = compare_directory_snapshots(pre_snapshot, mid_snapshot)
                if not mid_integrity.unchanged:
                    halted_for_integrity = True
                    final_integrity = mid_integrity
                    stage_res.errors.append(
                        f"target_project_mutated_during_stage:{node.node_id}:"
                        f"modified={mid_integrity.modified_files},"
                        f"added={mid_integrity.added_files},"
                        f"removed={mid_integrity.removed_files}"
                    )
                    stage_res.status = ValidationStatus.FAILED

            # Persist checkpoint after each completed stage.
            if pre_snapshot is not None:
                gpu_details = (
                    results_by_node["gpu"].details if "gpu" in results_by_node else {}
                )
                runtime_id = RuntimeIdentity(
                    agent_source_version=AGENT_VERSION,
                    target_project_root=pre_snapshot.root_path,
                    target_project_digest=pre_snapshot.aggregate_sha256,
                    python_version=current_python_version,
                    gpu_uuid=gpu_details.get("gpu_uuid"),
                    gpu_model=gpu_details.get("gpu_model"),
                )
                ckpt_mgr.write_checkpoint(
                    run_id=effective_run_id,
                    profile_name=self.profile.profile_name,
                    current_stage=node.stage_id,
                    completed_stages=[r.stage_id for r in results_by_node.values()],
                    stage_statuses={
                        r.stage_id: r.status for r in results_by_node.values()
                    },
                    artifact_hashes={
                        rec.relative_path: rec.sha256 for rec in collector.records
                    },
                    runtime_identity=runtime_id,
                )

        # Final integrity verification if not already halted.
        if pre_snapshot is not None and final_integrity is None:
            post_snapshot = capture_directory_snapshot(target_root)
            final_integrity = compare_directory_snapshots(pre_snapshot, post_snapshot)
            if not final_integrity.unchanged:
                halted_for_integrity = True

        # Stage 8: Evidence finalization (manifest.json + optional Drive sync).
        ev_start = datetime.now(UTC)
        ev_t0 = time.perf_counter()
        ev_errors: list[str] = []
        manifest_path, manifest = collector.finalize_manifest()
        if self.sync_to_persistent:
            try:
                syncer = DriveSynchronizer(
                    run_id=effective_run_id,
                    staging_root=Path(self.profile.local_staging_root),
                    persistent_root=Path(self.profile.evidence_root),
                    write_fence=write_fence,
                )
                syncer.sync_run_directory()
            except DriveSyncError as exc:
                ev_errors.append(f"drive_sync_failed:{exc}")

        results_by_node["evidence_manifest"] = StageResult(
            stage_id=ValidationStageId.EVIDENCE_MANIFEST,
            status=ValidationStatus.FAILED if ev_errors else ValidationStatus.PASSED,
            provenance=ProvenanceTag.MEASURED,
            started_at=ev_start,
            completed_at=datetime.now(UTC),
            duration_s=round(time.perf_counter() - ev_t0, 4),
            summary=(
                f"Finalized manifest.json ({manifest.evidence_count} artifact(s))."
                if not ev_errors
                else f"Evidence finalization encountered errors ({len(ev_errors)})."
            ),
            errors=ev_errors,
            details={
                "manifest_path": manifest_path.as_posix(),
                "manifest_sha256": manifest.manifest_sha256,
            },
        )
        executed_nodes.append("evidence_manifest")

        # Stage 9: Final report generation.
        ordered_stage_results = [
            results_by_node[n.node_id]
            for n in self.dag_order
            if n.node_id in results_by_node
        ]
        hardware_verdict = self._determine_hardware_verdict(results_by_node)
        overall_status = self._determine_overall_status(
            results_by_node, integrity_violated=halted_for_integrity
        )

        # Ensure evidence_ids referenced by reused stages exist in report evidence list.
        known_ids = {rec.evidence_id for rec in collector.records}
        sanitized_stages: list[StageResult] = []
        for sr in ordered_stage_results:
            filtered_ids = [eid for eid in sr.evidence_ids if eid in known_ids]
            if len(filtered_ids) != len(sr.evidence_ids):
                sr = sr.model_copy(update={"evidence_ids": filtered_ids})
            sanitized_stages.append(sr)

        honesty = (
            f"Profile mode: {self.profile_mode.value}; live workload execution approved: "
            f"{live_plan.approved}; live workloads executed: False."
        )
        report = ValidationReport(
            run_id=effective_run_id,
            profile_name=self.profile.profile_name,
            execution_mode=(
                ExecutionMode.APPROVED_ACTIVE
                if live_plan.approved
                else ExecutionMode.READ_ONLY
            ),
            agent_source_root=self.profile.agent_source.agent_root,
            target_project_root=self.profile.target_project_root,
            evidence_output_dir=staging_run_dir.as_posix(),
            python_version=current_python_version,
            hardware_verdict=hardware_verdict,
            overall_status=overall_status,
            started_at=run_started_at,
            completed_at=datetime.now(UTC),
            stages=sanitized_stages,
            evidence=collector.records,
            target_integrity=final_integrity,
            honesty_statement=honesty,
        )

        generated = write_validation_reports(
            report,
            output_dir=staging_run_dir,
            write_fence=write_fence,
            environment_details={
                "profile_mode": self.profile_mode.value,
                "live_execution_approved": live_plan.approved,
                "executed_nodes": ", ".join(executed_nodes),
                "reused_nodes": ", ".join(reused_nodes) or "none",
            },
        )
        executed_nodes.append("reporting")

        return OrchestratorRunResult(
            run_id=effective_run_id,
            report=report,
            generated_reports=generated,
            live_execution_plan=live_plan,
            executed_nodes=executed_nodes,
            reused_nodes=reused_nodes,
            invalidated_nodes=sorted(invalidated_nodes),
            halted_for_integrity_violation=halted_for_integrity,
        )

    def _resolve_validator(
        self,
        stage_id: ValidationStageId,
        results_by_node: dict[str, StageResult],
    ) -> Validator:
        if stage_id in self._custom_validators:
            return self._custom_validators[stage_id]
        if stage_id == ValidationStageId.ENVIRONMENT:
            return EnvironmentValidator()
        if stage_id == ValidationStageId.DATABASE_READINESS:
            return _DatabaseReadinessValidator()
        if stage_id == ValidationStageId.BACKEND_TESTS:
            return BackendTestValidator()
        if stage_id == ValidationStageId.GPU:
            return GPUValidator()
        if stage_id == ValidationStageId.INFERENCE:
            gpu_details = (
                results_by_node["gpu"].details if "gpu" in results_by_node else {}
            )
            managed_pids: list[int] | None = None
            if self.vllm_parent_pid is not None:
                tree = discover_vllm_process_tree(
                    self.vllm_parent_pid, psutil_module=self._psutil_module
                )
                managed_pids = tree.managed_pids
            return InferenceValidator(
                confirm_colocation=self.confirm_colocation,
                gpu_uuid=gpu_details.get("gpu_uuid"),
                managed_vllm_pids=managed_pids,
                gpu_process_pids=gpu_details.get("gpu_process_pids"),
            )
        if stage_id == ValidationStageId.PERFORMANCE:
            return PerformanceValidator()
        raise ValueError(f"No validator registered for stage {stage_id.value!r}.")
