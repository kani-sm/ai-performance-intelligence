"""Isolated unit tests for Stage 5 Central Orchestrator DAG, resume, and approval gates."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from validation_agent.config.schema import (
    AgentDistributionMode,
    AgentSourceDistribution,
    EnvironmentType,
    ValidationProfileConfig,
)
from validation_agent.evidence.integrity import capture_directory_snapshot
from validation_agent.orchestrator.approval import (
    ExecutionProfileMode,
    LiveExecutionApproval,
    verify_live_execution_approval,
)
from validation_agent.orchestrator.contracts import (
    ProvenanceTag,
    StageResult,
    ValidationStageId,
    ValidationStatus,
)
from validation_agent.orchestrator.dag import (
    DEFAULT_VALIDATION_DAG,
    ValidationOrchestrator,
    compute_invalidated_nodes,
    compute_topological_order,
)
from validation_agent.validators.base import ValidatorContext


class _StubValidator:
    """Configurable validator stub recording call counts for DAG & resume tests."""

    def __init__(
        self,
        stage_id: ValidationStageId,
        *,
        status: ValidationStatus = ValidationStatus.PASSED,
        provenance: ProvenanceTag = ProvenanceTag.MEASURED,
        raise_exc: Exception | None = None,
        side_effect: Callable[[ValidatorContext], None] | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.stage_id = stage_id
        self.status = status
        self.provenance = provenance
        self.raise_exc = raise_exc
        self.side_effect = side_effect
        self.details = details or {}
        self.call_count = 0

    def run(self, context: ValidatorContext) -> StageResult:
        self.call_count += 1
        if self.side_effect is not None:
            self.side_effect(context)
        if self.raise_exc is not None:
            raise self.raise_exc
        now = datetime.now(UTC)
        return StageResult(
            stage_id=self.stage_id,
            status=self.status,
            provenance=self.provenance,
            started_at=now,
            completed_at=now,
            duration_s=0.01,
            summary=f"{self.stage_id.value}: {self.status.value}",
            details=self.details,
        )


def _make_profile(
    tmp_path: Path,
    *,
    create_target: bool = True,
    require_gpu: bool = False,
) -> tuple[ValidationProfileConfig, Path]:
    target_root = tmp_path / "working_project_from_backup"
    if create_target:
        (target_root / "backend").mkdir(parents=True, exist_ok=True)
        (target_root / "AGENTS.md").write_text("# AGENTS\n", encoding="utf-8")
    staging_root = tmp_path / "staging"
    evidence_root = tmp_path / "evidence"
    agent_root = tmp_path / "agent_src"
    agent_root.mkdir(parents=True, exist_ok=True)

    profile = ValidationProfileConfig(
        profile_name="dag_test_profile",
        environment_type=EnvironmentType.LOCAL_TEST,
        require_gpu=require_gpu,
        require_drive_mount=False,
        agent_source=AgentSourceDistribution(
            mode=AgentDistributionMode.LOCAL_PATH,
            agent_root=agent_root.resolve().as_posix(),
        ),
        target_project_root=target_root.resolve().as_posix(),
        evidence_root=evidence_root.resolve().as_posix(),
        local_staging_root=staging_root.resolve().as_posix(),
    )
    return profile, target_root


def _all_pass_validators() -> dict[ValidationStageId, _StubValidator]:
    return {
        ValidationStageId.ENVIRONMENT: _StubValidator(ValidationStageId.ENVIRONMENT),
        ValidationStageId.DATABASE_READINESS: _StubValidator(
            ValidationStageId.DATABASE_READINESS
        ),
        ValidationStageId.BACKEND_TESTS: _StubValidator(
            ValidationStageId.BACKEND_TESTS
        ),
        ValidationStageId.GPU: _StubValidator(
            ValidationStageId.GPU,
            details={"gpu_uuid": "GPU-l4-1111", "gpu_model": "NVIDIA L4"},
        ),
        ValidationStageId.INFERENCE: _StubValidator(ValidationStageId.INFERENCE),
        ValidationStageId.PERFORMANCE: _StubValidator(ValidationStageId.PERFORMANCE),
    }


def test_topological_order_and_full_dag_execution_with_complete_reports(
    tmp_path: Path,
) -> None:
    order = [n.node_id for n in compute_topological_order(DEFAULT_VALIDATION_DAG)]
    assert order.index("safety_preflight") < order.index("environment")
    assert order.index("environment") < order.index("backend_tests")
    assert order.index("gpu") < order.index("inference")
    assert order.index("performance") < order.index("evidence_manifest")
    assert order.index("evidence_manifest") < order.index("reporting")

    profile, _ = _make_profile(tmp_path)
    stubs = _all_pass_validators()
    orch = ValidationOrchestrator(profile=profile, validators=stubs)
    out = orch.run(run_id="run_full_01")

    assert out.report.overall_status == ValidationStatus.PASSED
    assert out.report.target_integrity is not None
    assert out.report.target_integrity.unchanged is True
    assert out.live_execution_plan.approved is False
    assert out.live_execution_plan.executed is False
    assert out.generated_reports is not None
    assert Path(out.generated_reports.json_path).is_file()
    assert Path(out.generated_reports.markdown_path).is_file()
    md = Path(out.generated_reports.markdown_path).read_text(encoding="utf-8")
    assert "static_validation" in md
    assert "live workload execution approved: False" in md


def test_independent_failure_gpu_unavailable_and_inference_unavailable_isolation(
    tmp_path: Path,
) -> None:
    # 1. Backend tests fail, but database_readiness, gpu, and performance still run and pass.
    profile1, _ = _make_profile(tmp_path / "indep")
    stubs1 = _all_pass_validators()
    stubs1[ValidationStageId.BACKEND_TESTS] = _StubValidator(
        ValidationStageId.BACKEND_TESTS, status=ValidationStatus.FAILED
    )
    out1 = ValidationOrchestrator(profile=profile1, validators=stubs1).run(
        run_id="run_indep"
    )
    by_stage1 = {s.stage_id: s.status for s in out1.report.stages}
    assert out1.report.overall_status == ValidationStatus.FAILED
    assert by_stage1[ValidationStageId.BACKEND_TESTS] == ValidationStatus.FAILED
    assert by_stage1[ValidationStageId.ENVIRONMENT] == ValidationStatus.PASSED
    assert by_stage1[ValidationStageId.GPU] == ValidationStatus.PASSED
    assert by_stage1[ValidationStageId.PERFORMANCE] == ValidationStatus.PASSED

    # 2. GPU unavailable + inference unavailable -> backend tests & static perf still pass.
    profile2, _ = _make_profile(tmp_path / "nogpu")
    stubs2 = _all_pass_validators()
    stubs2[ValidationStageId.GPU] = _StubValidator(
        ValidationStageId.GPU,
        status=ValidationStatus.SKIPPED_NO_GPU,
        provenance=ProvenanceTag.UNAVAILABLE,
    )
    stubs2[ValidationStageId.INFERENCE] = _StubValidator(
        ValidationStageId.INFERENCE,
        status=ValidationStatus.UNAVAILABLE,
        provenance=ProvenanceTag.UNAVAILABLE,
    )
    out2 = ValidationOrchestrator(profile=profile2, validators=stubs2).run(
        run_id="run_nogpu"
    )
    by_stage2 = {s.stage_id: s.status for s in out2.report.stages}
    assert by_stage2[ValidationStageId.BACKEND_TESTS] == ValidationStatus.PASSED
    assert by_stage2[ValidationStageId.PERFORMANCE] == ValidationStatus.PASSED
    assert out2.report.overall_status == ValidationStatus.NEEDS_REVIEW


def test_upstream_failure_preflight_failure_exception_and_target_mutation_halt(
    tmp_path: Path,
) -> None:
    # 1. Safety preflight failure (missing target root) blocks all downstream stages.
    profile_pf, _ = _make_profile(tmp_path / "pf", create_target=False)
    stubs_pf = _all_pass_validators()
    out_pf = ValidationOrchestrator(profile=profile_pf, validators=stubs_pf).run(
        run_id="run_pf"
    )
    assert out_pf.report.overall_status == ValidationStatus.BLOCKED
    assert all(stub.call_count == 0 for stub in stubs_pf.values())

    # 2. Upstream environment failure blocks downstream stages.
    profile_env, _ = _make_profile(tmp_path / "envfail")
    stubs_env = _all_pass_validators()
    stubs_env[ValidationStageId.ENVIRONMENT] = _StubValidator(
        ValidationStageId.ENVIRONMENT, status=ValidationStatus.FAILED
    )
    out_env = ValidationOrchestrator(profile=profile_env, validators=stubs_env).run(
        run_id="run_envfail"
    )
    by_stage_env = {s.stage_id: s.status for s in out_env.report.stages}
    assert by_stage_env[ValidationStageId.BACKEND_TESTS] == ValidationStatus.BLOCKED
    assert by_stage_env[ValidationStageId.GPU] == ValidationStatus.BLOCKED
    assert by_stage_env[ValidationStageId.PERFORMANCE] == ValidationStatus.BLOCKED

    # 3. Unexpected exception captured as FAILED (never silently passed).
    profile_exc, _ = _make_profile(tmp_path / "exc")
    stubs_exc = _all_pass_validators()
    stubs_exc[ValidationStageId.GPU] = _StubValidator(
        ValidationStageId.GPU,
        raise_exc=RuntimeError("boom HF_TOKEN=hf_SECRET1234567890"),
    )
    out_exc = ValidationOrchestrator(profile=profile_exc, validators=stubs_exc).run(
        run_id="run_exc"
    )
    gpu_stage = next(
        s for s in out_exc.report.stages if s.stage_id == ValidationStageId.GPU
    )
    assert gpu_stage.status == ValidationStatus.FAILED
    assert any("unexpected_exception" in e for e in gpu_stage.errors)
    assert all("hf_SECRET1234567890" not in e for e in gpu_stage.errors)

    # 4. Target-project mutation halts the run immediately.
    profile_mut, target_mut = _make_profile(tmp_path / "mut")
    stubs_mut = _all_pass_validators()
    stubs_mut[ValidationStageId.ENVIRONMENT] = _StubValidator(
        ValidationStageId.ENVIRONMENT,
        side_effect=lambda _ctx: (target_mut / "unauthorized.tmp").write_text(
            "x", encoding="utf-8"
        ),
    )
    out_mut = ValidationOrchestrator(profile=profile_mut, validators=stubs_mut).run(
        run_id="run_mut"
    )
    assert out_mut.halted_for_integrity_violation is True
    assert out_mut.report.overall_status == ValidationStatus.FAILED
    assert stubs_mut[ValidationStageId.BACKEND_TESTS].call_count == 0
    assert stubs_mut[ValidationStageId.GPU].call_count == 0


def test_checkpoint_resume_invalidation_and_corruption_handling(tmp_path: Path) -> None:
    profile, target_root = _make_profile(tmp_path)
    stubs1 = _all_pass_validators()
    orch1 = ValidationOrchestrator(profile=profile, validators=stubs1)
    first = orch1.run(run_id="run_resume_src")
    ckpt_path = Path(profile.local_staging_root) / "run_resume_src" / "checkpoint.json"
    assert ckpt_path.is_file()

    # Build prior fingerprints matching current state except GPU input changed ->
    # environment/backend_tests/db/performance reused; gpu & inference invalidated and rerun!
    snap = capture_directory_snapshot(target_root)
    prior_results = {
        "environment": next(
            s
            for s in first.report.stages
            if s.stage_id == ValidationStageId.ENVIRONMENT
        ),
        "database_readiness": next(
            s
            for s in first.report.stages
            if s.stage_id == ValidationStageId.DATABASE_READINESS
        ),
        "backend_tests": next(
            s
            for s in first.report.stages
            if s.stage_id == ValidationStageId.BACKEND_TESTS
        ),
        "gpu": next(
            s for s in first.report.stages if s.stage_id == ValidationStageId.GPU
        ),
        "inference": next(
            s for s in first.report.stages if s.stage_id == ValidationStageId.INFERENCE
        ),
        "performance": next(
            s
            for s in first.report.stages
            if s.stage_id == ValidationStageId.PERFORMANCE
        ),
    }
    import hashlib
    import json

    def _fp(override: dict[str, Any] | None = None) -> str:
        payload = {
            "target_digest": snap.aggregate_sha256,
            "profile": profile.profile_name,
            "override": override or {},
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    prior_fps = {n.node_id: _fp() for n in DEFAULT_VALIDATION_DAG}
    invalidated = compute_invalidated_nodes(
        DEFAULT_VALIDATION_DAG,
        prior_fingerprints=prior_fps,
        current_fingerprints={**prior_fps, "gpu": _fp({"driver": "560"})},
    )
    assert {"gpu", "inference", "evidence_manifest", "reporting"} <= invalidated
    assert "environment" not in invalidated
    assert "backend_tests" not in invalidated

    stubs2 = _all_pass_validators()
    resumed = ValidationOrchestrator(profile=profile, validators=stubs2).run(
        run_id="run_resume_dst",
        resume_checkpoint_path=ckpt_path,
        prior_stage_results=prior_results,
        prior_input_fingerprints=prior_fps,
        stage_input_overrides={"gpu": {"driver": "560"}},
    )
    assert "environment" in resumed.reused_nodes
    assert "backend_tests" in resumed.reused_nodes
    assert stubs2[ValidationStageId.ENVIRONMENT].call_count == 0
    assert stubs2[ValidationStageId.BACKEND_TESTS].call_count == 0
    assert stubs2[ValidationStageId.GPU].call_count == 1
    assert stubs2[ValidationStageId.INFERENCE].call_count == 1

    # Corrupted checkpoint blocks resume cleanly at safety_preflight.
    ckpt_path.write_text("{corrupt", encoding="utf-8")
    stubs3 = _all_pass_validators()
    corrupt_res = ValidationOrchestrator(profile=profile, validators=stubs3).run(
        run_id="run_resume_corrupt",
        resume_checkpoint_path=ckpt_path,
        prior_stage_results=prior_results,
    )
    assert corrupt_res.report.overall_status == ValidationStatus.BLOCKED
    assert stubs3[ValidationStageId.ENVIRONMENT].call_count == 0


def test_live_execution_approval_gate_and_static_profile_enforcement(
    tmp_path: Path,
) -> None:
    profile, target_root = _make_profile(tmp_path)
    digest = capture_directory_snapshot(target_root).aggregate_sha256

    # 1. Static profile never approves live execution even if approval token is supplied.
    approval = LiveExecutionApproval(
        run_id="run_live_01",
        approved_by="operator",
        approved_at=datetime.now(UTC),
        scope="Run E negative control",
        target_project_digest=digest,
        explicit_confirmation=True,
    )
    static_plan = verify_live_execution_approval(
        profile_mode=ExecutionProfileMode.STATIC_VALIDATION,
        run_id="run_live_01",
        target_project_digest=digest,
        approval=approval,
    )
    assert static_plan.approved is False
    assert "static_validation_forbids_live_workloads" in static_plan.blocking_reasons

    # 2. Approved live mode without approval blocks at preflight.
    stubs_no_app = _all_pass_validators()
    res_no_app = ValidationOrchestrator(
        profile=profile,
        profile_mode=ExecutionProfileMode.APPROVED_LIVE_VALIDATION,
        validators=stubs_no_app,
    ).run(run_id="run_live_02")
    assert res_no_app.report.overall_status == ValidationStatus.BLOCKED
    assert res_no_app.live_execution_plan.approved is False
    assert stubs_no_app[ValidationStageId.ENVIRONMENT].call_count == 0

    # 3. Approval from another run_id is rejected (non-persistent per-run approval).
    wrong_run_plan = verify_live_execution_approval(
        profile_mode=ExecutionProfileMode.APPROVED_LIVE_VALIDATION,
        run_id="run_live_03",
        target_project_digest=digest,
        approval=approval,
    )
    assert wrong_run_plan.approved is False
    assert any("approval_run_id_mismatch" in r for r in wrong_run_plan.blocking_reasons)

    # 4. Valid per-run approval succeeds and builds non-executing LiveExecutionPlan.
    stubs_ok = _all_pass_validators()
    res_ok = ValidationOrchestrator(
        profile=profile,
        profile_mode=ExecutionProfileMode.APPROVED_LIVE_VALIDATION,
        validators=stubs_ok,
    ).run(run_id="run_live_01", live_approval=approval)
    assert res_ok.live_execution_plan.approved is True
    assert res_ok.live_execution_plan.executed is False
    assert res_ok.report.overall_status == ValidationStatus.PASSED
