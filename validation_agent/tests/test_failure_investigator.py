"""Isolated unit tests for Stage 6 read-only FailureInvestigator."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from validation_agent.agents import (
    FailureCategory,
    FailureInvestigator,
    FindingConfidence,
    persist_investigation_artifacts,
)
from validation_agent.evidence.collector import EvidenceCollector
from validation_agent.orchestrator.contracts import (
    EvidenceKind,
    ProvenanceTag,
    StageResult,
    ValidationStageId,
    ValidationStatus,
)
from validation_agent.orchestrator.safety import WriteFence

SNAP_A = "a" * 64
SNAP_B = "b" * 64


def _make_evidence_dir(tmp_path: Path) -> tuple[Path, WriteFence, EvidenceCollector]:
    target = tmp_path / "target"
    target.mkdir(parents=True, exist_ok=True)
    run_dir = tmp_path / "validation_runs" / "run_001"
    run_dir.mkdir(parents=True, exist_ok=True)
    fence = WriteFence(
        allowed_write_roots=[tmp_path / "validation_runs"],
        forbidden_roots=[target],
    )
    collector = EvidenceCollector(run_id="run_001", run_dir=run_dir, write_fence=fence)
    return run_dir, fence, collector


def _stage(
    stage_id: ValidationStageId,
    status: ValidationStatus,
    *,
    errors: list[str] | None = None,
    warnings: list[str] | None = None,
    evidence_ids: list[str] | None = None,
    summary: str = "Stage completed.",
) -> StageResult:
    now = datetime.now(UTC)
    return StageResult(
        stage_id=stage_id,
        status=status,
        provenance=(
            ProvenanceTag.UNAVAILABLE
            if status in {ValidationStatus.SKIPPED_NO_GPU, ValidationStatus.UNAVAILABLE}
            else ProvenanceTag.MEASURED
        ),
        started_at=now,
        completed_at=now,
        duration_s=0.1,
        summary=summary,
        errors=errors or [],
        warnings=warnings or [],
        evidence_ids=evidence_ids or [],
    )


def test_confirmed_root_cause_skips_redundant_probes_and_persists_separately(
    tmp_path: Path,
) -> None:
    run_dir, fence, collector = _make_evidence_dir(tmp_path)
    ev = collector.collect_text(
        stage_id=ValidationStageId.ENVIRONMENT,
        kind=EvidenceKind.LOG_EXCERPT,
        relative_path="environment/env.log",
        content="Python 3.12 is mandatory, found 3.11.9; HF_TOKEN=hf_SECRET1234567890\n",
        provenance=ProvenanceTag.MEASURED,
        evidence_id="ev-env-1",
    )
    stage = _stage(
        ValidationStageId.ENVIRONMENT,
        ValidationStatus.BLOCKED,
        errors=[
            "Python 3.12 is mandatory, but detected '3.11.9'. HF_TOKEN=hf_SECRET1234567890"
        ],
        evidence_ids=[ev.evidence_id],
    )

    probe_calls = 0

    def _expensive_probe(_stage: str) -> dict[str, object]:
        nonlocal probe_calls
        probe_calls += 1
        return {"hint": "should not run"}

    res = FailureInvestigator(read_only_probe=_expensive_probe).investigate(
        original_run_id="run_001",
        stage_result=stage,
        evidence_records=collector.records,
        evidence_run_dir=run_dir,
        project_snapshot_digest=SNAP_A,
        current_project_digest=SNAP_A,
    )

    assert probe_calls == 0
    assert res.probes_executed == 0
    assert res.repair_actions_executed is False
    assert res.evidence_verified is True
    assert len(res.findings) == 1
    assert res.findings[0].category == FailureCategory.PYTHON_VERSION_MISMATCH
    assert res.findings[0].status == FindingConfidence.CONFIRMED
    assert all("hf_SECRET1234567890" not in f for f in res.findings[0].observed_facts)

    # Recommendation conversion and non-overwriting persistence.
    recs = res.to_recommendations()
    assert len(recs) == 1
    json_p, md_p = persist_investigation_artifacts(
        res, output_dir=run_dir, write_fence=fence
    )
    assert json_p.is_file() and md_p.is_file()
    assert (run_dir / "environment" / "env.log").is_file()
    assert "hf_SECRET1234567890" not in json_p.read_text(encoding="utf-8")


def test_likely_upstream_multiple_findings_possible_and_unresolved(
    tmp_path: Path,
) -> None:
    run_dir, _, _collector = _make_evidence_dir(tmp_path)

    # 1. Likely cause from correlated upstream failure.
    upstream_env = _stage(
        ValidationStageId.ENVIRONMENT, ValidationStatus.FAILED, errors=["env failed"]
    )
    blocked_bt = _stage(
        ValidationStageId.BACKEND_TESTS,
        ValidationStatus.BLOCKED,
        errors=["Blocked by upstream stage 'environment'."],
    )
    res_up = FailureInvestigator().investigate(
        original_run_id="run_001",
        stage_result=blocked_bt,
        evidence_records=[],
        evidence_run_dir=run_dir,
        project_snapshot_digest=SNAP_A,
        upstream_results={ValidationStageId.ENVIRONMENT: upstream_env},
    )
    assert any(f.status == FindingConfidence.LIKELY for f in res_up.findings)

    # 2. Multiple independent findings in one stage.
    multi_stage = _stage(
        ValidationStageId.ENVIRONMENT,
        ValidationStatus.FAILED,
        errors=[
            "Missing required core backend packages: ['fastapi']",
            "Read-only DB schema readiness check failed: ['missing_tables']",
        ],
    )
    res_multi = FailureInvestigator().investigate(
        original_run_id="run_001",
        stage_result=multi_stage,
        evidence_records=[],
        evidence_run_dir=run_dir,
        project_snapshot_digest=SNAP_A,
    )
    cats = {f.category for f in res_multi.findings}
    assert FailureCategory.MISSING_DEPENDENCIES in cats
    assert FailureCategory.SQLITE_DB_UNAVAILABLE_OR_UNREADABLE in cats

    # 3. Possible cause via supplementary probe when direct cause is absent.
    vague_stage = _stage(
        ValidationStageId.GPU,
        ValidationStatus.FAILED,
        errors=["opaque driver error 0x99"],
    )
    res_poss = FailureInvestigator(
        read_only_probe=lambda _s: {
            "hint": "CUDA driver minor version mismatch suspected"
        }
    ).investigate(
        original_run_id="run_001",
        stage_result=vague_stage,
        evidence_records=[],
        evidence_run_dir=run_dir,
        project_snapshot_digest=SNAP_A,
    )
    assert res_poss.probes_executed == 1
    assert res_poss.findings[0].status == FindingConfidence.POSSIBLE

    # 4. Unresolved failure when no pattern matches and no probe helps.
    res_unres = FailureInvestigator().investigate(
        original_run_id="run_001",
        stage_result=vague_stage,
        evidence_records=[],
        evidence_run_dir=run_dir,
        project_snapshot_digest=SNAP_A,
    )
    assert res_unres.findings[0].category == FailureCategory.UNRESOLVED
    assert res_unres.findings[0].status == FindingConfidence.UNRESOLVED


def test_stale_snapshot_checksum_mismatch_malformed_probe_and_skipped_stage(
    tmp_path: Path,
) -> None:
    run_dir, _, collector = _make_evidence_dir(tmp_path)
    ev = collector.collect_text(
        stage_id=ValidationStageId.BACKEND_TESTS,
        kind=EvidenceKind.LOG_EXCERPT,
        relative_path="backend_tests/pytest.log",
        content="pytest failed with exit code 1\n",
        provenance=ProvenanceTag.MEASURED,
        evidence_id="ev-bt-1",
    )

    # 1. Stale project snapshot detected immediately.
    failed_bt = _stage(
        ValidationStageId.BACKEND_TESTS,
        ValidationStatus.FAILED,
        errors=["pytest failed with exit code 1"],
        evidence_ids=[ev.evidence_id],
    )
    res_stale = FailureInvestigator().investigate(
        original_run_id="run_001",
        stage_result=failed_bt,
        evidence_records=collector.records,
        evidence_run_dir=run_dir,
        project_snapshot_digest=SNAP_A,
        current_project_digest=SNAP_B,
    )
    assert res_stale.evidence_verified is False
    assert (
        res_stale.findings[0].category == FailureCategory.CHECKPOINT_CORRUPTION_OR_STALE
    )

    # 2. Evidence checksum mismatch caps confidence and flags checksum failure.
    (run_dir / "backend_tests" / "pytest.log").write_text(
        "tampered!\n", encoding="utf-8"
    )
    res_tampered = FailureInvestigator().investigate(
        original_run_id="run_001",
        stage_result=failed_bt,
        evidence_records=collector.records,
        evidence_run_dir=run_dir,
        project_snapshot_digest=SNAP_A,
    )
    assert res_tampered.evidence_verified is False
    assert any(
        f.category == FailureCategory.EVIDENCE_SYNC_OR_CHECKSUM_FAILURE
        for f in res_tampered.findings
    )
    bt_findings = [
        f
        for f in res_tampered.findings
        if f.category == FailureCategory.BACKEND_TEST_FAILURE
    ]
    assert bt_findings and bt_findings[0].status == FindingConfidence.POSSIBLE

    # 3. Malformed probe output and timeout handled cleanly.
    vague = _stage(ValidationStageId.GPU, ValidationStatus.FAILED, errors=["unknown"])
    res_to = FailureInvestigator(
        read_only_probe=lambda _s: {"timed_out": True}
    ).investigate(
        original_run_id="run_001",
        stage_result=vague,
        evidence_records=[],
        evidence_run_dir=run_dir,
        project_snapshot_digest=SNAP_A,
    )
    assert any(
        f.category == FailureCategory.SUBPROCESS_ERROR_OR_TIMEOUT
        for f in res_to.findings
    )

    res_mal = FailureInvestigator(
        read_only_probe=lambda _s: "not-a-dict"  # type: ignore[arg-type,return-value]
    ).investigate(
        original_run_id="run_001",
        stage_result=vague,
        evidence_records=[],
        evidence_run_dir=run_dir,
        project_snapshot_digest=SNAP_A,
    )
    assert any("malformed non-dict" in w for w in res_mal.warnings)

    # 4. Skipped / unavailable stage is NOT reinterpreted as a failure.
    skipped_gpu = _stage(ValidationStageId.GPU, ValidationStatus.SKIPPED_NO_GPU)
    res_skip = FailureInvestigator().investigate(
        original_run_id="run_001",
        stage_result=skipped_gpu,
        evidence_records=[],
        evidence_run_dir=run_dir,
        project_snapshot_digest=SNAP_A,
    )
    assert res_skip.findings == []
    assert any("non-failure status" in w for w in res_skip.warnings)
