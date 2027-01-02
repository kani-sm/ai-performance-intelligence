"""Unit tests for Stage 1 core contracts, statuses, provenance, and evidence schemas."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from validation_agent.orchestrator.contracts import (
    EvidenceKind,
    EvidenceRecord,
    ExecutionMode,
    HardwareValidationVerdict,
    ProvenanceTag,
    RecommendationItem,
    RecommendationSeverity,
    StageResult,
    TargetIntegritySummary,
    ValidationReport,
    ValidationStageId,
    ValidationStatus,
)

VALID_SHA256 = "a" * 64


def _now() -> datetime:
    return datetime.now(UTC)


def _sample_evidence(evidence_id: str = "ev-1") -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=evidence_id,
        stage_id=ValidationStageId.ENVIRONMENT,
        kind=EvidenceKind.ENV_SNAPSHOT,
        relative_path="environment/env_snapshot.json",
        sha256=VALID_SHA256,
        size_bytes=512,
        provenance=ProvenanceTag.MEASURED,
        captured_at=_now(),
    )


def test_evidence_record_validates_strictly() -> None:
    record = _sample_evidence()
    assert record.sha256 == VALID_SHA256
    assert record.provenance == ProvenanceTag.MEASURED
    assert record.secret_scan_passed is True


@pytest.mark.parametrize(
    "bad_sha",
    [
        "abc123",
        "z" * 64,
        "a" * 63,
        "a" * 65,
    ],
)
def test_evidence_record_rejects_invalid_sha256(bad_sha: str) -> None:
    with pytest.raises(ValidationError):
        EvidenceRecord(
            evidence_id="ev-bad-sha",
            stage_id=ValidationStageId.ENVIRONMENT,
            kind=EvidenceKind.JSON_ARTIFACT,
            relative_path="env/out.json",
            sha256=bad_sha,
            size_bytes=10,
            provenance=ProvenanceTag.MEASURED,
            captured_at=_now(),
        )


@pytest.mark.parametrize(
    "bad_path",
    [
        "../escape.json",
        "subdir/../../escape.json",
        "/etc/passwd",
        "C:\\Windows\\System32\\cmd.exe",
        "good\x00bad.json",
        "",
    ],
)
def test_evidence_record_rejects_unsafe_relative_paths(bad_path: str) -> None:
    with pytest.raises(ValidationError):
        EvidenceRecord(
            evidence_id="ev-bad-path",
            stage_id=ValidationStageId.ENVIRONMENT,
            kind=EvidenceKind.JSON_ARTIFACT,
            relative_path=bad_path,
            sha256=VALID_SHA256,
            size_bytes=10,
            provenance=ProvenanceTag.MEASURED,
            captured_at=_now(),
        )


def test_evidence_record_rejects_failed_secret_scan_and_naive_timestamp() -> None:
    with pytest.raises(ValidationError):
        EvidenceRecord(
            evidence_id="ev-secret",
            stage_id=ValidationStageId.ENVIRONMENT,
            kind=EvidenceKind.LOG_EXCERPT,
            relative_path="env/log.txt",
            sha256=VALID_SHA256,
            size_bytes=10,
            provenance=ProvenanceTag.MEASURED,
            captured_at=_now(),
            secret_scan_passed=False,
        )

    with pytest.raises(ValidationError):
        EvidenceRecord(
            evidence_id="ev-naive-dt",
            stage_id=ValidationStageId.ENVIRONMENT,
            kind=EvidenceKind.LOG_EXCERPT,
            relative_path="env/log.txt",
            sha256=VALID_SHA256,
            size_bytes=10,
            provenance=ProvenanceTag.MEASURED,
            captured_at=datetime(2026, 1, 1, 12, 0, 0),
        )


def test_stage_result_rejects_invalid_status_and_provenance_contradictions() -> None:
    start = _now()
    end = start + timedelta(seconds=1)

    with pytest.raises(ValidationError):
        StageResult.model_validate(
            {
                "stage_id": "environment",
                "status": "NOT_A_VALID_STATUS",
                "provenance": "MEASURED",
                "started_at": start,
                "completed_at": end,
                "duration_s": 1.0,
                "summary": "Invalid status check",
            }
        )

    with pytest.raises(ValidationError):
        StageResult(
            stage_id=ValidationStageId.GPU,
            status=ValidationStatus.SKIPPED_NO_GPU,
            provenance=ProvenanceTag.MEASURED,
            started_at=start,
            completed_at=end,
            duration_s=1.0,
            summary="Cannot be MEASURED when skipped",
        )

    with pytest.raises(ValidationError):
        StageResult(
            stage_id=ValidationStageId.ENVIRONMENT,
            status=ValidationStatus.PASSED,
            provenance=ProvenanceTag.MEASURED,
            started_at=end,
            completed_at=start,
            duration_s=0.0,
            summary="completed_at precedes started_at",
        )


def test_validation_report_enforces_honesty_and_path_separation() -> None:
    start = _now()
    end = start + timedelta(seconds=5)
    ev = _sample_evidence("ev-env-1")
    env_stage = StageResult(
        stage_id=ValidationStageId.ENVIRONMENT,
        status=ValidationStatus.PASSED,
        provenance=ProvenanceTag.MEASURED,
        started_at=start,
        completed_at=end,
        duration_s=5.0,
        summary="Python 3.12 verified.",
        evidence_ids=[ev.evidence_id],
    )
    gpu_skipped = StageResult(
        stage_id=ValidationStageId.GPU,
        status=ValidationStatus.SKIPPED_NO_GPU,
        provenance=ProvenanceTag.UNAVAILABLE,
        started_at=start,
        completed_at=end,
        duration_s=0.1,
        summary="No GPU attached.",
    )
    integrity = TargetIntegritySummary(
        target_root="/content/drive/MyDrive/AIPI/target",
        files_checked=42,
        pre_run_digest=VALID_SHA256,
        post_run_digest=VALID_SHA256,
        unchanged=True,
    )

    # Valid CPU-only report succeeds.
    report = ValidationReport(
        run_id="run-001",
        profile_name="colab_cpu_py312",
        execution_mode=ExecutionMode.READ_ONLY,
        agent_source_root="/content/aipi_validation_agent",
        target_project_root="/content/drive/MyDrive/AIPI/target",
        evidence_output_dir="/content/drive/MyDrive/AIPI/validation_runs/run-001",
        python_version="3.12.3",
        hardware_verdict=HardwareValidationVerdict.CPU_ONLY_VERIFIED_NO_GPU,
        overall_status=ValidationStatus.PASSED,
        started_at=start,
        completed_at=end,
        stages=[env_stage, gpu_skipped],
        evidence=[ev],
        target_integrity=integrity,
        recommendations=[
            RecommendationItem(
                recommendation_id="rec-1",
                stage_id=ValidationStageId.GPU,
                severity=RecommendationSeverity.INFO,
                title="Attach L4 GPU runtime for hardware validation",
                rationale="Current runtime has no GPU attached.",
                evidence_ids=[ev.evidence_id],
                suggested_action="Switch Colab runtime to NVIDIA L4 when approved.",
            )
        ],
        honesty_statement="CPU-only validation executed; no real GPU validation was performed.",
    )
    assert report.overall_status == ValidationStatus.PASSED

    # Rejects claiming REAL_GPU_VALIDATED when GPU stage was skipped.
    with pytest.raises(ValidationError):
        ValidationReport(
            run_id="run-002",
            profile_name="colab_cpu_py312",
            execution_mode=ExecutionMode.READ_ONLY,
            agent_source_root="/content/aipi_validation_agent",
            target_project_root="/content/drive/MyDrive/AIPI/target",
            evidence_output_dir="/content/drive/MyDrive/AIPI/validation_runs/run-002",
            python_version="3.12.3",
            hardware_verdict=HardwareValidationVerdict.REAL_GPU_VALIDATED,
            overall_status=ValidationStatus.PASSED,
            started_at=start,
            completed_at=end,
            stages=[env_stage, gpu_skipped],
            evidence=[ev],
            honesty_statement="Invalid claim.",
        )

    # Rejects agent_source_root == target_project_root.
    with pytest.raises(ValidationError):
        ValidationReport(
            run_id="run-003",
            profile_name="colab_cpu_py312",
            execution_mode=ExecutionMode.READ_ONLY,
            agent_source_root="/content/drive/MyDrive/AIPI/target",
            target_project_root="/content/drive/MyDrive/AIPI/target",
            evidence_output_dir="/content/drive/MyDrive/AIPI/validation_runs/run-003",
            python_version="3.12.3",
            hardware_verdict=HardwareValidationVerdict.CPU_ONLY_VERIFIED_NO_GPU,
            overall_status=ValidationStatus.PASSED,
            started_at=start,
            completed_at=end,
            stages=[env_stage],
            evidence=[ev],
            honesty_statement="Invalid same-root report.",
        )
