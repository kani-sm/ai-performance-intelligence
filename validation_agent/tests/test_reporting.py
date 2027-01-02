"""Unit tests for Stage 2 JSON and Markdown validation report generation."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from validation_agent.evidence.collector import SecretLeakError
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
from validation_agent.orchestrator.safety import PathSafetyError, WriteFence
from validation_agent.reporting import (
    ReportGenerationError,
    render_report_markdown,
    write_validation_reports,
)

SHA_A = "a" * 64


def _build_sample_report(
    *,
    hardware_verdict: HardwareValidationVerdict = HardwareValidationVerdict.CPU_ONLY_VERIFIED_NO_GPU,
    gpu_status: ValidationStatus = ValidationStatus.SKIPPED_NO_GPU,
    gpu_provenance: ProvenanceTag = ProvenanceTag.UNAVAILABLE,
    summary_text: str = "Python 3.12 verified.",
) -> ValidationReport:
    start = datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC)
    end = start + timedelta(seconds=12)
    ev = EvidenceRecord(
        evidence_id="ev-env-1",
        stage_id=ValidationStageId.ENVIRONMENT,
        kind=EvidenceKind.ENV_SNAPSHOT,
        relative_path="environment/env_snapshot.json",
        sha256=SHA_A,
        size_bytes=256,
        provenance=ProvenanceTag.MEASURED,
        captured_at=end,
    )
    stages = [
        StageResult(
            stage_id=ValidationStageId.ENVIRONMENT,
            status=ValidationStatus.PASSED,
            provenance=ProvenanceTag.MEASURED,
            started_at=start,
            completed_at=end,
            duration_s=1.5,
            summary=summary_text,
            evidence_ids=[ev.evidence_id],
        ),
        StageResult(
            stage_id=ValidationStageId.GPU,
            status=gpu_status,
            provenance=gpu_provenance,
            started_at=start,
            completed_at=end,
            duration_s=0.2,
            summary="No GPU detected in Colab runtime."
            if gpu_status == ValidationStatus.SKIPPED_NO_GPU
            else "NVIDIA L4 verified via NVML.",
            warnings=["GPU runtime not attached."]
            if gpu_status == ValidationStatus.SKIPPED_NO_GPU
            else [],
        ),
    ]
    integrity = TargetIntegritySummary(
        target_root="/content/drive/MyDrive/AIPI/working_project_from_backup",
        files_checked=120,
        pre_run_digest=SHA_A,
        post_run_digest=SHA_A,
        unchanged=True,
        skipped_symlinks=["data/latest_link"],
    )
    return ValidationReport(
        run_id="aipi_val_20260601T100000Z_12345678",
        profile_name="colab_cpu_py312",
        execution_mode=ExecutionMode.READ_ONLY,
        agent_source_root="/content/aipi_validation_agent",
        target_project_root="/content/drive/MyDrive/AIPI/working_project_from_backup",
        evidence_output_dir="/content/drive/MyDrive/AIPI/validation_runs/aipi_val_1",
        python_version="3.12.3",
        hardware_verdict=hardware_verdict,
        overall_status=ValidationStatus.NEEDS_REVIEW
        if gpu_status == ValidationStatus.SKIPPED_NO_GPU
        else ValidationStatus.PASSED,
        started_at=start,
        completed_at=end,
        stages=stages,
        evidence=[ev],
        target_integrity=integrity,
        recommendations=[
            RecommendationItem(
                recommendation_id="rec-gpu-1",
                stage_id=ValidationStageId.GPU,
                severity=RecommendationSeverity.INFO,
                title="Run on NVIDIA L4 for hardware validation",
                rationale="Current session ran on CPU-only Colab runtime.",
                evidence_ids=[ev.evidence_id],
                suggested_action="Select L4 GPU runtime in Colab before Stage 4 live checks.",
            )
        ],
        honesty_statement="CPU-only validation executed; no real GPU validation was performed.",
    )


def test_write_validation_reports_generates_valid_json_and_markdown(
    tmp_path: Path,
) -> None:
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    out_dir = tmp_path / "validation_runs" / "run_1"
    out_dir.mkdir(parents=True)
    fence = WriteFence(
        allowed_write_roots=[tmp_path / "validation_runs"], forbidden_roots=[target_dir]
    )

    report = _build_sample_report()
    generated = write_validation_reports(
        report,
        output_dir=out_dir,
        write_fence=fence,
        environment_details={"gpu_uuid": "UNAVAILABLE", "colab_runtime": "CPU"},
    )

    json_path = Path(generated.json_path)
    md_path = Path(generated.markdown_path)
    assert json_path.is_file()
    assert md_path.is_file()

    # Round-trip JSON schema validation.
    parsed = ValidationReport.model_validate(
        json.loads(json_path.read_text(encoding="utf-8"))
    )
    assert parsed.run_id == report.run_id
    assert parsed.hardware_verdict == HardwareValidationVerdict.CPU_ONLY_VERIFIED_NO_GPU
    assert parsed.overall_status == ValidationStatus.NEEDS_REVIEW

    md_text = md_path.read_text(encoding="utf-8")
    assert "CPU-ONLY VALIDATION ONLY" in md_text
    assert SHA_A in md_text
    assert "data/latest_link" in md_text
    assert "Run on NVIDIA L4 for hardware validation" in md_text

    # Refuses silent overwrite of existing finalized report.
    with pytest.raises(ReportGenerationError):
        write_validation_reports(report, output_dir=out_dir, write_fence=fence)


def test_report_distinguishes_verified_gpu_from_cpu_only() -> None:
    gpu_report = _build_sample_report(
        hardware_verdict=HardwareValidationVerdict.REAL_GPU_VALIDATED,
        gpu_status=ValidationStatus.PASSED,
        gpu_provenance=ProvenanceTag.MEASURED,
    )
    gpu_md = render_report_markdown(gpu_report)
    assert "REAL NVIDIA GPU VALIDATION COMPLETED" in gpu_md
    assert "CPU-ONLY VALIDATION ONLY" not in gpu_md


def test_report_generation_rejects_secrets_and_write_fence_violations(
    tmp_path: Path,
) -> None:
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    out_dir = tmp_path / "validation_runs" / "run_secret"
    out_dir.mkdir(parents=True)
    fence = WriteFence(
        allowed_write_roots=[tmp_path / "validation_runs"], forbidden_roots=[target_dir]
    )

    leaking_report = _build_sample_report(
        summary_text="Leaked token hf_SECRETTOKEN123456789"
    )
    with pytest.raises(SecretLeakError):
        write_validation_reports(leaking_report, output_dir=out_dir, write_fence=fence)
    assert not (out_dir / "validation_report.json").exists()
    assert not (out_dir / "validation_report.md").exists()

    clean_report = _build_sample_report()
    with pytest.raises(PathSafetyError):
        write_validation_reports(clean_report, output_dir=target_dir, write_fence=fence)
