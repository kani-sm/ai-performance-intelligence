"""Tests for ORM model creation, relationships, and database constraints."""

from datetime import UTC, datetime

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.enums import (
    BenchmarkStatus,
    ExperimentOutcome,
    FindingSeverity,
    FindingStatus,
    ProvenanceTag,
    QualityStatus,
)
from app.data.models import (
    BenchmarkRun,
    BottleneckFinding,
    ExperimentComparison,
    HardwareProfile,
    MetricSample,
    ModelSpec,
    Workload,
)


def _create_base_entities(db_session: Session) -> tuple[ModelSpec, HardwareProfile, Workload]:
    model_spec = ModelSpec(
        model_name="example/test-model",
        num_layers=32,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        weight_dtype="bfloat16",
        kv_dtype="bfloat16",
    )
    hardware = HardwareProfile(
        gpu_model="Example GPU",
        memory_type="GDDR6X",
        peak_memory_bandwidth_gbps=None,
        hardware_spec_provenance=ProvenanceTag.UNAVAILABLE.value,
        discovered_fields_json={"driver_version": "example"},
        theoretical_fields_json={"memory_bus_width_bits": 384},
    )
    workload = Workload(
        workload_name="unit-test-workload",
        workload_type="text_generation",
        prompt_length=512,
        output_length=128,
        seed=42,
        cache_control="unique_prefixes",
    )
    db_session.add_all([model_spec, hardware, workload])
    db_session.commit()
    return model_spec, hardware, workload


def test_create_all_models_and_relationships(db_session: Session) -> None:
    model_spec, hardware, workload = _create_base_entities(db_session)

    baseline = BenchmarkRun(
        workload_id=workload.id,
        model_spec_id=model_spec.id,
        hardware_profile_id=hardware.id,
        status=BenchmarkStatus.COMPLETED.value,
        full_vllm_launch_command="vllm serve example/test-model --dtype bfloat16",
        vllm_version="0.0.0-test",
        repetition_group_id="group-1",
        repetition_index=0,
        warmup_request_count=2,
        measured_request_count=10,
        started_at=datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
        completed_at=datetime(2026, 1, 1, 0, 1, 0, tzinfo=UTC),
    )
    candidate = BenchmarkRun(
        workload_id=workload.id,
        model_spec_id=model_spec.id,
        hardware_profile_id=hardware.id,
        status=BenchmarkStatus.COMPLETED.value,
        full_vllm_launch_command="vllm serve example/test-model --dtype float16",
        vllm_version="0.0.0-test",
        repetition_group_id="group-2",
        repetition_index=0,
    )
    db_session.add_all([baseline, candidate])
    db_session.commit()

    sample_unavailable = MetricSample(
        benchmark_id=baseline.id,
        metric_name="dram_bandwidth_achieved_gbps",
        value=None,
        unit="GB/s",
        timestamp=datetime(2026, 1, 1, 0, 0, 30, tzinfo=UTC),
        source="unit_test_fixture",
        provenance=ProvenanceTag.UNAVAILABLE.value,
    )
    sample_simulated = MetricSample(
        benchmark_id=baseline.id,
        metric_name="request_ttft_ms",
        value=1.0,
        unit="ms",
        timestamp=datetime(2026, 1, 1, 0, 0, 30, tzinfo=UTC),
        source="unit_test_fixture",
        provenance=ProvenanceTag.SIMULATED.value,
        raw_metric_name="fixture_ttft_seconds",
    )
    db_session.add_all([sample_unavailable, sample_simulated])
    db_session.flush()

    finding = BottleneckFinding(
        benchmark_id=baseline.id,
        category="MEMORY_BANDWIDTH_BOUND",
        severity=FindingSeverity.INFO.value,
        status=FindingStatus.INSUFFICIENT_EVIDENCE.value,
        explanation="Achieved DRAM bandwidth counter is unavailable in test fixture.",
        supporting_metric_ids=[sample_unavailable.id],
        missing_evidence_json=["dram_bandwidth_achieved_gbps"],
        provenance=ProvenanceTag.UNAVAILABLE.value,
    )
    comparison = ExperimentComparison(
        baseline_run_id=baseline.id,
        candidate_run_id=candidate.id,
        flag_diff_json={"dtype": {"baseline": "bfloat16", "candidate": "float16"}},
        quality_status=QualityStatus.UNVERIFIED.value,
        outcome=ExperimentOutcome.UNVERIFIED_QUALITY.value,
    )
    db_session.add_all([finding, comparison])
    db_session.commit()

    assert len(baseline.metric_samples) == 2
    assert len(baseline.bottleneck_findings) == 1
    assert finding.supporting_metric_ids == [sample_unavailable.id]
    assert comparison.baseline_run_id == baseline.id
    assert comparison.candidate_run_id == candidate.id


def test_unavailable_metric_rejects_numeric_value(db_session: Session) -> None:
    model_spec, hardware, workload = _create_base_entities(db_session)
    run = BenchmarkRun(
        workload_id=workload.id,
        model_spec_id=model_spec.id,
        hardware_profile_id=hardware.id,
        status=BenchmarkStatus.PENDING.value,
    )
    db_session.add(run)
    db_session.commit()

    sample = MetricSample(
        benchmark_id=run.id,
        metric_name="dram_bandwidth_achieved_gbps",
        value=0.0,
        unit="GB/s",
        timestamp=datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
        source="unit_test_fixture",
        provenance=ProvenanceTag.UNAVAILABLE.value,
    )
    db_session.add(sample)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_launch_command_rejects_credentials(db_session: Session) -> None:
    model_spec, hardware, workload = _create_base_entities(db_session)
    with pytest.raises(ValueError, match="must not contain credentials"):
        BenchmarkRun(
            workload_id=workload.id,
            model_spec_id=model_spec.id,
            hardware_profile_id=hardware.id,
            status=BenchmarkStatus.PENDING.value,
            full_vllm_launch_command="vllm serve model --api-key secretvalue123",
        )


def test_experiment_comparison_quality_gate_db_constraint(db_session: Session) -> None:
    model_spec, hardware, workload = _create_base_entities(db_session)
    baseline = BenchmarkRun(
        workload_id=workload.id,
        model_spec_id=model_spec.id,
        hardware_profile_id=hardware.id,
        status=BenchmarkStatus.COMPLETED.value,
    )
    candidate = BenchmarkRun(
        workload_id=workload.id,
        model_spec_id=model_spec.id,
        hardware_profile_id=hardware.id,
        status=BenchmarkStatus.COMPLETED.value,
    )
    db_session.add_all([baseline, candidate])
    db_session.commit()

    comparison = ExperimentComparison(
        baseline_run_id=baseline.id,
        candidate_run_id=candidate.id,
        quality_status=QualityStatus.UNVERIFIED.value,
        outcome=ExperimentOutcome.IMPROVED.value,
    )
    db_session.add(comparison)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()
