"""Tests for Pydantic domain schema validation and provenance rules."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from app.core.enums import (
    ExperimentOutcome,
    FindingStatus,
    ProvenanceTag,
    QualityStatus,
)
from app.data.schemas import (
    BenchmarkRunCreate,
    BottleneckFindingCreate,
    ExperimentComparisonCreate,
    HardwareProfileCreate,
    MetricSampleCreate,
    ModelSpecCreate,
)


def test_model_spec_valid_and_invalid_architecture() -> None:
    valid = ModelSpecCreate(
        model_name="example/model",
        num_layers=32,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
    )
    assert valid.head_dim == 128

    with pytest.raises(ValidationError, match="head_dim"):
        ModelSpecCreate(
            model_name="example/model",
            hidden_size=4096,
            num_attention_heads=32,
            head_dim=64,
        )

    with pytest.raises(ValidationError, match="num_kv_heads"):
        ModelSpecCreate(
            model_name="example/model",
            num_attention_heads=32,
            num_kv_heads=5,
        )


def test_hardware_profile_separates_discovered_and_theoretical() -> None:
    with pytest.raises(ValidationError, match="must not overlap"):
        HardwareProfileCreate(
            gpu_model="Example GPU",
            discovered_fields_json={"memory_capacity_gb": 24},
            theoretical_fields_json={"memory_capacity_gb": 24},
        )

    with pytest.raises(ValidationError):
        HardwareProfileCreate(
            gpu_model="Example GPU",
            peak_hbm_bandwidth_gbps=1000.0,  # type: ignore[call-arg]
        )


def test_benchmark_run_rejects_secret_in_launch_command() -> None:
    with pytest.raises(ValidationError, match="credentials"):
        BenchmarkRunCreate(
            workload_id="w-1",
            model_spec_id="m-1",
            hardware_profile_id="h-1",
            full_vllm_launch_command="HF_TOKEN=hf_1234567890abcdef vllm serve example/model",
        )


def test_metric_sample_provenance_validation() -> None:
    unavailable = MetricSampleCreate(
        benchmark_id="b-1",
        metric_name="dram_bandwidth_achieved_gbps",
        value=None,
        unit="GB/s",
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        source="unit_test",
        provenance=ProvenanceTag.UNAVAILABLE,
    )
    assert unavailable.value is None

    with pytest.raises(ValidationError, match="must be None"):
        MetricSampleCreate(
            benchmark_id="b-1",
            metric_name="dram_bandwidth_achieved_gbps",
            value=0.0,
            unit="GB/s",
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            source="unit_test",
            provenance=ProvenanceTag.UNAVAILABLE,
        )

    with pytest.raises(ValidationError, match="required"):
        MetricSampleCreate(
            benchmark_id="b-1",
            metric_name="request_ttft_ms",
            value=None,
            unit="ms",
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            source="unit_test",
            provenance=ProvenanceTag.SIMULATED,
        )


def test_finding_requires_supporting_metric_ids_when_detected() -> None:
    with pytest.raises(ValidationError, match="supporting MetricSample ID"):
        BottleneckFindingCreate(
            benchmark_id="b-1",
            category="COMPUTE_BOUND",
            status=FindingStatus.DETECTED,
            explanation="Missing sample IDs should fail.",
            supporting_metric_ids=[],
            provenance=ProvenanceTag.SIMULATED,
        )

    insufficient = BottleneckFindingCreate(
        benchmark_id="b-1",
        category="MEMORY_BANDWIDTH_BOUND",
        status=FindingStatus.INSUFFICIENT_EVIDENCE,
        explanation="Counters unavailable.",
        supporting_metric_ids=[],
        missing_evidence_json=["dram_bandwidth_achieved_gbps"],
        provenance=ProvenanceTag.UNAVAILABLE,
    )
    assert insufficient.status == FindingStatus.INSUFFICIENT_EVIDENCE


def test_experiment_comparison_validation() -> None:
    with pytest.raises(ValidationError, match="distinct"):
        ExperimentComparisonCreate(
            baseline_run_id="run-1",
            candidate_run_id="run-1",
            quality_status=QualityStatus.UNVERIFIED,
            outcome=ExperimentOutcome.UNVERIFIED_QUALITY,
        )

    with pytest.raises(ValidationError, match="IMPROVED"):
        ExperimentComparisonCreate(
            baseline_run_id="run-1",
            candidate_run_id="run-2",
            quality_status=QualityStatus.UNVERIFIED,
            outcome=ExperimentOutcome.IMPROVED,
        )
