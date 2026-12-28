"""Domain Pydantic v2 schemas enforcing architecture, provenance, and safety rules."""

import math
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.enums import (
    BenchmarkStatus,
    ConfigVerificationStatus,
    ExperimentOutcome,
    FindingSeverity,
    FindingStatus,
    OptimizationDecision,
    OptimizationExperimentStatus,
    ProvenanceTag,
    QualityEvaluationStatus,
    QualityStatus,
    RecommendationStatus,
)
from app.core.security import validate_launch_command_no_secrets


class _StrictBase(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True)


class ModelSpecCreate(_StrictBase):
    """Schema for validating and creating a ModelSpec."""

    model_name: str = Field(min_length=1, max_length=255)
    model_revision: str | None = Field(default=None, max_length=128)
    tokenizer_revision: str | None = Field(default=None, max_length=128)
    num_layers: int | None = Field(default=None, gt=0)
    hidden_size: int | None = Field(default=None, gt=0)
    num_attention_heads: int | None = Field(default=None, gt=0)
    num_kv_heads: int | None = Field(default=None, gt=0)
    head_dim: int | None = Field(default=None, gt=0)
    intermediate_size: int | None = Field(default=None, gt=0)
    vocab_size: int | None = Field(default=None, gt=0)
    param_count_b: float | None = Field(default=None, gt=0)
    weight_dtype: str | None = Field(default=None, max_length=64)
    kv_dtype: str | None = Field(default=None, max_length=64)
    metadata_json: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_architecture_consistency(self) -> "ModelSpecCreate":
        if self.hidden_size is not None and self.num_attention_heads is not None:
            if self.head_dim is not None:
                if self.num_attention_heads * self.head_dim != self.hidden_size:
                    raise ValueError(
                        "num_attention_heads * head_dim must equal hidden_size "
                        f"({self.num_attention_heads} * {self.head_dim} != {self.hidden_size})"
                    )
            elif self.hidden_size % self.num_attention_heads != 0:
                raise ValueError("hidden_size must be divisible by num_attention_heads")

        if self.num_attention_heads is not None and self.num_kv_heads is not None:
            if self.num_kv_heads > self.num_attention_heads:
                raise ValueError("num_kv_heads cannot exceed num_attention_heads")
            if self.num_attention_heads % self.num_kv_heads != 0:
                raise ValueError("num_attention_heads must be divisible by num_kv_heads")
        return self


class ModelSpecRead(ModelSpecCreate):
    id: str
    created_at: datetime
    updated_at: datetime


class HardwareProfileCreate(_StrictBase):
    """Schema for validating HardwareProfile with strict spec vs. discovery separation."""

    gpu_model: str = Field(min_length=1, max_length=255)
    gpu_architecture: str | None = Field(default=None, max_length=128)
    gpu_uuid: str | None = Field(default=None, max_length=128)
    compute_capability: str | None = Field(default=None, max_length=32)
    memory_type: str | None = Field(default=None, max_length=64)
    memory_capacity_gb: float | None = Field(default=None, gt=0)
    peak_memory_bandwidth_gbps: float | None = Field(default=None, gt=0)
    peak_compute_tflops: float | None = Field(default=None, gt=0)
    precision_support: list[str] | dict[str, Any] | None = None
    hardware_spec_source: str | None = Field(default=None, max_length=255)
    hardware_spec_provenance: ProvenanceTag = ProvenanceTag.THEORETICAL
    discovered_fields_json: dict[str, Any] | None = None
    theoretical_fields_json: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_separation(self) -> "HardwareProfileCreate":
        if self.discovered_fields_json and self.theoretical_fields_json:
            overlap = set(self.discovered_fields_json.keys()) & set(
                self.theoretical_fields_json.keys()
            )
            if overlap:
                sorted_keys = ", ".join(sorted(overlap))
                raise ValueError(
                    f"discovered_fields_json and theoretical_fields_json must not overlap: "
                    f"{sorted_keys}"
                )
        return self


class HardwareProfileRead(HardwareProfileCreate):
    id: str
    created_at: datetime
    updated_at: datetime


class WorkloadCreate(_StrictBase):
    """Schema for defining a reproducible workload."""

    workload_name: str = Field(min_length=1, max_length=255)
    workload_type: str = Field(min_length=1, max_length=64)
    prompt_length: int | None = Field(default=None, gt=0)
    output_length: int | None = Field(default=None, gt=0)
    arrival_rate_rps: float | None = Field(default=None, gt=0)
    concurrency: int | None = Field(default=None, gt=0)
    seed: int | None = None
    cache_control: str | None = Field(default=None, max_length=128)
    metadata_json: dict[str, Any] | None = None


class WorkloadRead(WorkloadCreate):
    id: str
    created_at: datetime
    updated_at: datetime


class BenchmarkRunCreate(_StrictBase):
    """Schema for creating a BenchmarkRun without storing credentials."""

    workload_id: str = Field(min_length=1, max_length=36)
    model_spec_id: str = Field(min_length=1, max_length=36)
    hardware_profile_id: str = Field(min_length=1, max_length=36)
    status: BenchmarkStatus = BenchmarkStatus.PENDING
    full_vllm_launch_command: str | None = None
    vllm_version: str | None = Field(default=None, max_length=64)
    experiment_id: str | None = Field(default=None, max_length=128)
    configuration_label: str | None = Field(default=None, max_length=64)
    artifact_filename: str | None = Field(default=None, max_length=255)
    artifact_sha256: str | None = Field(default=None, max_length=64)
    repetition_group_id: str | None = Field(default=None, max_length=64)
    repetition_index: int | None = Field(default=None, ge=0)
    target_arrival_rate_rps: float | None = Field(default=None, gt=0)
    actual_dispatch_rate_rps: float | None = Field(default=None, ge=0)
    concurrency: int | None = Field(default=None, gt=0)
    max_in_flight_requests: int | None = Field(default=None, gt=0)
    overload_policy: str | None = Field(default=None, max_length=64)
    warmup_request_count: int | None = Field(default=None, ge=0)
    measured_request_count: int | None = Field(default=None, ge=0)
    model_revision: str | None = Field(default=None, max_length=128)
    tokenizer_revision: str | None = Field(default=None, max_length=128)
    collector_host_id: str | None = Field(default=None, max_length=255)
    gpu_uuid: str | None = Field(default=None, max_length=128)
    environment_snapshot_json: dict[str, Any] | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @field_validator("full_vllm_launch_command")
    @classmethod
    def _reject_credentials(cls, value: str | None) -> str | None:
        return validate_launch_command_no_secrets(value)

    @model_validator(mode="after")
    def _validate_timestamps(self) -> "BenchmarkRunCreate":
        if (
            self.started_at is not None
            and self.completed_at is not None
            and self.completed_at < self.started_at
        ):
            raise ValueError("completed_at cannot precede started_at")
        return self


class BenchmarkRunRead(BenchmarkRunCreate):
    id: str
    created_at: datetime
    updated_at: datetime


class MetricSampleCreate(_StrictBase):
    """Schema enforcing provenance honesty on every metric sample."""

    benchmark_id: str = Field(min_length=1, max_length=36)
    metric_name: str = Field(min_length=1, max_length=255)
    value: float | None = None
    unit: str = Field(min_length=1, max_length=64)
    timestamp: datetime
    source: str = Field(min_length=1, max_length=128)
    provenance: ProvenanceTag
    labels_json: dict[str, Any] | None = None
    raw_metric_name: str | None = Field(default=None, max_length=255)

    @model_validator(mode="after")
    def _validate_value_for_provenance(self) -> "MetricSampleCreate":
        if self.provenance == ProvenanceTag.UNAVAILABLE:
            if self.value is not None:
                raise ValueError("value must be None when provenance is UNAVAILABLE")
        else:
            if self.value is None:
                raise ValueError(f"value is required when provenance is {self.provenance.value}")
            if not math.isfinite(self.value):
                raise ValueError("value must be a finite number")
        return self


class MetricSampleRead(MetricSampleCreate):
    id: str
    created_at: datetime


class BottleneckFindingCreate(_StrictBase):
    """Schema enforcing evidence citations on every diagnostic finding."""

    benchmark_id: str = Field(min_length=1, max_length=36)
    category: str = Field(min_length=1, max_length=128)
    severity: FindingSeverity = FindingSeverity.INFO
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    status: FindingStatus
    explanation: str = Field(min_length=1)
    supporting_metric_ids: list[str] = Field(default_factory=list)
    thresholds_json: dict[str, Any] | None = None
    limitations_json: list[str] | dict[str, Any] | None = None
    missing_evidence_json: list[str] | dict[str, Any] | None = None
    alternative_explanations: list[str] | None = None
    suggested_next_measurement: str | None = None
    provenance: ProvenanceTag

    @model_validator(mode="after")
    def _validate_evidence(self) -> "BottleneckFindingCreate":
        if self.status == FindingStatus.DETECTED and not self.supporting_metric_ids:
            raise ValueError(
                "DETECTED findings must reference at least one supporting MetricSample ID"
            )
        return self


class BottleneckFindingRead(BottleneckFindingCreate):
    id: str
    created_at: datetime
    updated_at: datetime


class ExperimentComparisonCreate(_StrictBase):
    """Schema enforcing distinct runs and output-quality gating on experiment outcomes."""

    baseline_run_id: str = Field(min_length=1, max_length=36)
    candidate_run_id: str = Field(min_length=1, max_length=36)
    flag_diff_json: dict[str, Any] | None = None
    performance_delta_json: dict[str, Any] | None = None
    quality_baseline: float | None = None
    quality_candidate: float | None = None
    quality_delta: float | None = None
    quality_status: QualityStatus = QualityStatus.UNVERIFIED
    outcome: ExperimentOutcome

    @model_validator(mode="after")
    def _validate_comparison(self) -> "ExperimentComparisonCreate":
        if self.baseline_run_id == self.candidate_run_id:
            raise ValueError("baseline_run_id and candidate_run_id must be distinct")
        if self.outcome == ExperimentOutcome.IMPROVED and self.quality_status in {
            QualityStatus.UNVERIFIED,
            QualityStatus.DEGRADED,
        }:
            raise ValueError(
                "outcome cannot be IMPROVED when quality_status is UNVERIFIED or DEGRADED"
            )
        return self


class ExperimentComparisonRead(ExperimentComparisonCreate):
    id: str
    created_at: datetime
    updated_at: datetime


class OptimizationRecommendationRead(_StrictBase):
    id: str
    baseline_benchmark_id: str
    finding_ids_json: list[str]
    category: str
    title: str
    evidence_summary_json: dict[str, Any]
    suggested_config_change_json: dict[str, Any]
    hardware_compatibility_json: dict[str, Any]
    vllm_compatibility_json: dict[str, Any]
    model_compatibility_json: dict[str, Any]
    requires_restart: bool
    expected_direction: str
    estimated_performance_impact: str
    risks_json: list[str]
    validation_procedure_json: list[str]
    status: RecommendationStatus
    provenance: ProvenanceTag
    created_at: datetime
    updated_at: datetime


class OptimizationExperimentRead(_StrictBase):
    id: str
    name: str
    recommendation_id: str | None = None
    baseline_run_id: str
    candidate_run_id: str | None = None
    baseline_repetition_group_id: str | None = None
    candidate_repetition_group_id: str | None = None
    workload_id: str
    model_spec_id: str
    hardware_profile_id: str
    baseline_config_json: dict[str, Any]
    proposed_candidate_config_json: dict[str, Any]
    actual_applied_config_json: dict[str, Any] | None = None
    flag_diff_json: dict[str, Any]
    export_artifact_json: dict[str, Any] | None = None
    config_verification_status: ConfigVerificationStatus
    config_verification_details_json: dict[str, Any] | None = None
    changed_dimensions_count: int
    status: OptimizationExperimentStatus
    failure_reason: str | None = None
    created_at: datetime
    updated_at: datetime


class QualityEvaluationRead(_StrictBase):
    id: str
    experiment_id: str | None = None
    benchmark_run_id: str | None = None
    role: str
    dataset_id: str
    dataset_version: str
    prompt_template_id: str
    sampling_params_json: dict[str, Any]
    model_revision: str | None = None
    quantization_method: str | None = None
    model_artifact: str | None = None
    evaluator_type: str
    evaluator_metadata_json: dict[str, Any] | None = None
    sample_count: int
    metrics_json: dict[str, Any]
    item_results_json: list[dict[str, Any]]
    provenance: ProvenanceTag
    status: QualityEvaluationStatus
    created_at: datetime
    updated_at: datetime


class OptimizationOutcomeRead(_StrictBase):
    id: str
    experiment_id: str
    comparison_id: str | None = None
    baseline_config_json: dict[str, Any]
    candidate_config_json: dict[str, Any]
    actual_applied_config_json: dict[str, Any] | None = None
    hardware_snapshot_json: dict[str, Any]
    workload_snapshot_json: dict[str, Any]
    model_snapshot_json: dict[str, Any]
    benchmark_results_json: dict[str, Any]
    statistical_comparison_json: dict[str, Any]
    baseline_quality_eval_id: str | None = None
    candidate_quality_eval_id: str | None = None
    quality_comparison_json: dict[str, Any] | None = None
    acceptance_thresholds_json: dict[str, Any]
    quality_status: QualityStatus
    final_decision: OptimizationDecision
    failure_reasons_json: list[str]
    prediction_error_json: dict[str, Any] | None = None
    provenance: ProvenanceTag
    created_at: datetime
    updated_at: datetime
