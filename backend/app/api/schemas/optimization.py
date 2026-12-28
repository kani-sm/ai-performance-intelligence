"""Pydantic request/response schemas for optimization, experimentation, and quality APIs."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.enums import ProvenanceTag
from app.experimentation.quality import (
    DEFAULT_DATASET_ID,
    ModelGradedEvaluatorMeta,
    QualityGateThresholds,
)


class _StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GenerateRecommendationsRequest(_StrictRequest):
    finding_ids: list[str] = Field(min_length=1)
    available_gpu_count: int = Field(default=1, ge=1)


class ValidateConfigRequest(_StrictRequest):
    config: dict[str, Any]
    hardware_profile_id: str | None = None
    model_spec_id: str | None = None
    vllm_version: str | None = None
    available_gpu_count: int = Field(default=1, ge=1)


class CreateOptimizationExperimentRequest(_StrictRequest):
    name: str = Field(min_length=1, max_length=255)
    baseline_run_id: str = Field(min_length=1, max_length=36)
    recommendation_id: str | None = Field(default=None, max_length=36)
    baseline_config: dict[str, Any] = Field(default_factory=dict)
    candidate_config: dict[str, Any] = Field(default_factory=dict)
    baseline_repetition_group_id: str | None = Field(default=None, max_length=64)


class ExportModeRequest(_StrictRequest):
    host: str = Field(default="127.0.0.1", min_length=1, max_length=255)
    candidate_port: int = Field(default=8001, ge=1, le=65535)
    available_gpu_count: int = Field(default=1, ge=1)


class AttachCandidateRequest(_StrictRequest):
    candidate_run_id: str = Field(min_length=1, max_length=36)
    candidate_repetition_group_id: str | None = Field(default=None, max_length=64)
    observed_config: dict[str, Any] | None = None
    observed_launch_command: str | None = None


class MarkExperimentFailedRequest(_StrictRequest):
    failure_reason: str = Field(min_length=1, max_length=2000)


class CreateQualityEvaluationRequest(_StrictRequest):
    experiment_id: str | None = Field(default=None, max_length=36)
    benchmark_run_id: str | None = Field(default=None, max_length=36)
    role: Literal["baseline", "candidate"]
    dataset_id: str = Field(default=DEFAULT_DATASET_ID, min_length=1, max_length=128)
    sampling_params: dict[str, Any] = Field(default_factory=dict)
    model_revision: str | None = Field(default=None, max_length=128)
    quantization_method: str | None = Field(default=None, max_length=128)
    model_artifact: str | None = Field(default=None, max_length=255)
    evaluator_type: Literal["deterministic", "model_graded"] = "deterministic"
    evaluator_metadata: ModelGradedEvaluatorMeta | None = None
    outputs_by_item_id: dict[str, str | None]
    errors_by_item_id: dict[str, str] | None = None
    provenance: ProvenanceTag = ProvenanceTag.MEASURED


class FinalizeOutcomeRequest(_StrictRequest):
    baseline_quality_eval_id: str | None = Field(default=None, max_length=36)
    candidate_quality_eval_id: str | None = Field(default=None, max_length=36)
    thresholds: QualityGateThresholds = Field(default_factory=QualityGateThresholds)
