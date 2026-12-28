"""Pydantic response schemas for read-only benchmark, metric, and experiment APIs."""

from datetime import datetime
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict

from app.data.schemas import (
    BenchmarkRunRead,
    BottleneckFindingRead,
    HardwareProfileRead,
    MetricSampleRead,
    ModelSpecRead,
    WorkloadRead,
)

T = TypeVar("T")


class PageResponse(BaseModel, Generic[T]):
    """Generic paginated list response."""

    model_config = ConfigDict(extra="forbid")

    items: list[T]
    total: int
    limit: int
    offset: int


class BenchmarkRunSummaryResponse(BenchmarkRunRead):
    """BenchmarkRun representation exposing optional related entity names."""

    model_name: str | None = None
    gpu_model: str | None = None
    workload_name: str | None = None


class BenchmarkRunDetailResponse(BenchmarkRunRead):
    """Detailed BenchmarkRun response including linked metadata and counts."""

    model_spec: ModelSpecRead | None = None
    hardware_profile: HardwareProfileRead | None = None
    workload: WorkloadRead | None = None
    metric_sample_count: int = 0
    unavailable_sample_count: int = 0
    finding_count: int = 0
    missing_evidence_summary: dict[str, Any] = {}


class ExperimentSummaryItem(BaseModel):
    """Grouped experiment summary across persisted BenchmarkRun records."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    run_count: int
    configurations: list[str]
    run_ids: list[str]
    repetition_group_ids: list[str]
    artifact_filenames: list[str]
    artifact_sha256s: list[str]
    earliest_started_at: datetime | None = None
    latest_completed_at: datetime | None = None


__all__ = [
    "BenchmarkRunDetailResponse",
    "BenchmarkRunSummaryResponse",
    "BottleneckFindingRead",
    "ExperimentSummaryItem",
    "HardwareProfileRead",
    "MetricSampleRead",
    "ModelSpecRead",
    "PageResponse",
]
