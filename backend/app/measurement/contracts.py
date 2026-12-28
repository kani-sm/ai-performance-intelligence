"""Canonical DTOs for the Measurement Engine.

The Measurement Engine collects and normalizes facts only. It never diagnoses
bottlenecks or recommends optimization changes.
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.enums import ProvenanceTag
from app.data.schemas import HardwareProfileCreate, MetricSampleCreate, ModelSpecCreate


class WorkloadConfig(BaseModel):
    """Execution parameters for a workload adapter run."""

    model_config = ConfigDict(extra="forbid")

    benchmark_id: str = Field(min_length=1, max_length=36)
    model_name: str = Field(min_length=1, max_length=255)
    prompt_length: int = Field(gt=0)
    output_length: int = Field(gt=0)
    request_count: int = Field(gt=0, default=1)
    warmup_request_count: int = Field(ge=0, default=0)
    arrival_rate_rps: float | None = Field(default=None, gt=0)
    concurrency: int = Field(gt=0, default=1)
    seed: int = 42
    cache_control: str = "unique_prefixes"
    temperature: float = Field(ge=0.0, default=0.0)


class RequestTiming(BaseModel):
    """Per-request timing and token count facts extracted from a single trial request."""

    model_config = ConfigDict(extra="forbid")

    request_index: int = Field(ge=0)
    is_warmup: bool = False
    succeeded: bool
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    end_to_end_latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    token_count_provenance: ProvenanceTag = ProvenanceTag.UNAVAILABLE
    error: str | None = None


class WorkloadExecutionResult(BaseModel):
    """Normalized aggregate facts and MetricSample records from a workload execution."""

    model_config = ConfigDict(extra="forbid")

    benchmark_id: str
    adapter_name: str
    provenance: ProvenanceTag
    started_at: datetime
    completed_at: datetime
    duration_s: float = Field(ge=0.0)
    target_arrival_rate_rps: float | None = None
    actual_dispatch_rate_rps: float | None = None
    request_count: int = Field(ge=0)
    warmup_request_count: int = Field(ge=0)
    succeeded_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    requests: list[RequestTiming] = Field(default_factory=list)
    samples: list[MetricSampleCreate] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class ServerVersionInfo(BaseModel):
    """Observed version metadata from an inference server."""

    model_config = ConfigDict(extra="forbid")

    version: str | None = None
    raw_payload: dict[str, Any] | None = None
    provenance: ProvenanceTag = ProvenanceTag.UNAVAILABLE
    error: str | None = None


class RawPrometheusMetric(BaseModel):
    """Raw parsed Prometheus sample preserving exact name, labels, value, and timestamp."""

    model_config = ConfigDict(extra="forbid")

    raw_metric_name: str
    value: float
    labels: dict[str, str] = Field(default_factory=dict)
    timestamp: datetime
    metric_type: str | None = None
    help_text: str | None = None


class CoLocationVerification(BaseModel):
    """Result of verifying whether NVML collector is co-located with the target vLLM GPU."""

    model_config = ConfigDict(extra="forbid")

    endpoint_url: str | None = None
    is_localhost_url: bool = False
    explicit_colocation_confirmed: bool = False
    collector_host_id: str
    collector_hostname: str
    gpu_uuid: str | None = None
    target_pid: int | None = None
    gpu_process_pids: list[int] = Field(default_factory=list)
    process_gpu_associated: bool = False
    association_status: Literal["VERIFIED", "UNAVAILABLE"] = "UNAVAILABLE"
    attach_gpu_telemetry: bool = False
    provenance: ProvenanceTag = ProvenanceTag.UNAVAILABLE
    warnings: list[str] = Field(default_factory=list)


class HardwareDiscoveryResult(BaseModel):
    """Combined discovered hardware profile, host metadata, and collection diagnostics."""

    model_config = ConfigDict(extra="forbid")

    profile: HardwareProfileCreate | None = None
    collector_host_id: str
    gpu_available: bool = False
    nvml_available: bool = False
    dcgm_available: bool = False
    cpu_model: str | None = None
    system_ram_total_bytes: int | None = None
    system_ram_used_bytes: int | None = None
    gpu_process_pids: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    samples: list[MetricSampleCreate] = Field(default_factory=list)


class ModelSpecDiscoveryResult(BaseModel):
    """ModelSpec creation result tracking discovered vs. manually supplied fields."""

    model_config = ConfigDict(extra="forbid")

    model_spec: ModelSpecCreate
    discovered_fields: list[str] = Field(default_factory=list)
    manual_fields: list[str] = Field(default_factory=list)
    unavailable_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MetricAvailabilityEntry(BaseModel):
    """Availability status and provenance metadata for a single metric."""

    model_config = ConfigDict(extra="forbid")

    metric_name: str
    available: bool
    source: str
    unit: str
    sampling_interval_ms: int | None = None
    provenance: ProvenanceTag
    sample_count: int = Field(ge=0, default=0)
    collection_errors: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class MetricAvailabilityReport(BaseModel):
    """Summary of collected vs. unavailable signals for a benchmark run."""

    model_config = ConfigDict(extra="forbid")

    benchmark_id: str
    generated_at: datetime
    sampling_interval_ms: int | None = None
    metrics: list[MetricAvailabilityEntry] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
