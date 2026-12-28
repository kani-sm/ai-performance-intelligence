"""Canonical SQLAlchemy 2 ORM models for AI Performance Intelligence."""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from app.core.enums import (
    BenchmarkStatus,
    ExperimentOutcome,
    FindingSeverity,
    FindingStatus,
    ProvenanceTag,
    QualityStatus,
)
from app.core.security import validate_launch_command_no_secrets
from app.data.base import Base, TimestampMixin, generate_uuid, utc_now

_VALID_PROVENANCE_TAGS = frozenset(tag.value for tag in ProvenanceTag)
_VALID_BENCHMARK_STATUSES = frozenset(status.value for status in BenchmarkStatus)
_VALID_FINDING_STATUSES = frozenset(status.value for status in FindingStatus)
_VALID_FINDING_SEVERITIES = frozenset(sev.value for sev in FindingSeverity)
_VALID_QUALITY_STATUSES = frozenset(status.value for status in QualityStatus)
_VALID_EXPERIMENT_OUTCOMES = frozenset(outcome.value for outcome in ExperimentOutcome)


class ModelSpec(TimestampMixin, Base):
    """Open-weight model architecture and precision metadata."""

    __tablename__ = "model_specs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    model_revision: Mapped[str | None] = mapped_column(String(128), nullable=True)
    tokenizer_revision: Mapped[str | None] = mapped_column(String(128), nullable=True)
    num_layers: Mapped[int | None] = mapped_column(Integer, nullable=True)
    hidden_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    num_attention_heads: Mapped[int | None] = mapped_column(Integer, nullable=True)
    num_kv_heads: Mapped[int | None] = mapped_column(Integer, nullable=True)
    head_dim: Mapped[int | None] = mapped_column(Integer, nullable=True)
    intermediate_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    vocab_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    param_count_b: Mapped[float | None] = mapped_column(Float, nullable=True)
    weight_dtype: Mapped[str | None] = mapped_column(String(64), nullable=True)
    kv_dtype: Mapped[str | None] = mapped_column(String(64), nullable=True)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    benchmark_runs: Mapped[list["BenchmarkRun"]] = relationship(back_populates="model_spec")


class HardwareProfile(TimestampMixin, Base):
    """GPU hardware identity separating discovered facts from theoretical specs."""

    __tablename__ = "hardware_profiles"
    __table_args__ = (
        CheckConstraint(
            "hardware_spec_provenance IN ('MEASURED','SIMULATED','ESTIMATED',"
            "'THEORETICAL','UNAVAILABLE')",
            name="ck_hardware_profiles_spec_provenance",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    gpu_model: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    gpu_architecture: Mapped[str | None] = mapped_column(String(128), nullable=True)
    gpu_uuid: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    compute_capability: Mapped[str | None] = mapped_column(String(32), nullable=True)
    memory_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    memory_capacity_gb: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Generic bandwidth field supporting both HBM and GDDR GPUs.
    peak_memory_bandwidth_gbps: Mapped[float | None] = mapped_column(Float, nullable=True)
    peak_compute_tflops: Mapped[float | None] = mapped_column(Float, nullable=True)
    precision_support: Mapped[list[str] | dict[str, Any] | None] = mapped_column(
        JSON, nullable=True
    )
    hardware_spec_source: Mapped[str | None] = mapped_column(String(255), nullable=True)
    hardware_spec_provenance: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=ProvenanceTag.THEORETICAL.value,
    )
    discovered_fields_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    theoretical_fields_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    benchmark_runs: Mapped[list["BenchmarkRun"]] = relationship(back_populates="hardware_profile")

    @validates("hardware_spec_provenance")
    def _validate_provenance(self, _key: str, value: str) -> str:
        if value not in _VALID_PROVENANCE_TAGS:
            raise ValueError(f"Invalid hardware_spec_provenance: {value}")
        return value


class Workload(TimestampMixin, Base):
    """Reproducible text-generation workload specification."""

    __tablename__ = "workloads"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    workload_name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    workload_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    prompt_length: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_length: Mapped[int | None] = mapped_column(Integer, nullable=True)
    arrival_rate_rps: Mapped[float | None] = mapped_column(Float, nullable=True)
    concurrency: Mapped[int | None] = mapped_column(Integer, nullable=True)
    seed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cache_control: Mapped[str | None] = mapped_column(String(128), nullable=True)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    benchmark_runs: Mapped[list["BenchmarkRun"]] = relationship(back_populates="workload")


class BenchmarkRun(TimestampMixin, Base):
    """A single independent benchmark trial execution."""

    __tablename__ = "benchmark_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('PENDING','QUEUED','RUNNING','COMPLETED','FAILED','CANCELLED')",
            name="ck_benchmark_runs_status",
        ),
        Index("ix_benchmark_runs_group_index", "repetition_group_id", "repetition_index"),
        Index("ix_benchmark_runs_experiment_config", "experiment_id", "configuration_label"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    workload_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("workloads.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    model_spec_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("model_specs.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    hardware_profile_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("hardware_profiles.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=BenchmarkStatus.PENDING.value, index=True
    )
    full_vllm_launch_command: Mapped[str | None] = mapped_column(Text, nullable=True)
    vllm_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    experiment_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    configuration_label: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    artifact_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    artifact_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    repetition_group_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    repetition_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    target_arrival_rate_rps: Mapped[float | None] = mapped_column(Float, nullable=True)
    actual_dispatch_rate_rps: Mapped[float | None] = mapped_column(Float, nullable=True)
    concurrency: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_in_flight_requests: Mapped[int | None] = mapped_column(Integer, nullable=True)
    overload_policy: Mapped[str | None] = mapped_column(String(64), nullable=True)
    warmup_request_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    measured_request_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    model_revision: Mapped[str | None] = mapped_column(String(128), nullable=True)
    tokenizer_revision: Mapped[str | None] = mapped_column(String(128), nullable=True)
    collector_host_id: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    gpu_uuid: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    environment_snapshot_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    workload: Mapped[Workload] = relationship(back_populates="benchmark_runs")
    model_spec: Mapped[ModelSpec] = relationship(back_populates="benchmark_runs")
    hardware_profile: Mapped[HardwareProfile] = relationship(back_populates="benchmark_runs")
    metric_samples: Mapped[list["MetricSample"]] = relationship(
        back_populates="benchmark_run", cascade="all, delete-orphan"
    )
    bottleneck_findings: Mapped[list["BottleneckFinding"]] = relationship(
        back_populates="benchmark_run", cascade="all, delete-orphan"
    )

    @validates("status")
    def _validate_status(self, _key: str, value: str) -> str:
        if value not in _VALID_BENCHMARK_STATUSES:
            raise ValueError(f"Invalid benchmark status: {value}")
        return value

    @validates("full_vllm_launch_command")
    def _validate_launch_command(self, _key: str, value: str | None) -> str | None:
        return validate_launch_command_no_secrets(value)


class MetricSample(Base):
    """Normalized measurement observation preserving raw metric name and provenance."""

    __tablename__ = "metric_samples"
    __table_args__ = (
        CheckConstraint(
            "provenance IN ('MEASURED','SIMULATED','ESTIMATED','THEORETICAL','UNAVAILABLE')",
            name="ck_metric_samples_provenance",
        ),
        CheckConstraint(
            "(provenance = 'UNAVAILABLE' AND value IS NULL) OR "
            "(provenance != 'UNAVAILABLE' AND value IS NOT NULL)",
            name="ck_metric_samples_unavailable_value",
        ),
        Index("ix_metric_samples_benchmark_metric_ts", "benchmark_id", "metric_name", "timestamp"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    benchmark_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("benchmark_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    metric_name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    value: Mapped[float | None] = mapped_column(Float, nullable=True)
    unit: Mapped[str] = mapped_column(String(64), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True, default=utc_now
    )
    source: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    provenance: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    labels_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    raw_metric_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    benchmark_run: Mapped[BenchmarkRun] = relationship(back_populates="metric_samples")

    @validates("provenance")
    def _validate_provenance(self, _key: str, value: str) -> str:
        if value not in _VALID_PROVENANCE_TAGS:
            raise ValueError(f"Invalid metric provenance: {value}")
        return value


class BottleneckFinding(TimestampMixin, Base):
    """Evidence-backed analytical diagnosis referencing supporting MetricSample IDs."""

    __tablename__ = "bottleneck_findings"
    __table_args__ = (
        CheckConstraint(
            "status IN ('DETECTED','INSUFFICIENT_EVIDENCE','NO_SIGNIFICANT_BOTTLENECK_DETECTED')",
            name="ck_bottleneck_findings_status",
        ),
        CheckConstraint(
            "severity IN ('INFO','LOW','MEDIUM','HIGH','CRITICAL')",
            name="ck_bottleneck_findings_severity",
        ),
        CheckConstraint(
            "provenance IN ('MEASURED','SIMULATED','ESTIMATED','THEORETICAL','UNAVAILABLE')",
            name="ck_bottleneck_findings_provenance",
        ),
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_bottleneck_findings_confidence",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    benchmark_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("benchmark_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    category: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(
        String(32), nullable=False, default=FindingSeverity.INFO.value, index=True
    )
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    supporting_metric_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    thresholds_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    limitations_json: Mapped[list[str] | dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    missing_evidence_json: Mapped[list[str] | dict[str, Any] | None] = mapped_column(
        JSON, nullable=True
    )
    alternative_explanations: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    suggested_next_measurement: Mapped[str | None] = mapped_column(Text, nullable=True)
    provenance: Mapped[str] = mapped_column(String(32), nullable=False, index=True)

    benchmark_run: Mapped[BenchmarkRun] = relationship(back_populates="bottleneck_findings")

    @validates("status")
    def _validate_status(self, _key: str, value: str) -> str:
        if value not in _VALID_FINDING_STATUSES:
            raise ValueError(f"Invalid finding status: {value}")
        return value

    @validates("severity")
    def _validate_severity(self, _key: str, value: str) -> str:
        if value not in _VALID_FINDING_SEVERITIES:
            raise ValueError(f"Invalid finding severity: {value}")
        return value

    @validates("provenance")
    def _validate_provenance(self, _key: str, value: str) -> str:
        if value not in _VALID_PROVENANCE_TAGS:
            raise ValueError(f"Invalid finding provenance: {value}")
        return value


class ExperimentComparison(TimestampMixin, Base):
    """Statistical and quality-gated comparison between baseline and candidate runs."""

    __tablename__ = "experiment_comparisons"
    __table_args__ = (
        CheckConstraint(
            "baseline_run_id != candidate_run_id",
            name="ck_experiment_comparisons_distinct_runs",
        ),
        CheckConstraint(
            "quality_status IN ('VERIFIED','DEGRADED','INCONCLUSIVE','UNVERIFIED')",
            name="ck_experiment_comparisons_quality_status",
        ),
        CheckConstraint(
            "outcome IN ('IMPROVED','REGRESSED','NEUTRAL','INCONCLUSIVE',"
            "'UNVERIFIED_QUALITY','BLOCKED_BY_QUALITY')",
            name="ck_experiment_comparisons_outcome",
        ),
        CheckConstraint(
            "NOT (outcome = 'IMPROVED' AND quality_status IN ('UNVERIFIED','DEGRADED'))",
            name="ck_experiment_comparisons_quality_gate",
        ),
        Index("ix_experiment_comparisons_runs", "baseline_run_id", "candidate_run_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    baseline_run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("benchmark_runs.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    candidate_run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("benchmark_runs.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    flag_diff_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    performance_delta_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    quality_baseline: Mapped[float | None] = mapped_column(Float, nullable=True)
    quality_candidate: Mapped[float | None] = mapped_column(Float, nullable=True)
    quality_delta: Mapped[float | None] = mapped_column(Float, nullable=True)
    quality_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=QualityStatus.UNVERIFIED.value, index=True
    )
    outcome: Mapped[str] = mapped_column(String(32), nullable=False, index=True)

    baseline_run: Mapped[BenchmarkRun] = relationship(foreign_keys=[baseline_run_id])
    candidate_run: Mapped[BenchmarkRun] = relationship(foreign_keys=[candidate_run_id])

    @validates("quality_status")
    def _validate_quality_status(self, _key: str, value: str) -> str:
        if value not in _VALID_QUALITY_STATUSES:
            raise ValueError(f"Invalid quality_status: {value}")
        return value

    @validates("outcome")
    def _validate_outcome(self, _key: str, value: str) -> str:
        if value not in _VALID_EXPERIMENT_OUTCOMES:
            raise ValueError(f"Invalid outcome: {value}")
        return value
