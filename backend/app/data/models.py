"""Canonical SQLAlchemy 2 ORM models for AI Performance Intelligence."""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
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
from app.data.base import Base, TimestampMixin, generate_uuid, utc_now

_VALID_PROVENANCE_TAGS = frozenset(tag.value for tag in ProvenanceTag)
_VALID_BENCHMARK_STATUSES = frozenset(status.value for status in BenchmarkStatus)
_VALID_FINDING_STATUSES = frozenset(status.value for status in FindingStatus)
_VALID_FINDING_SEVERITIES = frozenset(sev.value for sev in FindingSeverity)
_VALID_QUALITY_STATUSES = frozenset(status.value for status in QualityStatus)
_VALID_EXPERIMENT_OUTCOMES = frozenset(outcome.value for outcome in ExperimentOutcome)
_VALID_RECOMMENDATION_STATUSES = frozenset(status.value for status in RecommendationStatus)
_VALID_OPT_EXPERIMENT_STATUSES = frozenset(status.value for status in OptimizationExperimentStatus)
_VALID_CONFIG_VERIFICATION_STATUSES = frozenset(status.value for status in ConfigVerificationStatus)
_VALID_QUALITY_EVAL_STATUSES = frozenset(status.value for status in QualityEvaluationStatus)
_VALID_OPT_DECISIONS = frozenset(decision.value for decision in OptimizationDecision)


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


class OptimizationRecommendation(TimestampMixin, Base):
    """Hardware-aware configuration recommendation grounded in real BottleneckFindings."""

    __tablename__ = "optimization_recommendations"
    __table_args__ = (
        CheckConstraint(
            "status IN ('PROPOSED','BLOCKED','EXPORTED','SUPERSEDED')",
            name="ck_opt_recommendations_status",
        ),
        CheckConstraint(
            "provenance IN ('MEASURED','SIMULATED','ESTIMATED','THEORETICAL','UNAVAILABLE')",
            name="ck_opt_recommendations_provenance",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    baseline_benchmark_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("benchmark_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    finding_ids_json: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    category: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    evidence_summary_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    suggested_config_change_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    hardware_compatibility_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    vllm_compatibility_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    model_compatibility_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    requires_restart: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    expected_direction: Mapped[str] = mapped_column(String(255), nullable=False)
    estimated_performance_impact: Mapped[str] = mapped_column(
        String(255), nullable=False, default="Unknown — requires experiment"
    )
    risks_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    validation_procedure_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=RecommendationStatus.PROPOSED.value, index=True
    )
    provenance: Mapped[str] = mapped_column(
        String(32), nullable=False, default=ProvenanceTag.ESTIMATED.value, index=True
    )

    @validates("status")
    def _validate_status(self, _key: str, value: str) -> str:
        if value not in _VALID_RECOMMENDATION_STATUSES:
            raise ValueError(f"Invalid recommendation status: {value}")
        return value

    @validates("provenance")
    def _validate_provenance(self, _key: str, value: str) -> str:
        if value not in _VALID_PROVENANCE_TAGS:
            raise ValueError(f"Invalid recommendation provenance: {value}")
        return value


class OptimizationExperiment(TimestampMixin, Base):
    """Baseline vs. candidate optimization experiment with export-mode artifact and verification."""

    __tablename__ = "optimization_experiments"
    __table_args__ = (
        CheckConstraint(
            "status IN ('DRAFT','EXPORTED','CANDIDATE_ATTACHED','COMPARED','FAILED','COMPLETED')",
            name="ck_opt_experiments_status",
        ),
        CheckConstraint(
            "config_verification_status IN ('UNVERIFIED','VERIFIED','MISMATCH')",
            name="ck_opt_experiments_config_verification",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    recommendation_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("optimization_recommendations.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    baseline_run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("benchmark_runs.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    candidate_run_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("benchmark_runs.id", ondelete="RESTRICT"), nullable=True, index=True
    )
    baseline_repetition_group_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    candidate_repetition_group_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    workload_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("workloads.id", ondelete="RESTRICT"), nullable=False
    )
    model_spec_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("model_specs.id", ondelete="RESTRICT"), nullable=False
    )
    hardware_profile_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("hardware_profiles.id", ondelete="RESTRICT"), nullable=False
    )
    baseline_config_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    proposed_candidate_config_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    actual_applied_config_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    flag_diff_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    export_artifact_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    config_verification_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=ConfigVerificationStatus.UNVERIFIED.value, index=True
    )
    config_verification_details_json: Mapped[dict[str, Any] | None] = mapped_column(
        JSON, nullable=True
    )
    changed_dimensions_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=OptimizationExperimentStatus.DRAFT.value, index=True
    )
    failure_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    @validates("status")
    def _validate_status(self, _key: str, value: str) -> str:
        if value not in _VALID_OPT_EXPERIMENT_STATUSES:
            raise ValueError(f"Invalid optimization experiment status: {value}")
        return value

    @validates("config_verification_status")
    def _validate_verification(self, _key: str, value: str) -> str:
        if value not in _VALID_CONFIG_VERIFICATION_STATUSES:
            raise ValueError(f"Invalid config_verification_status: {value}")
        return value


class QualityEvaluation(TimestampMixin, Base):
    """Persisted output quality evaluation against a versioned deterministic dataset."""

    __tablename__ = "quality_evaluations"
    __table_args__ = (
        CheckConstraint("role IN ('baseline','candidate')", name="ck_quality_evals_role"),
        CheckConstraint(
            "evaluator_type IN ('deterministic','model_graded')",
            name="ck_quality_evals_evaluator_type",
        ),
        CheckConstraint(
            "status IN ('COMPLETED','FAILED','INCOMPLETE')",
            name="ck_quality_evals_status",
        ),
        CheckConstraint(
            "provenance IN ('MEASURED','SIMULATED','ESTIMATED','THEORETICAL','UNAVAILABLE')",
            name="ck_quality_evals_provenance",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    experiment_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("optimization_experiments.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    benchmark_run_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("benchmark_runs.id", ondelete="SET NULL"), nullable=True, index=True
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    dataset_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    dataset_version: Mapped[str] = mapped_column(String(64), nullable=False)
    prompt_template_id: Mapped[str] = mapped_column(String(128), nullable=False)
    sampling_params_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    model_revision: Mapped[str | None] = mapped_column(String(128), nullable=True)
    quantization_method: Mapped[str | None] = mapped_column(String(128), nullable=True)
    model_artifact: Mapped[str | None] = mapped_column(String(255), nullable=True)
    evaluator_type: Mapped[str] = mapped_column(String(32), nullable=False, default="deterministic")
    evaluator_metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    item_results_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    provenance: Mapped[str] = mapped_column(
        String(32), nullable=False, default=ProvenanceTag.MEASURED.value, index=True
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=QualityEvaluationStatus.COMPLETED.value, index=True
    )

    @validates("status")
    def _validate_status(self, _key: str, value: str) -> str:
        if value not in _VALID_QUALITY_EVAL_STATUSES:
            raise ValueError(f"Invalid quality evaluation status: {value}")
        return value

    @validates("provenance")
    def _validate_provenance(self, _key: str, value: str) -> str:
        if value not in _VALID_PROVENANCE_TAGS:
            raise ValueError(f"Invalid quality evaluation provenance: {value}")
        return value


class OptimizationOutcome(TimestampMixin, Base):
    """Complete quality-gated optimization outcome linking configs, stats, and quality."""

    __tablename__ = "optimization_outcomes"
    __table_args__ = (
        CheckConstraint(
            "quality_status IN ('VERIFIED','DEGRADED','INCONCLUSIVE','UNVERIFIED')",
            name="ck_opt_outcomes_quality_status",
        ),
        CheckConstraint(
            "final_decision IN ('OPTIMIZATION_ACCEPTED','QUALITY_REJECTED','QUALITY_UNVERIFIED',"
            "'PERFORMANCE_REGRESSED','EXPERIMENT_FAILED','CONFIG_MISMATCH','INCONCLUSIVE',"
            "'NEUTRAL')",
            name="ck_opt_outcomes_final_decision",
        ),
        CheckConstraint(
            "NOT (final_decision = 'OPTIMIZATION_ACCEPTED' "
            "AND quality_status IN ('UNVERIFIED','DEGRADED','INCONCLUSIVE'))",
            name="ck_opt_outcomes_quality_gate",
        ),
        CheckConstraint(
            "provenance IN ('MEASURED','SIMULATED','ESTIMATED','THEORETICAL','UNAVAILABLE')",
            name="ck_opt_outcomes_provenance",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    experiment_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("optimization_experiments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    comparison_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("experiment_comparisons.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    baseline_config_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    candidate_config_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    actual_applied_config_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    hardware_snapshot_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    workload_snapshot_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    model_snapshot_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    benchmark_results_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    statistical_comparison_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    baseline_quality_eval_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("quality_evaluations.id", ondelete="SET NULL"),
        nullable=True,
    )
    candidate_quality_eval_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("quality_evaluations.id", ondelete="SET NULL"),
        nullable=True,
    )
    quality_comparison_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    acceptance_thresholds_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    quality_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=QualityStatus.UNVERIFIED.value, index=True
    )
    final_decision: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    failure_reasons_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    prediction_error_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    provenance: Mapped[str] = mapped_column(
        String(32), nullable=False, default=ProvenanceTag.MEASURED.value, index=True
    )

    @validates("quality_status")
    def _validate_quality_status(self, _key: str, value: str) -> str:
        if value not in _VALID_QUALITY_STATUSES:
            raise ValueError(f"Invalid outcome quality_status: {value}")
        return value

    @validates("final_decision")
    def _validate_final_decision(self, _key: str, value: str) -> str:
        if value not in _VALID_OPT_DECISIONS:
            raise ValueError(f"Invalid final_decision: {value}")
        return value

    @validates("provenance")
    def _validate_provenance(self, _key: str, value: str) -> str:
        if value not in _VALID_PROVENANCE_TAGS:
            raise ValueError(f"Invalid outcome provenance: {value}")
        return value
