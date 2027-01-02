"""Canonical Stage 1 data contracts for the AIPI Validation Agent.

These schemas are framework-independent (Pydantic v2 + Python 3.12 stdlib only)
and mirror the provenance honesty rules in AGENTS.md without importing from
``backend/app/``.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0.0"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ProvenanceTag(StrEnum):
    """Mandatory provenance classification per AGENTS.md Section 4."""

    MEASURED = "MEASURED"
    SIMULATED = "SIMULATED"
    ESTIMATED = "ESTIMATED"
    THEORETICAL = "THEORETICAL"
    UNAVAILABLE = "UNAVAILABLE"


class ValidationStageId(StrEnum):
    """Canonical validation pipeline stages."""

    BOOTSTRAP = "bootstrap"
    ENVIRONMENT = "environment"
    DATABASE_READINESS = "database_readiness"
    BACKEND_TESTS = "backend_tests"
    GPU = "gpu"
    INFERENCE = "inference"
    PERFORMANCE = "performance"
    EVIDENCE_MANIFEST = "evidence_manifest"
    TRIAGE = "triage"
    REPORTING = "reporting"


class ValidationStatus(StrEnum):
    """Execution verdict for a validation stage or overall run."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    PASSED = "PASSED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"
    SKIPPED = "SKIPPED"
    SKIPPED_NO_GPU = "SKIPPED_NO_GPU"
    UNAVAILABLE = "UNAVAILABLE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class ExecutionMode(StrEnum):
    """Explicit operational mode separating read-only checks from approved live runs."""

    READ_ONLY = "read_only"
    APPROVED_ACTIVE = "approved_active"


class HardwareValidationVerdict(StrEnum):
    """Honesty classification of whether physical NVIDIA GPU validation occurred."""

    REAL_GPU_VALIDATED = "REAL_GPU_VALIDATED"
    CPU_ONLY_VERIFIED_NO_GPU = "CPU_ONLY_VERIFIED_NO_GPU"
    GPU_PRESENT_READ_ONLY = "GPU_PRESENT_READ_ONLY"
    INCOMPLETE_OR_FAILED = "INCOMPLETE_OR_FAILED"


class EvidenceKind(StrEnum):
    """Supported immutable evidence artifact categories."""

    COMMAND_OUTPUT = "command_output"
    JSON_ARTIFACT = "json_artifact"
    ENV_SNAPSHOT = "env_snapshot"
    INTEGRITY_MANIFEST = "integrity_manifest"
    TEST_REPORT = "test_report"
    LOG_EXCERPT = "log_excerpt"
    CHECKPOINT = "checkpoint"


class RecommendationSeverity(StrEnum):
    """Severity level for non-mutating fix recommendations."""

    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


def _require_tz_aware(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware (UTC offset required).")
    return value


def _validate_safe_relative_artifact_path(value: str) -> str:
    if not value or not value.strip():
        raise ValueError("relative_path must not be empty.")
    if "\x00" in value:
        raise ValueError("relative_path must not contain NUL bytes.")
    normalized = value.replace("\\", "/")
    posix = PurePosixPath(normalized)
    win = PureWindowsPath(value)
    if posix.is_absolute() or win.is_absolute() or win.drive:
        raise ValueError(f"relative_path must be relative, got: {value!r}")
    if ".." in posix.parts:
        raise ValueError(
            f"relative_path must not contain parent traversal ('..'): {value!r}"
        )
    return posix.as_posix()


class EvidenceRecord(BaseModel):
    """Metadata for a single immutable, secret-scanned evidence artifact."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(min_length=1, max_length=128)
    stage_id: ValidationStageId
    kind: EvidenceKind
    relative_path: str = Field(min_length=1, max_length=512)
    sha256: str = Field(description="Lowercase 64-character hex SHA-256 digest.")
    size_bytes: int = Field(ge=0)
    provenance: ProvenanceTag
    captured_at: datetime
    redaction_applied: bool = True
    secret_scan_passed: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("relative_path")
    @classmethod
    def _check_relative_path(cls, value: str) -> str:
        return _validate_safe_relative_artifact_path(value)

    @field_validator("sha256")
    @classmethod
    def _check_sha256(cls, value: str) -> str:
        clean = value.strip().lower()
        if not _SHA256_RE.match(clean):
            raise ValueError("sha256 must be a 64-character hexadecimal digest.")
        return clean

    @field_validator("captured_at")
    @classmethod
    def _check_captured_at(cls, value: datetime) -> datetime:
        return _require_tz_aware(value, "captured_at")

    @model_validator(mode="after")
    def _check_secret_hygiene(self) -> EvidenceRecord:
        if not self.secret_scan_passed:
            raise ValueError(
                "Refusing to record evidence with secret_scan_passed=False; "
                "redact or quarantine artifacts before persistence."
            )
        return self


class StageResult(BaseModel):
    """Structured result emitted by a single validation stage."""

    model_config = ConfigDict(extra="forbid")

    stage_id: ValidationStageId
    status: ValidationStatus
    provenance: ProvenanceTag
    started_at: datetime
    completed_at: datetime
    duration_s: float = Field(ge=0.0)
    summary: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("started_at", "completed_at")
    @classmethod
    def _check_timestamps(cls, value: datetime) -> datetime:
        return _require_tz_aware(value, "timestamp")

    @model_validator(mode="after")
    def _check_stage_consistency(self) -> StageResult:
        if self.completed_at < self.started_at:
            raise ValueError(
                "completed_at must be greater than or equal to started_at."
            )
        if (
            self.status
            in {
                ValidationStatus.SKIPPED,
                ValidationStatus.SKIPPED_NO_GPU,
                ValidationStatus.UNAVAILABLE,
            }
            and self.provenance == ProvenanceTag.MEASURED
        ):
            raise ValueError(
                f"Stage with status {self.status.value} cannot claim MEASURED provenance."
            )
        return self


class RecommendationItem(BaseModel):
    """Non-mutating remediation recommendation grounded in collected evidence."""

    model_config = ConfigDict(extra="forbid")

    recommendation_id: str = Field(min_length=1, max_length=128)
    stage_id: ValidationStageId
    severity: RecommendationSeverity
    title: str = Field(min_length=1, max_length=256)
    rationale: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    suggested_action: str = Field(min_length=1)
    requires_human_approval: bool = True


class TargetIntegritySummary(BaseModel):
    """Pre- vs. post-run file integrity report for the authoritative target project."""

    model_config = ConfigDict(extra="forbid")

    target_root: str = Field(min_length=1)
    digest_algorithm: str = Field(default="sha256", pattern="^sha256$")
    files_checked: int = Field(ge=0)
    pre_run_digest: str
    post_run_digest: str
    unchanged: bool
    modified_files: list[str] = Field(default_factory=list)
    added_files: list[str] = Field(default_factory=list)
    removed_files: list[str] = Field(default_factory=list)
    skipped_symlinks: list[str] = Field(default_factory=list)

    @field_validator("pre_run_digest", "post_run_digest")
    @classmethod
    def _check_digests(cls, value: str) -> str:
        clean = value.strip().lower()
        if not _SHA256_RE.match(clean):
            raise ValueError(
                "Integrity digest must be a 64-character hex SHA-256 string."
            )
        return clean

    @model_validator(mode="after")
    def _check_unchanged_consistency(self) -> TargetIntegritySummary:
        has_diffs = bool(self.modified_files or self.added_files or self.removed_files)
        digests_match = self.pre_run_digest == self.post_run_digest
        if self.unchanged and (has_diffs or not digests_match):
            raise ValueError(
                "TargetIntegritySummary cannot set unchanged=True when diffs exist "
                "or pre/post digests differ."
            )
        if not self.unchanged and not has_diffs and digests_match:
            raise ValueError(
                "TargetIntegritySummary set unchanged=False despite matching digests and no diffs."
            )
        return self


class ValidationReport(BaseModel):
    """Top-level validation report persisted as JSON and rendered to Markdown."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION)
    run_id: str = Field(min_length=1, max_length=128)
    profile_name: str = Field(min_length=1, max_length=128)
    execution_mode: ExecutionMode
    agent_source_root: str = Field(min_length=1)
    target_project_root: str = Field(min_length=1)
    evidence_output_dir: str = Field(min_length=1)
    python_version: str = Field(min_length=1)
    hardware_verdict: HardwareValidationVerdict
    overall_status: ValidationStatus
    started_at: datetime
    completed_at: datetime
    stages: list[StageResult] = Field(default_factory=list)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    target_integrity: TargetIntegritySummary | None = None
    recommendations: list[RecommendationItem] = Field(default_factory=list)
    honesty_statement: str = Field(min_length=1)

    @field_validator("started_at", "completed_at")
    @classmethod
    def _check_timestamps(cls, value: datetime) -> datetime:
        return _require_tz_aware(value, "timestamp")

    @model_validator(mode="after")
    def _check_report_invariants(self) -> ValidationReport:
        if self.completed_at < self.started_at:
            raise ValueError("Report completed_at must be >= started_at.")

        norm_agent = self.agent_source_root.replace("\\", "/").rstrip("/")
        norm_target = self.target_project_root.replace("\\", "/").rstrip("/")
        if norm_agent == norm_target:
            raise ValueError(
                "agent_source_root and target_project_root must be distinct; "
                "the agent must never assume its own source directory is the validated target."
            )

        known_evidence_ids = {rec.evidence_id for rec in self.evidence}
        for stage in self.stages:
            missing = [
                eid for eid in stage.evidence_ids if eid not in known_evidence_ids
            ]
            if missing:
                raise ValueError(
                    f"Stage {stage.stage_id.value} references unknown evidence_ids: {missing}"
                )
        for rec in self.recommendations:
            missing = [eid for eid in rec.evidence_ids if eid not in known_evidence_ids]
            if missing:
                raise ValueError(
                    f"Recommendation {rec.recommendation_id} references unknown "
                    f"evidence_ids: {missing}"
                )

        if self.hardware_verdict == HardwareValidationVerdict.REAL_GPU_VALIDATED:
            gpu_stage = next(
                (s for s in self.stages if s.stage_id == ValidationStageId.GPU), None
            )
            if (
                gpu_stage is None
                or gpu_stage.status != ValidationStatus.PASSED
                or gpu_stage.provenance != ProvenanceTag.MEASURED
            ):
                raise ValueError(
                    "REAL_GPU_VALIDATED requires a PASSED GPU stage with MEASURED provenance."
                )

        return self
