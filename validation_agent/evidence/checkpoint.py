"""Disconnect-resilient checkpointing and strict resume validation for Colab runs."""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from validation_agent.config.schema import MANDATORY_PYTHON_MAJOR_MINOR
from validation_agent.evidence.collector import (
    EvidenceIntegrityError,
    SecretLeakError,
    compute_sha256_bytes,
    compute_sha256_file,
    verify_manifest,
)
from validation_agent.orchestrator.contracts import (
    SCHEMA_VERSION,
    ValidationStageId,
    ValidationStatus,
)
from validation_agent.orchestrator.safety import (
    WriteFence,
    scan_for_secrets,
    validate_safe_relative_path,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GPU_DEPENDENT_STAGES: frozenset[ValidationStageId] = frozenset(
    {
        ValidationStageId.GPU,
        ValidationStageId.INFERENCE,
        ValidationStageId.PERFORMANCE,
    }
)


class CheckpointError(ValueError):
    """Base error for checkpoint serialization, integrity, or resume validation."""


class CheckpointCorruptionError(CheckpointError):
    """Raised when checkpoint.json is malformed, tampered with, or incomplete."""


class RuntimeIdentity(BaseModel):
    """Snapshot of the agent, target project, Python runtime, and GPU identity."""

    model_config = ConfigDict(extra="forbid")

    agent_source_version: str = Field(min_length=1)
    target_project_root: str = Field(min_length=1)
    target_project_digest: str = Field(min_length=64, max_length=64)
    python_version: str = Field(min_length=1)
    collector_host_id: str | None = None
    gpu_uuid: str | None = None
    gpu_model: str | None = None

    @field_validator("target_project_digest")
    @classmethod
    def _check_digest(cls, value: str) -> str:
        clean = value.strip().lower()
        if not _SHA256_RE.match(clean):
            raise ValueError(
                "target_project_digest must be a 64-character hex SHA-256 digest."
            )
        return clean


class CheckpointRecord(BaseModel):
    """Tamper-evident checkpoint persisted at stage boundaries for resume recovery."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION)
    run_id: str = Field(min_length=1, max_length=128)
    profile_name: str = Field(min_length=1, max_length=128)
    current_stage: ValidationStageId
    completed_stages: list[ValidationStageId] = Field(default_factory=list)
    stage_statuses: dict[ValidationStageId, ValidationStatus] = Field(
        default_factory=dict
    )
    artifact_hashes: dict[str, str] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    runtime_identity: RuntimeIdentity
    checkpoint_sha256: str = Field(min_length=64, max_length=64)

    @field_validator("checkpoint_sha256")
    @classmethod
    def _check_checkpoint_sha(cls, value: str) -> str:
        clean = value.strip().lower()
        if not _SHA256_RE.match(clean):
            raise ValueError(
                "checkpoint_sha256 must be a 64-character hex SHA-256 digest."
            )
        return clean

    @field_validator("artifact_hashes")
    @classmethod
    def _check_artifact_hashes(cls, value: dict[str, str]) -> dict[str, str]:
        normalized: dict[str, str] = {}
        for rel_path, digest in value.items():
            safe_rel = validate_safe_relative_path(rel_path).as_posix()
            clean_digest = digest.strip().lower()
            if not _SHA256_RE.match(clean_digest):
                raise ValueError(f"Invalid SHA-256 digest for artifact {rel_path!r}.")
            normalized[safe_rel] = clean_digest
        return normalized


class ResumeValidationResult(BaseModel):
    """Outcome of strict pre-resume verification."""

    model_config = ConfigDict(extra="forbid")

    can_resume: bool
    run_id: str
    verified_artifact_count: int = Field(ge=0)
    remaining_stages: list[ValidationStageId] = Field(default_factory=list)
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _canonical_checkpoint_payload(
    *,
    schema_version: str,
    run_id: str,
    profile_name: str,
    current_stage: ValidationStageId,
    completed_stages: list[ValidationStageId],
    stage_statuses: dict[ValidationStageId, ValidationStatus],
    artifact_hashes: dict[str, str],
    created_at: datetime,
    updated_at: datetime,
    runtime_identity: RuntimeIdentity,
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "run_id": run_id,
        "profile_name": profile_name,
        "current_stage": current_stage.value,
        "completed_stages": [stage.value for stage in completed_stages],
        "stage_statuses": {k.value: v.value for k, v in stage_statuses.items()},
        "artifact_hashes": dict(sorted(artifact_hashes.items())),
        "created_at": created_at.isoformat(),
        "updated_at": updated_at.isoformat(),
        "runtime_identity": runtime_identity.model_dump(mode="json"),
    }


def _compute_checkpoint_digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return compute_sha256_bytes(canonical)


def _parse_python_major_minor(version_str: str) -> tuple[int, int] | None:
    parts = version_str.strip().split(".")
    if len(parts) < 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


class CheckpointManager:
    """Writes and verifies checkpoints strictly inside a WriteFence-protected directory."""

    def __init__(self, *, run_dir: Path, write_fence: WriteFence) -> None:
        self.write_fence = write_fence
        self.run_dir = write_fence.resolve_writable_path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def write_checkpoint(
        self,
        *,
        run_id: str,
        profile_name: str,
        current_stage: ValidationStageId,
        completed_stages: list[ValidationStageId],
        stage_statuses: dict[ValidationStageId, ValidationStatus],
        artifact_hashes: dict[str, str],
        runtime_identity: RuntimeIdentity,
        created_at: datetime | None = None,
        filename: str = "checkpoint.json",
    ) -> tuple[Path, CheckpointRecord]:
        """Compute self-integrity digest, secret-scan, and atomically persist checkpoint."""
        now = datetime.now(UTC)
        created = created_at or now
        normalized_hashes = {
            validate_safe_relative_path(k).as_posix(): v.strip().lower()
            for k, v in artifact_hashes.items()
        }
        payload = _canonical_checkpoint_payload(
            schema_version=SCHEMA_VERSION,
            run_id=run_id,
            profile_name=profile_name,
            current_stage=current_stage,
            completed_stages=completed_stages,
            stage_statuses=stage_statuses,
            artifact_hashes=normalized_hashes,
            created_at=created,
            updated_at=now,
            runtime_identity=runtime_identity,
        )
        digest = _compute_checkpoint_digest(payload)
        record = CheckpointRecord(
            schema_version=SCHEMA_VERSION,
            run_id=run_id,
            profile_name=profile_name,
            current_stage=current_stage,
            completed_stages=list(completed_stages),
            stage_statuses=dict(stage_statuses),
            artifact_hashes=normalized_hashes,
            created_at=created,
            updated_at=now,
            runtime_identity=runtime_identity,
            checkpoint_sha256=digest,
        )

        rendered = (
            json.dumps(record.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
        )
        leaked = scan_for_secrets(rendered)
        if leaked:
            raise SecretLeakError(
                f"Refusing to persist checkpoint containing secrets (rules: {leaked})."
            )

        dest_path = self.write_fence.resolve_writable_child(self.run_dir, filename)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_name = f".{dest_path.name}.tmp.{uuid4().hex[:12]}"
        tmp_path = self.write_fence.resolve_writable_path(dest_path.parent / tmp_name)
        try:
            with tmp_path.open("wb") as fh:
                fh.write(rendered.encode("utf-8"))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, dest_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        return dest_path, record


def load_and_verify_checkpoint(checkpoint_path: Path) -> CheckpointRecord:
    """Load ``checkpoint.json`` and verify its schema, secret hygiene, and self-hash."""
    resolved = Path(checkpoint_path).resolve(strict=False)
    if not resolved.is_file():
        raise CheckpointCorruptionError(f"Checkpoint file not found: {resolved}")

    raw_text = resolved.read_text(encoding="utf-8")
    leaked = scan_for_secrets(raw_text)
    if leaked:
        raise SecretLeakError(
            f"Checkpoint {resolved} contains unredacted secrets (rules: {leaked})."
        )

    try:
        data = json.loads(raw_text)
        record = CheckpointRecord.model_validate(data)
    except Exception as exc:
        raise CheckpointCorruptionError(
            f"Checkpoint JSON/schema invalid: {exc}"
        ) from exc

    expected_payload = _canonical_checkpoint_payload(
        schema_version=record.schema_version,
        run_id=record.run_id,
        profile_name=record.profile_name,
        current_stage=record.current_stage,
        completed_stages=record.completed_stages,
        stage_statuses=record.stage_statuses,
        artifact_hashes=record.artifact_hashes,
        created_at=record.created_at,
        updated_at=record.updated_at,
        runtime_identity=record.runtime_identity,
    )
    computed_digest = _compute_checkpoint_digest(expected_payload)
    if computed_digest != record.checkpoint_sha256:
        raise CheckpointCorruptionError(
            "Checkpoint self-integrity verification failed (tampered or truncated): "
            f"expected {record.checkpoint_sha256}, computed {computed_digest}."
        )

    return record


def validate_resume(
    *,
    checkpoint_path: Path,
    run_dir: Path,
    current_identity: RuntimeIdentity,
    planned_stages: list[ValidationStageId],
    required_python_major_minor: tuple[int, int] = MANDATORY_PYTHON_MAJOR_MINOR,
) -> ResumeValidationResult:
    """Strictly verify checkpoint, artifacts, target project, Python, and GPU identity."""
    record = load_and_verify_checkpoint(checkpoint_path)
    resolved_run_dir = Path(run_dir).resolve(strict=False)
    blocking_reasons: list[str] = []
    warnings: list[str] = []

    # 1. Verify previously completed artifacts on disk.
    verified_artifacts = 0
    for rel_path, expected_sha in sorted(record.artifact_hashes.items()):
        safe_rel = validate_safe_relative_path(rel_path)
        artifact_path = (resolved_run_dir / safe_rel).resolve(strict=False)
        try:
            artifact_path.relative_to(resolved_run_dir)
        except ValueError:
            blocking_reasons.append(f"artifact_path_escape:{rel_path}")
            continue
        if not artifact_path.is_file():
            blocking_reasons.append(f"missing_artifact:{rel_path}")
            continue
        actual_sha, _ = compute_sha256_file(artifact_path)
        if actual_sha != expected_sha:
            blocking_reasons.append(
                f"artifact_hash_mismatch:{rel_path} (expected={expected_sha[:12]}, "
                f"actual={actual_sha[:12]})"
            )
            continue
        verified_artifacts += 1

    manifest_path = resolved_run_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            verify_manifest(manifest_path, resolved_run_dir)
        except (EvidenceIntegrityError, SecretLeakError) as exc:
            blocking_reasons.append(f"manifest_verification_failed:{exc}")

    # 2. Revalidate target project identity.
    prev_id = record.runtime_identity
    if prev_id.target_project_root != current_identity.target_project_root:
        blocking_reasons.append(
            "target_project_root_mismatch: "
            f"checkpoint={prev_id.target_project_root!r} vs "
            f"current={current_identity.target_project_root!r}"
        )
    if prev_id.target_project_digest != current_identity.target_project_digest:
        blocking_reasons.append(
            "target_project_digest_mismatch: authoritative target project changed since checkpoint."
        )

    # 3. Recheck execution environment (Python version & agent version).
    current_py_mm = _parse_python_major_minor(current_identity.python_version)
    if current_py_mm != required_python_major_minor:
        blocking_reasons.append(
            f"python_version_incompatible: required {required_python_major_minor}, "
            f"got {current_identity.python_version!r}"
        )
    if prev_id.python_version != current_identity.python_version:
        warnings.append(
            f"Python patch version changed across resume: {prev_id.python_version} -> "
            f"{current_identity.python_version}"
        )
    if prev_id.agent_source_version != current_identity.agent_source_version:
        blocking_reasons.append(
            f"agent_source_version_mismatch: checkpoint={prev_id.agent_source_version!r} vs "
            f"current={current_identity.agent_source_version!r}"
        )

    # 4. Determine remaining stages and enforce GPU identity consistency.
    completed_set = set(record.completed_stages)
    remaining_stages = [stage for stage in planned_stages if stage not in completed_set]

    gpu_work_involved = bool(
        (completed_set & GPU_DEPENDENT_STAGES)
        or (set(remaining_stages) & GPU_DEPENDENT_STAGES)
    )
    if gpu_work_involved:
        if prev_id.gpu_uuid and current_identity.gpu_uuid != prev_id.gpu_uuid:
            blocking_reasons.append(
                f"gpu_identity_mismatch: checkpoint gpu_uuid={prev_id.gpu_uuid!r} vs "
                f"current gpu_uuid={current_identity.gpu_uuid!r}; refusing to combine "
                "measurements across different GPU environments."
            )
        elif prev_id.gpu_uuid is None and current_identity.gpu_uuid is not None:
            if completed_set & GPU_DEPENDENT_STAGES:
                blocking_reasons.append(
                    "gpu_identity_mismatch: prior GPU-dependent stage ran without GPU "
                    f"but current runtime has gpu_uuid={current_identity.gpu_uuid!r}."
                )
            else:
                warnings.append(
                    "GPU attached on resume where none was recorded during prior CPU stages."
                )

        if (
            prev_id.collector_host_id
            and current_identity.collector_host_id
            and prev_id.collector_host_id != current_identity.collector_host_id
        ):
            warnings.append(
                f"Collector host identity changed across Colab reconnect: "
                f"{prev_id.collector_host_id} -> {current_identity.collector_host_id}"
            )

    return ResumeValidationResult(
        can_resume=len(blocking_reasons) == 0,
        run_id=record.run_id,
        verified_artifact_count=verified_artifacts,
        remaining_stages=remaining_stages,
        blocking_reasons=blocking_reasons,
        warnings=warnings,
    )
