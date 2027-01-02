"""Unit tests for Stage 2 checkpointing, resume validation, and atomic Drive sync."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from validation_agent.evidence.checkpoint import (
    CheckpointCorruptionError,
    CheckpointManager,
    RuntimeIdentity,
    load_and_verify_checkpoint,
    validate_resume,
)
from validation_agent.evidence.collector import EvidenceCollector
from validation_agent.evidence.sync import (
    DriveSyncError,
    DriveSynchronizer,
    generate_run_id,
)
from validation_agent.orchestrator.contracts import (
    EvidenceKind,
    ProvenanceTag,
    ValidationStageId,
    ValidationStatus,
)
from validation_agent.orchestrator.safety import PathSafetyError, WriteFence

TARGET_DIGEST = "b" * 64


def _setup_dirs(tmp_path: Path) -> tuple[Path, Path, Path, WriteFence]:
    target_dir = tmp_path / "working_project_from_backup"
    target_dir.mkdir()
    staging_root = tmp_path / "tmp_staging"
    staging_root.mkdir()
    drive_root = tmp_path / "drive_validation_runs"
    drive_root.mkdir()
    fence = WriteFence(
        allowed_write_roots=[staging_root, drive_root],
        forbidden_roots=[target_dir],
    )
    return target_dir, staging_root, drive_root, fence


def _identity(
    target_root: Path,
    *,
    digest: str = TARGET_DIGEST,
    py_ver: str = "3.12.3",
    gpu_uuid: str | None = "GPU-aaaa-1111",
    agent_ver: str = "0.1.0",
) -> RuntimeIdentity:
    return RuntimeIdentity(
        agent_source_version=agent_ver,
        target_project_root=target_root.as_posix(),
        target_project_digest=digest,
        python_version=py_ver,
        collector_host_id="colab-vm-1:abc123",
        gpu_uuid=gpu_uuid,
        gpu_model="NVIDIA L4" if gpu_uuid else None,
    )


def test_checkpoint_creation_verification_and_valid_resume(tmp_path: Path) -> None:
    target_dir, staging_root, _, fence = _setup_dirs(tmp_path)
    run_id = generate_run_id()
    run_dir = staging_root / run_id

    collector = EvidenceCollector(run_id=run_id, run_dir=run_dir, write_fence=fence)
    ev = collector.collect_json(
        stage_id=ValidationStageId.ENVIRONMENT,
        kind=EvidenceKind.ENV_SNAPSHOT,
        relative_path="environment/env.json",
        payload={"python": "3.12.3"},
        provenance=ProvenanceTag.MEASURED,
    )

    ident = _identity(target_dir)
    mgr = CheckpointManager(run_dir=run_dir, write_fence=fence)
    ckpt_path, ckpt = mgr.write_checkpoint(
        run_id=run_id,
        profile_name="colab_gpu_py312",
        current_stage=ValidationStageId.GPU,
        completed_stages=[ValidationStageId.BOOTSTRAP, ValidationStageId.ENVIRONMENT],
        stage_statuses={
            ValidationStageId.BOOTSTRAP: ValidationStatus.PASSED,
            ValidationStageId.ENVIRONMENT: ValidationStatus.PASSED,
        },
        artifact_hashes={ev.relative_path: ev.sha256},
        runtime_identity=ident,
    )

    loaded = load_and_verify_checkpoint(ckpt_path)
    assert loaded.checkpoint_sha256 == ckpt.checkpoint_sha256

    planned = [
        ValidationStageId.BOOTSTRAP,
        ValidationStageId.ENVIRONMENT,
        ValidationStageId.GPU,
        ValidationStageId.REPORTING,
    ]
    res = validate_resume(
        checkpoint_path=ckpt_path,
        run_dir=run_dir,
        current_identity=ident,
        planned_stages=planned,
    )
    assert res.can_resume is True
    assert res.verified_artifact_count == 1
    assert res.remaining_stages == [ValidationStageId.GPU, ValidationStageId.REPORTING]
    assert res.blocking_reasons == []


def test_checkpoint_corruption_and_write_fence_escape_detected(tmp_path: Path) -> None:
    target_dir, staging_root, _, fence = _setup_dirs(tmp_path)
    run_dir = staging_root / "run_corrupt"
    mgr = CheckpointManager(run_dir=run_dir, write_fence=fence)

    # Cannot escape evidence directory.
    with pytest.raises(PathSafetyError):
        mgr.write_checkpoint(
            run_id="run_corrupt",
            profile_name="colab_cpu_py312",
            current_stage=ValidationStageId.ENVIRONMENT,
            completed_stages=[],
            stage_statuses={},
            artifact_hashes={},
            runtime_identity=_identity(target_dir, gpu_uuid=None),
            filename="../../working_project_from_backup/checkpoint.json",
        )

    ckpt_path, _ = mgr.write_checkpoint(
        run_id="run_corrupt",
        profile_name="colab_cpu_py312",
        current_stage=ValidationStageId.ENVIRONMENT,
        completed_stages=[],
        stage_statuses={},
        artifact_hashes={},
        runtime_identity=_identity(target_dir, gpu_uuid=None),
    )

    # Tamper with checkpoint JSON field -> self-hash fails.
    data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    data["profile_name"] = "tampered_profile"
    ckpt_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CheckpointCorruptionError):
        load_and_verify_checkpoint(ckpt_path)

    # Truncated JSON -> corruption error.
    ckpt_path.write_text("{truncated", encoding="utf-8")
    with pytest.raises(CheckpointCorruptionError):
        load_and_verify_checkpoint(ckpt_path)


def test_resume_blocks_on_gpu_mismatch_target_change_or_corrupt_artifact(
    tmp_path: Path,
) -> None:
    target_dir, staging_root, _, fence = _setup_dirs(tmp_path)
    run_id = "run_mismatch"
    run_dir = staging_root / run_id

    collector = EvidenceCollector(run_id=run_id, run_dir=run_dir, write_fence=fence)
    ev = collector.collect_text(
        stage_id=ValidationStageId.GPU,
        kind=EvidenceKind.JSON_ARTIFACT,
        relative_path="gpu/nvml.json",
        content='{"gpu": "L4"}\n',
        provenance=ProvenanceTag.MEASURED,
    )

    prev_ident = _identity(target_dir, gpu_uuid="GPU-L4-1111")
    mgr = CheckpointManager(run_dir=run_dir, write_fence=fence)
    ckpt_path, _ = mgr.write_checkpoint(
        run_id=run_id,
        profile_name="colab_gpu_py312",
        current_stage=ValidationStageId.INFERENCE,
        completed_stages=[ValidationStageId.ENVIRONMENT, ValidationStageId.GPU],
        stage_statuses={
            ValidationStageId.ENVIRONMENT: ValidationStatus.PASSED,
            ValidationStageId.GPU: ValidationStatus.PASSED,
        },
        artifact_hashes={ev.relative_path: ev.sha256},
        runtime_identity=prev_ident,
    )

    planned = [
        ValidationStageId.ENVIRONMENT,
        ValidationStageId.GPU,
        ValidationStageId.INFERENCE,
    ]

    # 1. GPU UUID mismatch blocks resume (Colab VM reassigned to a different GPU).
    gpu_mismatch = validate_resume(
        checkpoint_path=ckpt_path,
        run_dir=run_dir,
        current_identity=_identity(target_dir, gpu_uuid="GPU-T4-9999"),
        planned_stages=planned,
    )
    assert gpu_mismatch.can_resume is False
    assert any("gpu_identity_mismatch" in r for r in gpu_mismatch.blocking_reasons)

    # 2. Target project digest change + wrong Python version blocks resume.
    env_drift = validate_resume(
        checkpoint_path=ckpt_path,
        run_dir=run_dir,
        current_identity=_identity(
            target_dir,
            digest="c" * 64,
            py_ver="3.11.9",
            gpu_uuid="GPU-L4-1111",
        ),
        planned_stages=planned,
    )
    assert env_drift.can_resume is False
    assert any(
        "target_project_digest_mismatch" in r for r in env_drift.blocking_reasons
    )
    assert any("python_version_incompatible" in r for r in env_drift.blocking_reasons)

    # 3. Corrupted previously completed artifact blocks resume.
    (run_dir / "gpu" / "nvml.json").write_text(
        '{"gpu": "CORRUPTED"}\n', encoding="utf-8"
    )
    corrupt_art = validate_resume(
        checkpoint_path=ckpt_path,
        run_dir=run_dir,
        current_identity=prev_ident,
        planned_stages=planned,
    )
    assert corrupt_art.can_resume is False
    assert any("artifact_hash_mismatch" in r for r in corrupt_art.blocking_reasons)


def test_drive_sync_atomic_transfer_idempotency_and_interruption_handling(
    tmp_path: Path,
) -> None:
    _, staging_root, drive_root, fence = _setup_dirs(tmp_path)
    run_id = "run_sync_001"
    run_dir = staging_root / run_id

    collector = EvidenceCollector(run_id=run_id, run_dir=run_dir, write_fence=fence)
    collector.collect_text(
        stage_id=ValidationStageId.ENVIRONMENT,
        kind=EvidenceKind.LOG_EXCERPT,
        relative_path="env/check.log",
        content="all good\n",
        provenance=ProvenanceTag.MEASURED,
    )
    collector.finalize_manifest()

    syncer = DriveSynchronizer(
        run_id=run_id,
        staging_root=staging_root,
        persistent_root=drive_root,
        write_fence=fence,
    )
    result1 = syncer.sync_run_directory()
    assert result1.verified is True
    assert result1.verified_count == 2
    assert set(result1.synced_files) == {"env/check.log", "manifest.json"}

    # Second sync is idempotent and skips identical files without overwriting.
    result2 = syncer.sync_run_directory()
    assert result2.synced_files == []
    assert set(result2.skipped_identical_files) == {"env/check.log", "manifest.json"}

    # Interrupted transfer (partial corrupted copy) leaves no corrupted destination file.
    interrupted_run_id = "run_sync_interrupted"
    interrupted_dir = staging_root / interrupted_run_id
    c2 = EvidenceCollector(
        run_id=interrupted_run_id, run_dir=interrupted_dir, write_fence=fence
    )
    c2.collect_text(
        stage_id=ValidationStageId.ENVIRONMENT,
        kind=EvidenceKind.LOG_EXCERPT,
        relative_path="env/data.log",
        content="complete payload\n",
        provenance=ProvenanceTag.MEASURED,
    )

    def _corrupting_copy(_src: Path, dst: Path) -> None:
        dst.write_bytes(b"partial")

    bad_syncer = DriveSynchronizer(
        run_id=interrupted_run_id,
        staging_root=staging_root,
        persistent_root=drive_root,
        write_fence=fence,
        copy_fn=_corrupting_copy,
    )
    with pytest.raises(DriveSyncError, match="checksum mismatch"):
        bad_syncer.sync_run_directory()
    assert not (drive_root / interrupted_run_id / "env" / "data.log").exists()

    # Disconnected/unmounted Drive root raises a clear DriveSyncError.
    missing_drive = tmp_path / "unmounted_drive"
    disconnected_fence = WriteFence(allowed_write_roots=[staging_root, missing_drive])
    disconnected_syncer = DriveSynchronizer(
        run_id=run_id,
        staging_root=staging_root,
        persistent_root=missing_drive,
        write_fence=disconnected_fence,
    )
    with pytest.raises(DriveSyncError, match="Drive disconnected"):
        disconnected_syncer.sync_run_directory()
