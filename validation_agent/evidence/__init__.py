"""Evidence package: integrity, collector, Drive sync, and checkpointing."""

from __future__ import annotations

from validation_agent.evidence.checkpoint import (
    GPU_DEPENDENT_STAGES,
    CheckpointCorruptionError,
    CheckpointError,
    CheckpointManager,
    CheckpointRecord,
    ResumeValidationResult,
    RuntimeIdentity,
    load_and_verify_checkpoint,
    validate_resume,
)
from validation_agent.evidence.collector import (
    DuplicateEvidenceError,
    EvidenceCollector,
    EvidenceError,
    EvidenceIntegrityError,
    EvidenceManifest,
    ManifestImmutabilityError,
    SecretLeakError,
    compute_sha256_bytes,
    compute_sha256_file,
    verify_manifest,
)
from validation_agent.evidence.integrity import (
    DEFAULT_INTEGRITY_IGNORE_DIRS,
    DirectorySnapshot,
    FileHashEntry,
    capture_directory_snapshot,
    compare_directory_snapshots,
)
from validation_agent.evidence.sync import (
    DriveSyncError,
    DriveSynchronizer,
    SyncResult,
    generate_run_id,
)

__all__ = [
    "DEFAULT_INTEGRITY_IGNORE_DIRS",
    "GPU_DEPENDENT_STAGES",
    "CheckpointCorruptionError",
    "CheckpointError",
    "CheckpointManager",
    "CheckpointRecord",
    "DirectorySnapshot",
    "DriveSyncError",
    "DriveSynchronizer",
    "DuplicateEvidenceError",
    "EvidenceCollector",
    "EvidenceError",
    "EvidenceIntegrityError",
    "EvidenceManifest",
    "FileHashEntry",
    "ManifestImmutabilityError",
    "ResumeValidationResult",
    "RuntimeIdentity",
    "SecretLeakError",
    "SyncResult",
    "capture_directory_snapshot",
    "compare_directory_snapshots",
    "compute_sha256_bytes",
    "compute_sha256_file",
    "generate_run_id",
    "load_and_verify_checkpoint",
    "validate_resume",
    "verify_manifest",
]
