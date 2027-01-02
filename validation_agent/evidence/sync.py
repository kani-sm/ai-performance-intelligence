"""Local staging and atomic Google Drive evidence synchronization."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from validation_agent.evidence.collector import compute_sha256_file
from validation_agent.orchestrator.contracts import ProvenanceTag
from validation_agent.orchestrator.safety import WriteFence, validate_safe_relative_path


class DriveSyncError(RuntimeError):
    """Raised on Drive disconnection, interrupted transfer, or post-sync hash mismatch."""


def generate_run_id(prefix: str = "aipi_val") -> str:
    """Generate a unique, filesystem-safe UTC run identifier."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{stamp}_{uuid4().hex[:8]}"


class SyncResult(BaseModel):
    """Structured result of an atomic staging-to-Drive synchronization."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    source_dir: str = Field(min_length=1)
    destination_dir: str = Field(min_length=1)
    synced_files: list[str] = Field(default_factory=list)
    skipped_identical_files: list[str] = Field(default_factory=list)
    verified_count: int = Field(ge=0)
    verified: bool
    synced_at: datetime
    provenance: ProvenanceTag = ProvenanceTag.MEASURED


def _default_copy_file(src: Path, dst: Path) -> None:
    with src.open("rb") as in_fh, dst.open("wb") as out_fh:
        shutil.copyfileobj(in_fh, out_fh, length=65_536)
        out_fh.flush()
        os.fsync(out_fh.fileno())


class DriveSynchronizer:
    """Atomically syncs staged evidence to persistent Google Drive storage with SHA-256 checks."""

    def __init__(
        self,
        *,
        run_id: str,
        staging_root: Path,
        persistent_root: Path,
        write_fence: WriteFence,
        copy_fn: Callable[[Path, Path], None] | None = None,
    ) -> None:
        self.run_id = run_id
        self.write_fence = write_fence
        self.staging_root = write_fence.resolve_writable_path(staging_root)
        self.persistent_root = write_fence.resolve_writable_path(persistent_root)
        self.staging_run_dir = write_fence.resolve_writable_child(
            self.staging_root, run_id
        )
        self.persistent_run_dir = write_fence.resolve_writable_child(
            self.persistent_root, run_id
        )
        self._copy_fn = copy_fn or _default_copy_file

    def ensure_persistent_storage_available(self) -> None:
        """Verify the persistent Drive root is mounted and accessible."""
        if not self.persistent_root.exists() or not self.persistent_root.is_dir():
            raise DriveSyncError(
                f"Persistent evidence root is unavailable (Drive disconnected or unmounted): "
                f"{self.persistent_root}"
            )
        if not os.access(self.persistent_root, os.W_OK):
            raise DriveSyncError(
                f"Persistent evidence root is not writable: {self.persistent_root}"
            )

    def sync_run_directory(
        self,
        *,
        allow_overwrite_relative_paths: frozenset[str] = frozenset({"checkpoint.json"}),
    ) -> SyncResult:
        """Atomically copy and SHA-256-verify all staged files into persistent storage."""
        self.ensure_persistent_storage_available()
        if not self.staging_run_dir.is_dir():
            raise DriveSyncError(
                f"Staging run directory does not exist: {self.staging_run_dir}"
            )

        self.persistent_run_dir.mkdir(parents=True, exist_ok=True)

        source_files: list[tuple[str, Path]] = []
        for current_root, dirnames, filenames in self.staging_run_dir.walk():
            dirnames[:] = sorted(dirnames)
            for filename in sorted(filenames):
                if ".tmp." in filename:
                    continue
                src_path = current_root / filename
                if src_path.is_symlink() or not src_path.is_file():
                    continue
                rel_posix = src_path.relative_to(self.staging_run_dir).as_posix()
                source_files.append((rel_posix, src_path))

        synced: list[str] = []
        skipped_identical: list[str] = []
        expected_hashes: dict[str, tuple[str, int]] = {}

        for rel_posix, src_path in source_files:
            safe_rel = validate_safe_relative_path(rel_posix)
            dst_path = self.write_fence.resolve_writable_child(
                self.persistent_run_dir, safe_rel
            )
            src_sha, src_size = compute_sha256_file(src_path)
            expected_hashes[rel_posix] = (src_sha, src_size)

            if dst_path.exists():
                dst_sha, dst_size = compute_sha256_file(dst_path)
                if dst_sha == src_sha and dst_size == src_size:
                    skipped_identical.append(rel_posix)
                    continue
                if rel_posix not in allow_overwrite_relative_paths:
                    raise DriveSyncError(
                        f"Refusing to overwrite existing evidence artifact {rel_posix!r} "
                        f"with differing content (existing={dst_sha[:12]}, new={src_sha[:12]})."
                    )

            dst_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_name = f".{dst_path.name}.tmp.{uuid4().hex[:12]}"
            tmp_path = self.write_fence.resolve_writable_path(
                dst_path.parent / tmp_name
            )
            try:
                self._copy_fn(src_path, tmp_path)
                if not tmp_path.is_file():
                    raise DriveSyncError(
                        f"Synchronization interrupted: temporary file missing for {rel_posix!r}."
                    )
                tmp_sha, tmp_size = compute_sha256_file(tmp_path)
                if tmp_sha != src_sha or tmp_size != src_size:
                    raise DriveSyncError(
                        f"Post-transfer checksum mismatch for {rel_posix!r}: "
                        f"expected ({src_sha}, {src_size}), got ({tmp_sha}, {tmp_size})."
                    )
                os.replace(tmp_path, dst_path)
                synced.append(rel_posix)
            except Exception as exc:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                if isinstance(exc, DriveSyncError):
                    raise
                raise DriveSyncError(
                    f"Synchronization failed for {rel_posix!r}: {exc}"
                ) from exc

        # Independent post-sync verification pass over all expected artifacts.
        verified_count = 0
        for rel_posix, (expected_sha, expected_size) in expected_hashes.items():
            dst_path = self.write_fence.resolve_writable_child(
                self.persistent_run_dir, validate_safe_relative_path(rel_posix)
            )
            if not dst_path.is_file():
                raise DriveSyncError(
                    f"Post-sync verification failed: {rel_posix!r} missing at {dst_path}."
                )
            actual_sha, actual_size = compute_sha256_file(dst_path)
            if actual_sha != expected_sha or actual_size != expected_size:
                raise DriveSyncError(
                    f"Post-sync verification failed for {rel_posix!r}: "
                    f"expected ({expected_sha}, {expected_size}), got ({actual_sha}, {actual_size})."
                )
            verified_count += 1

        return SyncResult(
            run_id=self.run_id,
            source_dir=self.staging_run_dir.as_posix(),
            destination_dir=self.persistent_run_dir.as_posix(),
            synced_files=synced,
            skipped_identical_files=skipped_identical,
            verified_count=verified_count,
            verified=True,
            synced_at=datetime.now(UTC),
            provenance=ProvenanceTag.MEASURED,
        )
