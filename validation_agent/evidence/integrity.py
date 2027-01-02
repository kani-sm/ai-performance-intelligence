"""Target-project file integrity verification using deterministic SHA-256 digests."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from validation_agent.orchestrator.contracts import TargetIntegritySummary
from validation_agent.orchestrator.safety import PathSafetyError

DEFAULT_INTEGRITY_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
    }
)


class FileHashEntry(BaseModel):
    """Per-file SHA-256 digest and byte size."""

    model_config = ConfigDict(extra="forbid")

    relative_path: str = Field(min_length=1)
    sha256: str = Field(min_length=64, max_length=64)
    size_bytes: int = Field(ge=0)


class DirectorySnapshot(BaseModel):
    """Deterministic SHA-256 snapshot of a target project directory."""

    model_config = ConfigDict(extra="forbid")

    root_path: str = Field(min_length=1)
    captured_at: datetime
    digest_algorithm: str = Field(default="sha256", pattern="^sha256$")
    file_count: int = Field(ge=0)
    aggregate_sha256: str = Field(min_length=64, max_length=64)
    files: dict[str, FileHashEntry] = Field(default_factory=dict)
    skipped_symlinks: list[str] = Field(default_factory=list)


def _sha256_file(path: Path, chunk_size: int = 65_536) -> tuple[str, int]:
    digest = hashlib.sha256()
    total_bytes = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            total_bytes += len(chunk)
    return digest.hexdigest(), total_bytes


def capture_directory_snapshot(
    root: Path,
    *,
    ignore_dirs: frozenset[str] = DEFAULT_INTEGRITY_IGNORE_DIRS,
) -> DirectorySnapshot:
    """Walk ``root`` deterministically and compute per-file and aggregate SHA-256 hashes."""
    resolved_root = Path(root).resolve(strict=False)
    if not resolved_root.exists() or not resolved_root.is_dir():
        raise PathSafetyError(
            f"Integrity snapshot root does not exist or is not a directory: {root}"
        )

    entries: dict[str, FileHashEntry] = {}
    skipped_symlinks: list[str] = []
    for current_root, dirnames, filenames in resolved_root.walk():
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            if dirname in ignore_dirs:
                continue
            dir_path = current_root / dirname
            if dir_path.is_symlink():
                skipped_symlinks.append(dir_path.relative_to(resolved_root).as_posix())
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            file_path = current_root / filename
            if file_path.is_symlink():
                skipped_symlinks.append(file_path.relative_to(resolved_root).as_posix())
                continue
            if not file_path.is_file():
                continue
            rel_posix = file_path.relative_to(resolved_root).as_posix()
            file_sha, size_bytes = _sha256_file(file_path)
            entries[rel_posix] = FileHashEntry(
                relative_path=rel_posix,
                sha256=file_sha,
                size_bytes=size_bytes,
            )

    agg = hashlib.sha256()
    for rel_path in sorted(entries):
        entry = entries[rel_path]
        agg.update(f"{rel_path}\0{entry.size_bytes}\0{entry.sha256}\n".encode())

    return DirectorySnapshot(
        root_path=resolved_root.as_posix(),
        captured_at=datetime.now(UTC),
        file_count=len(entries),
        aggregate_sha256=agg.hexdigest(),
        files=entries,
        skipped_symlinks=sorted(set(skipped_symlinks)),
    )


def compare_directory_snapshots(
    before: DirectorySnapshot,
    after: DirectorySnapshot,
) -> TargetIntegritySummary:
    """Compare pre-run and post-run directory snapshots and report any mutations."""
    before_keys = set(before.files)
    after_keys = set(after.files)

    added = sorted(after_keys - before_keys)
    removed = sorted(before_keys - after_keys)
    modified = sorted(
        key
        for key in (before_keys & after_keys)
        if before.files[key].sha256 != after.files[key].sha256
        or before.files[key].size_bytes != after.files[key].size_bytes
    )
    unchanged = (
        not added
        and not removed
        and not modified
        and before.aggregate_sha256 == after.aggregate_sha256
    )

    combined_symlinks = sorted(
        set(before.skipped_symlinks) | set(after.skipped_symlinks)
    )
    return TargetIntegritySummary(
        target_root=before.root_path,
        digest_algorithm="sha256",
        files_checked=len(before_keys | after_keys),
        pre_run_digest=before.aggregate_sha256,
        post_run_digest=after.aggregate_sha256,
        unchanged=unchanged,
        modified_files=modified,
        added_files=added,
        removed_files=removed,
        skipped_symlinks=combined_symlinks,
    )
