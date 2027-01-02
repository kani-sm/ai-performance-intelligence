"""Unit tests for Stage 1 target-project SHA-256 integrity verification."""

from __future__ import annotations

from pathlib import Path

import pytest

from validation_agent.evidence.integrity import (
    capture_directory_snapshot,
    compare_directory_snapshots,
)
from validation_agent.orchestrator.safety import PathSafetyError


def _seed_project(root: Path) -> None:
    (root / "backend" / "app").mkdir(parents=True)
    (root / "backend" / "app" / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (root / "backend" / "ai_perf_intel.db").write_bytes(b"sqlite-header-fixture")
    (root / "AGENTS.md").write_text("# Rules\n", encoding="utf-8")


def test_integrity_snapshot_detects_unchanged_directory(tmp_path: Path) -> None:
    target = tmp_path / "working_project"
    target.mkdir()
    _seed_project(target)

    before = capture_directory_snapshot(target)
    after = capture_directory_snapshot(target)
    summary = compare_directory_snapshots(before, after)

    assert before.file_count == 3
    assert summary.unchanged is True
    assert summary.pre_run_digest == summary.post_run_digest
    assert summary.modified_files == []
    assert summary.added_files == []
    assert summary.removed_files == []


def test_integrity_snapshot_detects_modified_added_and_removed_files(
    tmp_path: Path,
) -> None:
    target = tmp_path / "working_project"
    target.mkdir()
    _seed_project(target)

    before = capture_directory_snapshot(target)

    # Simulate unauthorized mutations in the isolated temp copy.
    (target / "backend" / "ai_perf_intel.db").write_bytes(b"sqlite-mutated-bytes!")
    (target / "unexpected.txt").write_text("new file\n", encoding="utf-8")
    (target / "AGENTS.md").unlink()

    after = capture_directory_snapshot(target)
    summary = compare_directory_snapshots(before, after)

    assert summary.unchanged is False
    assert summary.pre_run_digest != summary.post_run_digest
    assert summary.modified_files == ["backend/ai_perf_intel.db"]
    assert summary.added_files == ["unexpected.txt"]
    assert summary.removed_files == ["AGENTS.md"]


def test_integrity_snapshot_rejects_missing_or_file_root(tmp_path: Path) -> None:
    with pytest.raises(PathSafetyError):
        capture_directory_snapshot(tmp_path / "missing_dir")

    file_root = tmp_path / "not_a_dir.txt"
    file_root.write_text("hello", encoding="utf-8")
    with pytest.raises(PathSafetyError):
        capture_directory_snapshot(file_root)


def test_integrity_snapshot_records_skipped_symlinks_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "working_project_links"
    target.mkdir()
    _seed_project(target)
    simulated_link = target / "linked_trace.json"
    simulated_link.write_text("{}", encoding="utf-8")

    real_is_symlink = Path.is_symlink

    def _fake_is_symlink(self: Path) -> bool:
        if self.name == "linked_trace.json":
            return True
        return real_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)

    before = capture_directory_snapshot(target)
    after = capture_directory_snapshot(target)
    summary = compare_directory_snapshots(before, after)

    assert "linked_trace.json" in before.skipped_symlinks
    assert "linked_trace.json" not in before.files
    assert summary.skipped_symlinks == ["linked_trace.json"]
    assert summary.unchanged is True
