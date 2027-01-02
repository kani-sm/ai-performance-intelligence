"""Unit tests for Stage 2 EvidenceCollector, SHA-256 manifests, and secret/write-fence safety."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from validation_agent.evidence.collector import (
    DuplicateEvidenceError,
    EvidenceCollector,
    EvidenceIntegrityError,
    ManifestImmutabilityError,
    SecretLeakError,
    compute_sha256_bytes,
    verify_manifest,
)
from validation_agent.orchestrator.contracts import (
    EvidenceKind,
    ProvenanceTag,
    ValidationStageId,
)
from validation_agent.orchestrator.safety import PathSafetyError, WriteFence


def _make_fence(tmp_path: Path) -> tuple[Path, Path, WriteFence]:
    target_dir = tmp_path / "target_project"
    target_dir.mkdir()
    run_dir = tmp_path / "validation_runs" / "run_001"
    run_dir.mkdir(parents=True)
    fence = WriteFence(
        allowed_write_roots=[tmp_path / "validation_runs"],
        forbidden_roots=[target_dir],
    )
    return target_dir, run_dir, fence


def test_evidence_creation_sha256_manifest_generation_and_verification(
    tmp_path: Path,
) -> None:
    _, run_dir, fence = _make_fence(tmp_path)
    collector = EvidenceCollector(run_id="run_001", run_dir=run_dir, write_fence=fence)

    log_content = "Environment check passed: Python 3.12.3\n"
    rec_log = collector.collect_text(
        stage_id=ValidationStageId.ENVIRONMENT,
        kind=EvidenceKind.LOG_EXCERPT,
        relative_path="environment/env.log",
        content=log_content,
        provenance=ProvenanceTag.MEASURED,
        evidence_id="ev-env-log",
    )
    assert rec_log.sha256 == compute_sha256_bytes(log_content.encode("utf-8"))
    assert rec_log.size_bytes == len(log_content.encode("utf-8"))

    rec_json = collector.collect_json(
        stage_id=ValidationStageId.ENVIRONMENT,
        kind=EvidenceKind.ENV_SNAPSHOT,
        relative_path="environment/snapshot.json",
        payload={"python": "3.12.3", "gpu_available": False},
        provenance=ProvenanceTag.MEASURED,
        evidence_id="ev-env-snap",
    )
    assert rec_json.relative_path == "environment/snapshot.json"

    manifest_path, manifest = collector.finalize_manifest()
    assert manifest_path.is_file()
    assert manifest.evidence_count == 2
    assert len(manifest.records) == 2

    verified = verify_manifest(manifest_path, run_dir)
    assert verified.manifest_sha256 == manifest.manifest_sha256
    assert verified.evidence_count == 2


def test_evidence_secret_detection_and_redaction(tmp_path: Path) -> None:
    _, run_dir, fence = _make_fence(tmp_path)
    collector = EvidenceCollector(run_id="run_002", run_dir=run_dir, write_fence=fence)

    # Reject unredacted secret when auto_redact=False.
    with pytest.raises(SecretLeakError):
        collector.collect_text(
            stage_id=ValidationStageId.ENVIRONMENT,
            kind=EvidenceKind.LOG_EXCERPT,
            relative_path="environment/raw_leak.log",
            content="HF_TOKEN=hf_ABCDEFGHIJKLMNOP1234",
            provenance=ProvenanceTag.MEASURED,
            auto_redact=False,
        )
    assert not (run_dir / "environment" / "raw_leak.log").exists()

    # Auto-redact cleans secret before persistence and records matched rules in metadata.
    rec = collector.collect_text(
        stage_id=ValidationStageId.ENVIRONMENT,
        kind=EvidenceKind.LOG_EXCERPT,
        relative_path="environment/redacted.log",
        content="Using Authorization: Bearer supersecret_token_987654",
        provenance=ProvenanceTag.MEASURED,
        auto_redact=True,
    )
    persisted = (run_dir / "environment" / "redacted.log").read_text(encoding="utf-8")
    assert "supersecret_token_987654" not in persisted
    assert "[REDACTED]" in persisted
    assert "bearer_header" in rec.metadata["secrets_redacted_rules"]


def test_duplicate_artifact_and_manifest_immutability_rejected(tmp_path: Path) -> None:
    _, run_dir, fence = _make_fence(tmp_path)
    collector = EvidenceCollector(run_id="run_003", run_dir=run_dir, write_fence=fence)

    collector.collect_text(
        stage_id=ValidationStageId.ENVIRONMENT,
        kind=EvidenceKind.LOG_EXCERPT,
        relative_path="logs/out.log",
        content="first\n",
        provenance=ProvenanceTag.MEASURED,
        evidence_id="ev-dup-1",
    )

    # Duplicate evidence_id rejected.
    with pytest.raises(DuplicateEvidenceError):
        collector.collect_text(
            stage_id=ValidationStageId.ENVIRONMENT,
            kind=EvidenceKind.LOG_EXCERPT,
            relative_path="logs/out2.log",
            content="second\n",
            provenance=ProvenanceTag.MEASURED,
            evidence_id="ev-dup-1",
        )

    # Duplicate path rejected.
    with pytest.raises(DuplicateEvidenceError):
        collector.collect_text(
            stage_id=ValidationStageId.ENVIRONMENT,
            kind=EvidenceKind.LOG_EXCERPT,
            relative_path="logs/out.log",
            content="overwrite\n",
            provenance=ProvenanceTag.MEASURED,
            evidence_id="ev-dup-2",
        )

    collector.finalize_manifest()

    # Re-finalizing or adding post-finalization evidence is forbidden.
    with pytest.raises(ManifestImmutabilityError):
        collector.finalize_manifest()

    with pytest.raises(ManifestImmutabilityError):
        collector.collect_text(
            stage_id=ValidationStageId.ENVIRONMENT,
            kind=EvidenceKind.LOG_EXCERPT,
            relative_path="logs/late.log",
            content="late\n",
            provenance=ProvenanceTag.MEASURED,
        )


def test_manifest_verification_detects_artifact_and_manifest_tampering(
    tmp_path: Path,
) -> None:
    _, run_dir, fence = _make_fence(tmp_path)
    collector = EvidenceCollector(run_id="run_004", run_dir=run_dir, write_fence=fence)
    collector.collect_text(
        stage_id=ValidationStageId.ENVIRONMENT,
        kind=EvidenceKind.LOG_EXCERPT,
        relative_path="logs/run.log",
        content="clean output\n",
        provenance=ProvenanceTag.MEASURED,
    )
    manifest_path, _ = collector.finalize_manifest()

    # Tamper with artifact content -> SHA-256 mismatch.
    (run_dir / "logs" / "run.log").write_text("tampered output!\n", encoding="utf-8")
    with pytest.raises(EvidenceIntegrityError):
        verify_manifest(manifest_path, run_dir)

    # Restore artifact, then tamper with manifest.json -> manifest self-hash mismatch.
    (run_dir / "logs" / "run.log").write_text("clean output\n", encoding="utf-8")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["run_id"] = "tampered_run_id"
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(EvidenceIntegrityError):
        verify_manifest(manifest_path, run_dir)


def test_collector_enforces_write_fence(tmp_path: Path) -> None:
    target_dir, run_dir, fence = _make_fence(tmp_path)

    with pytest.raises(PathSafetyError):
        EvidenceCollector(run_id="run_bad", run_dir=target_dir, write_fence=fence)

    collector = EvidenceCollector(run_id="run_005", run_dir=run_dir, write_fence=fence)
    with pytest.raises(PathSafetyError):
        collector.collect_text(
            stage_id=ValidationStageId.ENVIRONMENT,
            kind=EvidenceKind.LOG_EXCERPT,
            relative_path="../../target_project/escape.log",
            content="nope",
            provenance=ProvenanceTag.MEASURED,
        )
