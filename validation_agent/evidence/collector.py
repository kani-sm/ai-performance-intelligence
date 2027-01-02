"""Secret-scanned, SHA-256-verified evidence collector and immutable manifest manager."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from validation_agent.orchestrator.contracts import (
    SCHEMA_VERSION,
    EvidenceKind,
    EvidenceRecord,
    ProvenanceTag,
    ValidationStageId,
)
from validation_agent.orchestrator.safety import (
    WriteFence,
    redact_secrets,
    scan_for_secrets,
    validate_safe_relative_path,
)

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class EvidenceError(ValueError):
    """Base error raised for evidence collection or manifest validation failures."""


class SecretLeakError(EvidenceError):
    """Raised when unredacted secrets are detected in an evidence artifact or manifest."""


class DuplicateEvidenceError(EvidenceError):
    """Raised when attempting to overwrite an existing evidence ID or artifact path."""


class ManifestImmutabilityError(EvidenceError):
    """Raised when attempting to mutate or overwrite an already-finalized manifest."""


class EvidenceIntegrityError(EvidenceError):
    """Raised when manifest verification detects missing, tampered, or corrupted evidence."""


class EvidenceManifest(BaseModel):
    """Immutable SHA-256 manifest indexing all artifacts collected in a validation run."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION)
    run_id: str = Field(min_length=1, max_length=128)
    created_at: datetime
    evidence_count: int = Field(ge=0)
    records: list[EvidenceRecord] = Field(default_factory=list)
    manifest_sha256: str = Field(min_length=64, max_length=64)

    @field_validator("manifest_sha256")
    @classmethod
    def _check_manifest_sha256(cls, value: str) -> str:
        clean = value.strip().lower()
        if not _SHA256_RE.match(clean):
            raise ValueError(
                "manifest_sha256 must be a 64-character hex SHA-256 digest."
            )
        return clean


def compute_sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest for ``data``."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: Path, chunk_size: int = 65_536) -> tuple[str, int]:
    """Return ``(sha256_hex, size_bytes)`` for ``path``."""
    digest = hashlib.sha256()
    size_bytes = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            size_bytes += len(chunk)
    return digest.hexdigest(), size_bytes


def _canonical_manifest_payload(
    *,
    schema_version: str,
    run_id: str,
    created_at: datetime,
    records: list[EvidenceRecord],
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "run_id": run_id,
        "created_at": created_at.isoformat(),
        "evidence_count": len(records),
        "records": [rec.model_dump(mode="json") for rec in records],
    }


def _compute_manifest_digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return compute_sha256_bytes(canonical)


def _atomic_write_bytes(
    dest_path: Path, content: bytes, write_fence: WriteFence
) -> Path:
    resolved_dest = write_fence.resolve_writable_path(dest_path)
    resolved_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{resolved_dest.name}.tmp.{uuid4().hex[:12]}"
    tmp_path = write_fence.resolve_writable_path(resolved_dest.parent / tmp_name)
    try:
        with tmp_path.open("wb") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, resolved_dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return resolved_dest


class EvidenceCollector:
    """Collects immutable, secret-redacted evidence artifacts inside a fenced run directory."""

    def __init__(
        self,
        *,
        run_id: str,
        run_dir: Path,
        write_fence: WriteFence,
    ) -> None:
        if not _RUN_ID_RE.match(run_id):
            raise EvidenceError(
                f"Invalid run_id {run_id!r}; use alphanumeric, '.', '_', '-'."
            )
        self.run_id = run_id
        self.write_fence = write_fence
        self.run_dir = write_fence.resolve_writable_path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._records: list[EvidenceRecord] = []
        self._records_by_id: dict[str, EvidenceRecord] = {}
        self._recorded_paths: set[str] = set()
        self._manifest_finalized = False

    @property
    def records(self) -> list[EvidenceRecord]:
        """Return a copy of all collected evidence records."""
        return list(self._records)

    def _prepare_clean_text(
        self, text: str, *, auto_redact: bool
    ) -> tuple[str, list[str]]:
        if not auto_redact:
            leaked = scan_for_secrets(text)
            if leaked:
                raise SecretLeakError(
                    "Refusing to persist evidence containing unredacted secrets "
                    f"(matched rules: {leaked})."
                )
            return text, []

        redacted_text, matched_rules = redact_secrets(text)
        remaining = scan_for_secrets(redacted_text)
        if remaining:
            raise SecretLeakError(
                "Unredacted secrets remained after redaction "
                f"(matched rules: {remaining}); persistence aborted."
            )
        return redacted_text, matched_rules

    def collect_text(
        self,
        *,
        stage_id: ValidationStageId,
        kind: EvidenceKind,
        relative_path: str,
        content: str,
        provenance: ProvenanceTag,
        evidence_id: str | None = None,
        auto_redact: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> EvidenceRecord:
        """Secret-scan, optionally redact, hash, and persist a UTF-8 text artifact."""
        if self._manifest_finalized:
            raise ManifestImmutabilityError(
                "Cannot collect new evidence after manifest.json has been finalized."
            )

        safe_rel = validate_safe_relative_path(relative_path)
        rel_posix = safe_rel.as_posix()
        ev_id = evidence_id or f"{stage_id.value}-{uuid4().hex[:10]}"

        if ev_id in self._records_by_id:
            raise DuplicateEvidenceError(
                f"Duplicate evidence_id {ev_id!r} is forbidden."
            )
        if rel_posix in self._recorded_paths:
            raise DuplicateEvidenceError(
                f"Evidence artifact {rel_posix!r} was already recorded in this run."
            )

        dest_path = self.write_fence.resolve_writable_child(self.run_dir, safe_rel)
        if dest_path.exists():
            raise DuplicateEvidenceError(
                f"Refusing to overwrite existing evidence file on disk: {dest_path}"
            )

        clean_text, redacted_rules = self._prepare_clean_text(
            content, auto_redact=auto_redact
        )
        encoded = clean_text.encode("utf-8")
        _atomic_write_bytes(dest_path, encoded, self.write_fence)

        sha256_hex = compute_sha256_bytes(encoded)
        merged_meta = dict(metadata or {})
        if redacted_rules:
            merged_meta["secrets_redacted_rules"] = redacted_rules

        record = EvidenceRecord(
            evidence_id=ev_id,
            stage_id=stage_id,
            kind=kind,
            relative_path=rel_posix,
            sha256=sha256_hex,
            size_bytes=len(encoded),
            provenance=provenance,
            captured_at=datetime.now(UTC),
            redaction_applied=auto_redact,
            secret_scan_passed=True,
            metadata=merged_meta,
        )
        self._records.append(record)
        self._records_by_id[ev_id] = record
        self._recorded_paths.add(rel_posix)
        return record

    def collect_json(
        self,
        *,
        stage_id: ValidationStageId,
        kind: EvidenceKind,
        relative_path: str,
        payload: Any,
        provenance: ProvenanceTag,
        evidence_id: str | None = None,
        auto_redact: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> EvidenceRecord:
        """Serialize JSON deterministically, secret-scan/redact, and persist as evidence."""
        rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        return self.collect_text(
            stage_id=stage_id,
            kind=kind,
            relative_path=relative_path,
            content=rendered,
            provenance=provenance,
            evidence_id=evidence_id,
            auto_redact=auto_redact,
            metadata=metadata,
        )

    def collect_existing_file(
        self,
        *,
        source_path: Path,
        stage_id: ValidationStageId,
        kind: EvidenceKind,
        relative_path: str,
        provenance: ProvenanceTag,
        evidence_id: str | None = None,
        auto_redact: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> EvidenceRecord:
        """Read a UTF-8 file from ``source_path`` and persist a vetted copy into the run."""
        if not source_path.is_file():
            raise EvidenceError(f"Source evidence file does not exist: {source_path}")
        raw_text = source_path.read_text(encoding="utf-8")
        return self.collect_text(
            stage_id=stage_id,
            kind=kind,
            relative_path=relative_path,
            content=raw_text,
            provenance=provenance,
            evidence_id=evidence_id,
            auto_redact=auto_redact,
            metadata=metadata,
        )

    def finalize_manifest(
        self,
        *,
        manifest_filename: str = "manifest.json",
    ) -> tuple[Path, EvidenceManifest]:
        """Write an immutable SHA-256 ``manifest.json`` covering all collected records."""
        manifest_path = self.write_fence.resolve_writable_child(
            self.run_dir, manifest_filename
        )
        if self._manifest_finalized or manifest_path.exists():
            raise ManifestImmutabilityError(
                f"Manifest {manifest_path} already exists; refusing to overwrite immutable manifest."
            )

        created_at = datetime.now(UTC)
        payload = _canonical_manifest_payload(
            schema_version=SCHEMA_VERSION,
            run_id=self.run_id,
            created_at=created_at,
            records=self._records,
        )
        manifest_digest = _compute_manifest_digest(payload)
        manifest = EvidenceManifest(
            schema_version=SCHEMA_VERSION,
            run_id=self.run_id,
            created_at=created_at,
            evidence_count=len(self._records),
            records=list(self._records),
            manifest_sha256=manifest_digest,
        )
        rendered = (
            json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True)
            + "\n"
        )
        leaked = scan_for_secrets(rendered)
        if leaked:
            raise SecretLeakError(
                f"Refusing to persist manifest.json containing secrets (rules: {leaked})."
            )

        _atomic_write_bytes(manifest_path, rendered.encode("utf-8"), self.write_fence)
        self._manifest_finalized = True
        return manifest_path, manifest


def verify_manifest(manifest_path: Path, run_dir: Path) -> EvidenceManifest:
    """Verify manifest self-hash, every artifact's SHA-256/size, and secret cleanliness."""
    resolved_manifest = Path(manifest_path).resolve(strict=False)
    resolved_run_dir = Path(run_dir).resolve(strict=False)
    if not resolved_manifest.is_file():
        raise EvidenceIntegrityError(f"Manifest file not found: {resolved_manifest}")

    raw_text = resolved_manifest.read_text(encoding="utf-8")
    leaked_manifest = scan_for_secrets(raw_text)
    if leaked_manifest:
        raise SecretLeakError(
            f"Manifest {resolved_manifest} contains unredacted secrets (rules: {leaked_manifest})."
        )

    try:
        data = json.loads(raw_text)
        manifest = EvidenceManifest.model_validate(data)
    except Exception as exc:
        raise EvidenceIntegrityError(f"Manifest schema/JSON invalid: {exc}") from exc

    if manifest.evidence_count != len(manifest.records):
        raise EvidenceIntegrityError(
            f"Manifest evidence_count ({manifest.evidence_count}) != records length "
            f"({len(manifest.records)})."
        )

    expected_payload = _canonical_manifest_payload(
        schema_version=manifest.schema_version,
        run_id=manifest.run_id,
        created_at=manifest.created_at,
        records=manifest.records,
    )
    computed_digest = _compute_manifest_digest(expected_payload)
    if computed_digest != manifest.manifest_sha256:
        raise EvidenceIntegrityError(
            "Manifest self-integrity check failed (manifest.json was modified or corrupted): "
            f"expected {manifest.manifest_sha256}, computed {computed_digest}."
        )

    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for rec in manifest.records:
        if rec.evidence_id in seen_ids:
            raise EvidenceIntegrityError(
                f"Duplicate evidence_id in manifest: {rec.evidence_id}"
            )
        if rec.relative_path in seen_paths:
            raise EvidenceIntegrityError(
                f"Duplicate relative_path in manifest: {rec.relative_path}"
            )
        seen_ids.add(rec.evidence_id)
        seen_paths.add(rec.relative_path)

        safe_rel = validate_safe_relative_path(rec.relative_path)
        artifact_path = (resolved_run_dir / safe_rel).resolve(strict=False)
        try:
            artifact_path.relative_to(resolved_run_dir)
        except ValueError as exc:
            raise EvidenceIntegrityError(
                f"Artifact path escapes run directory: {rec.relative_path}"
            ) from exc

        if not artifact_path.is_file():
            raise EvidenceIntegrityError(
                f"Manifest artifact missing on disk: {rec.relative_path}"
            )

        actual_sha, actual_size = compute_sha256_file(artifact_path)
        if actual_size != rec.size_bytes:
            raise EvidenceIntegrityError(
                f"Byte size mismatch for {rec.relative_path}: expected {rec.size_bytes}, "
                f"got {actual_size}."
            )
        if actual_sha != rec.sha256:
            raise EvidenceIntegrityError(
                f"SHA-256 mismatch for {rec.relative_path}: expected {rec.sha256}, "
                f"got {actual_sha}."
            )

        try:
            text_content = artifact_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text_content = ""
        if text_content:
            leaked = scan_for_secrets(text_content)
            if leaked:
                raise SecretLeakError(
                    f"Artifact {rec.relative_path} contains unredacted secrets (rules: {leaked})."
                )

    return manifest
