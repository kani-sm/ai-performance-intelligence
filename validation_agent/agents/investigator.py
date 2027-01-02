"""Read-only failure investigation agent grounded in verified validation evidence.

Follows AGENTS.md and Stage 6 safety rules:
- Strictly read-only: never edits code, tests, configs, dependencies, or databases.
- Never executes repair commands, restarts services, or runs benchmarks.
- Verifies evidence integrity and snapshot freshness before drawing conclusions.
- Clearly distinguishes CONFIRMED causes from LIKELY, POSSIBLE, and UNRESOLVED findings.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from validation_agent.evidence.collector import (
    SecretLeakError,
    compute_sha256_bytes,
    compute_sha256_file,
)
from validation_agent.orchestrator.contracts import (
    EvidenceRecord,
    RecommendationItem,
    RecommendationSeverity,
    StageResult,
    ValidationStageId,
    ValidationStatus,
)
from validation_agent.orchestrator.safety import (
    WriteFence,
    redact_secrets,
    scan_for_secrets,
    validate_safe_relative_path,
)


class FailureCategory(StrEnum):
    """Canonical failure categories investigated by FailureInvestigator."""

    PYTHON_VERSION_MISMATCH = "python_version_mismatch"
    MISSING_DEPENDENCIES = "missing_dependencies"
    INVALID_ENV_CONFIG = "invalid_env_config"
    DRIVE_MOUNT_OR_FS_FAILURE = "drive_mount_or_fs_failure"
    TARGET_PATH_OR_MARKER_MISMATCH = "target_path_or_marker_mismatch"
    SQLITE_DB_UNAVAILABLE_OR_UNREADABLE = "sqlite_db_unavailable_or_unreadable"
    BACKEND_TEST_FAILURE = "backend_test_failure"
    GPU_HARDWARE_UNAVAILABLE = "gpu_hardware_unavailable"
    DRIVER_OR_CUDA_INCOMPATIBILITY = "driver_or_cuda_incompatibility"
    NVML_TELEMETRY_UNAVAILABLE = "nvml_telemetry_unavailable"
    PYTORCH_CUDA_UNAVAILABLE = "pytorch_cuda_unavailable"
    GPU_PROFILER_PERMISSION_ERROR = "gpu_profiler_permission_error"
    VLLM_SERVICE_UNAVAILABLE_OR_UNHEALTHY = "vllm_service_unavailable_or_unhealthy"
    COLOCATION_UNVERIFIED = "colocation_unverified"
    PERFORMANCE_EVIDENCE_INVALID_OR_MISSING = "performance_evidence_invalid_or_missing"
    PROFILER_ARTIFACT_INVALID = "profiler_artifact_invalid"
    CHECKPOINT_CORRUPTION_OR_STALE = "checkpoint_corruption_or_stale"
    EVIDENCE_SYNC_OR_CHECKSUM_FAILURE = "evidence_sync_or_checksum_failure"
    SUBPROCESS_ERROR_OR_TIMEOUT = "subprocess_error_or_timeout"
    UNRESOLVED = "unresolved"


class FindingConfidence(StrEnum):
    """Explicit epistemic status distinguishing confirmed causes from hypotheses."""

    CONFIRMED = "CONFIRMED"
    LIKELY = "LIKELY"
    POSSIBLE = "POSSIBLE"
    UNRESOLVED = "UNRESOLVED"


class InvestigationFinding(BaseModel):
    """Single evidence-backed diagnostic finding."""

    model_config = ConfigDict(extra="forbid")

    finding_id: str = Field(min_length=1, max_length=128)
    category: FailureCategory
    severity: RecommendationSeverity
    status: FindingConfidence
    evidence_ids: list[str] = Field(default_factory=list)
    observed_facts: list[str] = Field(min_length=1)
    reasoning: str = Field(min_length=1)
    recommended_next_action: str = Field(min_length=1)
    requires_user_intervention: bool = True


class InvestigationResult(BaseModel):
    """Structured output of a read-only failure investigation."""

    model_config = ConfigDict(extra="forbid")

    investigation_run_id: str = Field(min_length=1, max_length=128)
    original_run_id: str = Field(min_length=1, max_length=128)
    stage_id: ValidationStageId
    original_stage_status: ValidationStatus
    project_snapshot_digest: str = Field(min_length=1)
    environment_identity: dict[str, Any] = Field(default_factory=dict)
    findings: list[InvestigationFinding] = Field(default_factory=list)
    evidence_checksums: dict[str, str] = Field(default_factory=dict)
    evidence_verified: bool = True
    probes_executed: int = Field(ge=0, default=0)
    repair_actions_executed: bool = False
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime

    def to_recommendations(self) -> list[RecommendationItem]:
        """Convert findings with evidence references into Stage 1 RecommendationItems."""
        items: list[RecommendationItem] = []
        for idx, finding in enumerate(self.findings, start=1):
            ev_ids = finding.evidence_ids or [f"stage:{self.stage_id.value}"]
            items.append(
                RecommendationItem(
                    recommendation_id=f"{self.investigation_run_id}-rec-{idx}",
                    stage_id=self.stage_id,
                    severity=finding.severity,
                    title=f"[{finding.status.value}] {finding.category.value}",
                    rationale=finding.reasoning,
                    evidence_ids=ev_ids,
                    suggested_action=finding.recommended_next_action,
                    requires_human_approval=finding.requires_user_intervention,
                )
            )
        return items


ReadOnlyProbeFn = Callable[[str], dict[str, Any]]

_PATTERN_RULES: tuple[
    tuple[
        str,
        FailureCategory,
        RecommendationSeverity,
        FindingConfidence,
        str,
        bool,
    ],
    ...,
] = (
    (
        "python 3.12 is mandatory",
        FailureCategory.PYTHON_VERSION_MISMATCH,
        RecommendationSeverity.CRITICAL,
        FindingConfidence.CONFIRMED,
        "Switch or provision a Python 3.12 runtime before re-running preflight.",
        True,
    ),
    (
        "google drive mount root not found",
        FailureCategory.DRIVE_MOUNT_OR_FS_FAILURE,
        RecommendationSeverity.CRITICAL,
        FindingConfidence.CONFIRMED,
        "Mount Google Drive at /content/drive/MyDrive in Colab and verify permissions.",
        True,
    ),
    (
        "missing required core backend packages",
        FailureCategory.MISSING_DEPENDENCIES,
        RecommendationSeverity.ERROR,
        FindingConfidence.CONFIRMED,
        "Inspect backend/pyproject.toml and approve installing missing packages into a dedicated Python 3.12 venv.",
        True,
    ),
    (
        "missing gpu profile packages",
        FailureCategory.MISSING_DEPENDENCIES,
        RecommendationSeverity.ERROR,
        FindingConfidence.CONFIRMED,
        "Inspect deployment/gpu/requirements-gpu.txt and approve GPU dependency installation.",
        True,
    ),
    (
        "missing required aipi markers",
        FailureCategory.TARGET_PATH_OR_MARKER_MISMATCH,
        RecommendationSeverity.CRITICAL,
        FindingConfidence.CONFIRMED,
        "Verify the canonical Drive working copy path contains AGENTS.md, backend/pyproject.toml, and scripts/.",
        True,
    ),
    (
        "read-only db schema readiness check failed",
        FailureCategory.SQLITE_DB_UNAVAILABLE_OR_UNREADABLE,
        RecommendationSeverity.ERROR,
        FindingConfidence.CONFIRMED,
        "Inspect backend/ai_perf_intel.db read-only with alembic current; do not auto-migrate persistent DB without approval.",
        True,
    ),
    (
        "sqlite_readonly_error",
        FailureCategory.SQLITE_DB_UNAVAILABLE_OR_UNREADABLE,
        RecommendationSeverity.ERROR,
        FindingConfidence.CONFIRMED,
        "Verify SQLite file permissions and integrity on Google Drive without mutating the file.",
        True,
    ),
    (
        "pytest failed",
        FailureCategory.BACKEND_TEST_FAILURE,
        RecommendationSeverity.ERROR,
        FindingConfidence.CONFIRMED,
        "Review backend_tests/pytest_summary.json and failing test tracebacks before proposing a code fix.",
        True,
    ),
    (
        "ruff check failed",
        FailureCategory.BACKEND_TEST_FAILURE,
        RecommendationSeverity.WARNING,
        FindingConfidence.CONFIRMED,
        "Inspect backend_tests/ruff_check.log for lint violations; do not auto-fix authoritative target files.",
        True,
    ),
    (
        "no nvidia gpu was detected",
        FailureCategory.GPU_HARDWARE_UNAVAILABLE,
        RecommendationSeverity.ERROR,
        FindingConfidence.CONFIRMED,
        "Attach a Colab NVIDIA GPU runtime (e.g. L4) or switch to the colab_cpu_py312 profile.",
        True,
    ),
    (
        "err_nvgpuctrperm",
        FailureCategory.GPU_PROFILER_PERMISSION_ERROR,
        RecommendationSeverity.WARNING,
        FindingConfidence.CONFIRMED,
        "Colab blocks Nsight Compute hardware counters; record achieved DRAM bandwidth as UNAVAILABLE.",
        False,
    ),
    (
        "torch.cuda.is_available() is false",
        FailureCategory.PYTORCH_CUDA_UNAVAILABLE,
        RecommendationSeverity.ERROR,
        FindingConfidence.CONFIRMED,
        "Compare installed PyTorch CUDA build against the NVIDIA driver CUDA version in nvidia-smi.",
        True,
    ),
    (
        "nvml telemetry is unavailable",
        FailureCategory.NVML_TELEMETRY_UNAVAILABLE,
        RecommendationSeverity.WARNING,
        FindingConfidence.CONFIRMED,
        "Verify nvidia-ml-py installation and NVML library visibility without altering packages automatically.",
        True,
    ),
    (
        "/health check failed",
        FailureCategory.VLLM_SERVICE_UNAVAILABLE_OR_UNHEALTHY,
        RecommendationSeverity.ERROR,
        FindingConfidence.CONFIRMED,
        "Inspect the running vLLM server logs manually; do not auto-restart unmanaged servers.",
        True,
    ),
    (
        "malformed /v1/models",
        FailureCategory.VLLM_SERVICE_UNAVAILABLE_OR_UNHEALTHY,
        RecommendationSeverity.ERROR,
        FindingConfidence.CONFIRMED,
        "Verify the configured endpoint points to an OpenAI-compatible vLLM server.",
        True,
    ),
    (
        "co-location marked unavailable",
        FailureCategory.COLOCATION_UNVERIFIED,
        RecommendationSeverity.WARNING,
        FindingConfidence.CONFIRMED,
        "Run the collector on the same host as vLLM, supply the vLLM PID tree, and verify NVML compute PIDs.",
        True,
    ),
    (
        "manifest_sha256_mismatch",
        FailureCategory.EVIDENCE_SYNC_OR_CHECKSUM_FAILURE,
        RecommendationSeverity.CRITICAL,
        FindingConfidence.CONFIRMED,
        "Re-verify the Drive backup archive checksums; do not reuse corrupted performance artifacts.",
        True,
    ),
    (
        "drive_sync_failed",
        FailureCategory.EVIDENCE_SYNC_OR_CHECKSUM_FAILURE,
        RecommendationSeverity.ERROR,
        FindingConfidence.CONFIRMED,
        "Verify Google Drive connectivity and re-run atomic sync from /tmp/aipi_validation/.",
        True,
    ),
    (
        "invalid_ncu_csv_headers",
        FailureCategory.PROFILER_ARTIFACT_INVALID,
        RecommendationSeverity.ERROR,
        FindingConfidence.CONFIRMED,
        "Re-export Nsight Compute CSV with required columns (ID, Kernel Name, Metric Name, Metric Unit, Metric Value).",
        True,
    ),
    (
        "empty_nsys_trace",
        FailureCategory.PROFILER_ARTIFACT_INVALID,
        RecommendationSeverity.ERROR,
        FindingConfidence.CONFIRMED,
        "Inspect the Nsight Systems capture command; zero-byte traces cannot validate CUDA API overhead.",
        True,
    ),
    (
        "insufficient_repetitions",
        FailureCategory.PERFORMANCE_EVIDENCE_INVALID_OR_MISSING,
        RecommendationSeverity.ERROR,
        FindingConfidence.CONFIRMED,
        "Collect at least 3 independent benchmark repetitions per configuration before comparison.",
        True,
    ),
    (
        "malformed_benchmark_json",
        FailureCategory.PERFORMANCE_EVIDENCE_INVALID_OR_MISSING,
        RecommendationSeverity.ERROR,
        FindingConfidence.CONFIRMED,
        "Inspect the malformed JSON file in data/traces/ or artifacts/colab_experiments/.",
        True,
    ),
    (
        "checkpoint_corrupted",
        FailureCategory.CHECKPOINT_CORRUPTION_OR_STALE,
        RecommendationSeverity.CRITICAL,
        FindingConfidence.CONFIRMED,
        "Start a fresh validation run ID rather than resuming from a corrupted checkpoint.",
        True,
    ),
    (
        "timed out",
        FailureCategory.SUBPROCESS_ERROR_OR_TIMEOUT,
        RecommendationSeverity.ERROR,
        FindingConfidence.CONFIRMED,
        "Inspect the captured command log for hung operations or adjust timeout in a new run config.",
        True,
    ),
    (
        "unexpected_exception",
        FailureCategory.SUBPROCESS_ERROR_OR_TIMEOUT,
        RecommendationSeverity.ERROR,
        FindingConfidence.LIKELY,
        "Inspect the sanitized exception trace and stage evidence to isolate the failing dependency.",
        True,
    ),
)


class FailureInvestigator:
    """Layered, strictly read-only investigator for failed or blocked validation stages."""

    def __init__(self, *, read_only_probe: ReadOnlyProbeFn | None = None) -> None:
        self._read_only_probe = read_only_probe

    def investigate(
        self,
        *,
        original_run_id: str,
        stage_result: StageResult,
        evidence_records: list[EvidenceRecord],
        evidence_run_dir: Path,
        project_snapshot_digest: str,
        current_project_digest: str | None = None,
        environment_snapshot: dict[str, Any] | None = None,
        upstream_results: dict[ValidationStageId, StageResult] | None = None,
    ) -> InvestigationResult:
        """Analyze a failed or blocked stage using verified evidence and safe read-only checks."""
        inv_run_id = (
            f"inv_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
        )
        findings: list[InvestigationFinding] = []
        warnings: list[str] = []
        evidence_checksums: dict[str, str] = {}
        evidence_verified = True
        probes_executed = 0

        # Do not reinterpret PASSED, SKIPPED, SKIPPED_NO_GPU, or UNAVAILABLE as failures.
        if stage_result.status not in {
            ValidationStatus.FAILED,
            ValidationStatus.BLOCKED,
        }:
            warnings.append(
                f"Stage {stage_result.stage_id.value} has non-failure status "
                f"{stage_result.status.value}; skipping failure investigation."
            )
            return InvestigationResult(
                investigation_run_id=inv_run_id,
                original_run_id=original_run_id,
                stage_id=stage_result.stage_id,
                original_stage_status=stage_result.status,
                project_snapshot_digest=project_snapshot_digest,
                environment_identity=dict(environment_snapshot or {}),
                findings=[],
                evidence_checksums={},
                evidence_verified=True,
                probes_executed=0,
                repair_actions_executed=False,
                warnings=warnings,
                created_at=datetime.now(UTC),
            )

        # Layer 1 & 2: Verify project snapshot freshness.
        if (
            current_project_digest is not None
            and current_project_digest.strip().lower()
            != project_snapshot_digest.strip().lower()
        ):
            evidence_verified = False
            findings.append(
                InvestigationFinding(
                    finding_id=f"{inv_run_id}-f-stale",
                    category=FailureCategory.CHECKPOINT_CORRUPTION_OR_STALE,
                    severity=RecommendationSeverity.CRITICAL,
                    status=FindingConfidence.CONFIRMED,
                    evidence_ids=[],
                    observed_facts=[
                        f"Original snapshot digest: {project_snapshot_digest[:16]}...",
                        f"Current snapshot digest: {current_project_digest[:16]}...",
                    ],
                    reasoning=(
                        "The target project snapshot has changed since the original validation run; "
                        "diagnostic conclusions from stale evidence would be unreliable."
                    ),
                    recommended_next_action=(
                        "Re-run read-only preflight/validation against the current project snapshot."
                    ),
                    requires_user_intervention=True,
                )
            )
            return InvestigationResult(
                investigation_run_id=inv_run_id,
                original_run_id=original_run_id,
                stage_id=stage_result.stage_id,
                original_stage_status=stage_result.status,
                project_snapshot_digest=project_snapshot_digest,
                environment_identity=dict(environment_snapshot or {}),
                findings=findings,
                evidence_checksums={},
                evidence_verified=False,
                probes_executed=0,
                repair_actions_executed=False,
                warnings=warnings,
                created_at=datetime.now(UTC),
            )

        # Verify referenced evidence artifacts exist and match SHA-256 digests.
        records_by_id = {r.evidence_id: r for r in evidence_records}
        verified_ev_ids: list[str] = []
        evidence_snippets: list[str] = []

        for eid in stage_result.evidence_ids:
            rec = records_by_id.get(eid)
            if rec is None:
                evidence_verified = False
                warnings.append(
                    f"Referenced evidence_id {eid!r} missing from evidence manifest."
                )
                findings.append(
                    InvestigationFinding(
                        finding_id=f"{inv_run_id}-f-ev-missing-{len(findings) + 1}",
                        category=FailureCategory.EVIDENCE_SYNC_OR_CHECKSUM_FAILURE,
                        severity=RecommendationSeverity.ERROR,
                        status=FindingConfidence.CONFIRMED,
                        evidence_ids=[],
                        observed_facts=[
                            f"Evidence record {eid!r} not found in run records."
                        ],
                        reasoning="Stage referenced an evidence artifact absent from run metadata.",
                        recommended_next_action="Inspect manifest.json and Drive sync logs.",
                        requires_user_intervention=True,
                    )
                )
                continue

            safe_rel = validate_safe_relative_path(rec.relative_path)
            artifact_path = (evidence_run_dir / safe_rel).resolve(strict=False)
            if not artifact_path.is_file():
                evidence_verified = False
                findings.append(
                    InvestigationFinding(
                        finding_id=f"{inv_run_id}-f-ev-file-{len(findings) + 1}",
                        category=FailureCategory.EVIDENCE_SYNC_OR_CHECKSUM_FAILURE,
                        severity=RecommendationSeverity.ERROR,
                        status=FindingConfidence.CONFIRMED,
                        evidence_ids=[eid],
                        observed_facts=[
                            f"Artifact file missing on disk: {rec.relative_path}"
                        ],
                        reasoning="Evidence file referenced by the failed stage could not be read.",
                        recommended_next_action="Verify Drive synchronization for this run ID.",
                        requires_user_intervention=True,
                    )
                )
                continue

            actual_sha, _ = compute_sha256_file(artifact_path)
            if actual_sha != rec.sha256:
                evidence_verified = False
                findings.append(
                    InvestigationFinding(
                        finding_id=f"{inv_run_id}-f-ev-sha-{len(findings) + 1}",
                        category=FailureCategory.EVIDENCE_SYNC_OR_CHECKSUM_FAILURE,
                        severity=RecommendationSeverity.CRITICAL,
                        status=FindingConfidence.CONFIRMED,
                        evidence_ids=[eid],
                        observed_facts=[
                            (
                                f"Artifact {rec.relative_path} SHA-256 mismatch "
                                f"(expected={rec.sha256[:12]}, actual={actual_sha[:12]})."
                            )
                        ],
                        reasoning="Evidence artifact was altered or corrupted after collection.",
                        recommended_next_action=(
                            "Do not trust corrupted evidence; start a fresh validation run."
                        ),
                        requires_user_intervention=True,
                    )
                )
                continue

            evidence_checksums[rec.relative_path] = actual_sha
            verified_ev_ids.append(eid)
            try:
                raw_text = artifact_path.read_text(encoding="utf-8", errors="replace")[
                    :4000
                ]
                clean_text, _ = redact_secrets(raw_text)
                evidence_snippets.append(clean_text)
            except OSError:
                warnings.append(
                    f"Could not read text snippet from {rec.relative_path}."
                )

        # Layer 3 & 5: Correlate upstream failures (LIKELY cause when stage was BLOCKED).
        if stage_result.status == ValidationStatus.BLOCKED and upstream_results:
            failed_upstreams = [
                (sid, sr)
                for sid, sr in upstream_results.items()
                if sr.status in {ValidationStatus.FAILED, ValidationStatus.BLOCKED}
            ]
            if failed_upstreams:
                up_desc = ", ".join(
                    f"{sid.value}={sr.status.value}" for sid, sr in failed_upstreams
                )
                findings.append(
                    InvestigationFinding(
                        finding_id=f"{inv_run_id}-f-upstream",
                        category=FailureCategory.INVALID_ENV_CONFIG,
                        severity=RecommendationSeverity.WARNING,
                        status=FindingConfidence.LIKELY,
                        evidence_ids=verified_ev_ids,
                        observed_facts=[
                            f"Stage {stage_result.stage_id.value} was BLOCKED.",
                            f"Failed/blocked upstream stages: {up_desc}.",
                        ],
                        reasoning=(
                            "Downstream stage execution was gated by an upstream failure/block; "
                            "resolving the upstream stage is likely required first."
                        ),
                        recommended_next_action=(
                            f"Investigate upstream stage(s) ({up_desc}) before re-running "
                            f"{stage_result.stage_id.value}."
                        ),
                        requires_user_intervention=True,
                    )
                )

        # Layer 3: Inspect sanitized errors, warnings, details, and verified evidence snippets.
        corpus_parts: list[str] = [
            redact_secrets(stage_result.summary)[0],
            *[redact_secrets(e)[0] for e in stage_result.errors],
            *[redact_secrets(w)[0] for w in stage_result.warnings],
            *evidence_snippets,
        ]
        try:
            details_json = redact_secrets(
                json.dumps(stage_result.details, default=str)
            )[0]
            corpus_parts.append(details_json[:4000])
        except TypeError:
            warnings.append("Stage details contained non-serializable values.")

        corpus_lower = "\n".join(corpus_parts).lower()

        matched_categories: set[FailureCategory] = {f.category for f in findings}
        for needle, category, severity, base_conf, action, user_req in _PATTERN_RULES:
            if needle in corpus_lower and category not in matched_categories:
                # Cap confidence to POSSIBLE when evidence was unverified or absent.
                effective_conf = base_conf
                if base_conf == FindingConfidence.CONFIRMED and not evidence_verified:
                    effective_conf = FindingConfidence.POSSIBLE

                matching_lines = [
                    redact_secrets(e)[0]
                    for e in (*stage_result.errors, *stage_result.warnings)
                    if needle in e.lower()
                ]
                facts = matching_lines or [
                    f"Detected diagnostic signal {needle!r} in evidence."
                ]
                findings.append(
                    InvestigationFinding(
                        finding_id=f"{inv_run_id}-f-{len(findings) + 1}",
                        category=category,
                        severity=severity,
                        status=effective_conf,
                        evidence_ids=verified_ev_ids,
                        observed_facts=facts[:5],
                        reasoning=(
                            f"Observed direct error/diagnostic signal matching {category.value}."
                            if effective_conf == FindingConfidence.CONFIRMED
                            else f"Signal matches {category.value}, but supporting evidence is incomplete or unverified."
                        ),
                        recommended_next_action=action,
                        requires_user_intervention=user_req,
                    )
                )
                matched_categories.add(category)

        # Layer 4: Only run optional read-only probe when no CONFIRMED finding exists yet
        # (avoids repeating expensive checks already performed by the orchestrator).
        has_confirmed = any(f.status == FindingConfidence.CONFIRMED for f in findings)
        if not has_confirmed and self._read_only_probe is not None:
            probes_executed += 1
            try:
                probe_out = self._read_only_probe(stage_result.stage_id.value)
                if isinstance(probe_out, dict):
                    if probe_out.get("timed_out"):
                        findings.append(
                            InvestigationFinding(
                                finding_id=f"{inv_run_id}-f-probe-timeout",
                                category=FailureCategory.SUBPROCESS_ERROR_OR_TIMEOUT,
                                severity=RecommendationSeverity.ERROR,
                                status=FindingConfidence.POSSIBLE,
                                evidence_ids=verified_ev_ids,
                                observed_facts=[
                                    "Supplementary read-only diagnostic probe timed out."
                                ],
                                reasoning="Read-only probe could not complete within timeout.",
                                recommended_next_action=(
                                    "Check host responsiveness and re-run targeted diagnostic probe."
                                ),
                                requires_user_intervention=True,
                            )
                        )
                    elif probe_out.get("hint"):
                        clean_hint, _ = redact_secrets(str(probe_out["hint"]))
                        findings.append(
                            InvestigationFinding(
                                finding_id=f"{inv_run_id}-f-probe-hint",
                                category=FailureCategory.INVALID_ENV_CONFIG,
                                severity=RecommendationSeverity.WARNING,
                                status=FindingConfidence.POSSIBLE,
                                evidence_ids=verified_ev_ids,
                                observed_facts=[clean_hint],
                                reasoning="Supplementary read-only probe returned a candidate clue.",
                                recommended_next_action=(
                                    "Verify the reported condition manually before applying any change."
                                ),
                                requires_user_intervention=True,
                            )
                        )
                else:
                    warnings.append(
                        "Supplementary diagnostic probe returned malformed non-dict output."
                    )
            except Exception as exc:  # noqa: BLE001
                clean_exc, _ = redact_secrets(f"{type(exc).__name__}: {exc}")
                warnings.append(f"Supplementary read-only probe failed: {clean_exc}")

        # Fallback: never fabricate a root cause if no signals matched.
        if not findings:
            safe_errors = [redact_secrets(e)[0] for e in stage_result.errors] or [
                redact_secrets(stage_result.summary)[0]
            ]
            findings.append(
                InvestigationFinding(
                    finding_id=f"{inv_run_id}-f-unresolved",
                    category=FailureCategory.UNRESOLVED,
                    severity=RecommendationSeverity.WARNING,
                    status=FindingConfidence.UNRESOLVED,
                    evidence_ids=verified_ev_ids,
                    observed_facts=safe_errors[:5],
                    reasoning=(
                        "Available stage logs and evidence do not conclusively identify a root cause."
                    ),
                    recommended_next_action=(
                        "Inspect the raw stage evidence files manually and gather additional "
                        "read-only diagnostic context."
                    ),
                    requires_user_intervention=True,
                )
            )

        return InvestigationResult(
            investigation_run_id=inv_run_id,
            original_run_id=original_run_id,
            stage_id=stage_result.stage_id,
            original_stage_status=stage_result.status,
            project_snapshot_digest=project_snapshot_digest,
            environment_identity=dict(environment_snapshot or {}),
            findings=findings,
            evidence_checksums=evidence_checksums,
            evidence_verified=evidence_verified,
            probes_executed=probes_executed,
            repair_actions_executed=False,
            warnings=warnings,
            created_at=datetime.now(UTC),
        )


def persist_investigation_artifacts(
    result: InvestigationResult,
    *,
    output_dir: Path,
    write_fence: WriteFence,
) -> tuple[Path, Path]:
    """Persist secret-scanned JSON & Markdown investigation artifacts without overwriting evidence."""
    inv_dir = write_fence.resolve_writable_child(
        output_dir, f"investigations/{result.investigation_run_id}"
    )
    inv_dir.mkdir(parents=True, exist_ok=True)

    json_text = (
        json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    )
    leaked_json = scan_for_secrets(json_text)
    if leaked_json:
        raise SecretLeakError(
            f"Investigation JSON contains unredacted secrets: {leaked_json}"
        )

    md_lines = [
        f"# Failure Investigation Report — `{result.investigation_run_id}`",
        "",
        f"- **Original Run ID:** `{result.original_run_id}`",
        f"- **Investigated Stage:** `{result.stage_id.value}` (`{result.original_stage_status.value}`)",
        f"- **Project Snapshot Digest:** `{result.project_snapshot_digest}`",
        f"- **Evidence Verified:** `{result.evidence_verified}`",
        f"- **Repair Actions Executed:** `{result.repair_actions_executed}` (read-only guarantee)",
        "",
        "## Findings",
        "",
    ]
    for f in result.findings:
        md_lines.extend(
            [
                f"### [{f.status.value}] {f.category.value} (`{f.finding_id}`)",
                f"- **Severity:** `{f.severity.value}`",
                f"- **User Intervention Required:** `{f.requires_user_intervention}`",
                f"- **Evidence IDs:** {', '.join(f'`{e}`' for e in f.evidence_ids) or 'none'}",
                f"- **Reasoning:** {f.reasoning}",
                f"- **Recommended Next Action:** {f.recommended_next_action}",
                "- **Observed Facts:**",
                *[f"  - {fact}" for fact in f.observed_facts],
                "",
            ]
        )
    md_text = "\n".join(md_lines).rstrip() + "\n"
    leaked_md = scan_for_secrets(md_text)
    if leaked_md:
        raise SecretLeakError(
            f"Investigation Markdown contains unredacted secrets: {leaked_md}"
        )

    json_path = write_fence.resolve_writable_child(inv_dir, "investigation_report.json")
    md_path = write_fence.resolve_writable_child(inv_dir, "investigation_report.md")

    for target_path, content in ((json_path, json_text), (md_path, md_text)):
        encoded = content.encode("utf-8")
        _ = compute_sha256_bytes(encoded)
        tmp_path = write_fence.resolve_writable_path(
            target_path.parent / f".{target_path.name}.tmp.{uuid4().hex[:8]}"
        )
        with tmp_path.open("wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)

    return json_path, md_path
