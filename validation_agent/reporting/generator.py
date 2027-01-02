"""JSON and Markdown validation report generation with secret scanning and write-fencing."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from validation_agent.evidence.collector import SecretLeakError, compute_sha256_bytes
from validation_agent.orchestrator.contracts import (
    HardwareValidationVerdict,
    ValidationReport,
    ValidationStatus,
)
from validation_agent.orchestrator.safety import WriteFence, scan_for_secrets


class ReportGenerationError(ValueError):
    """Raised when report writing violates immutability or safety checks."""


class GeneratedReports(BaseModel):
    """Paths and SHA-256 digests of generated JSON and Markdown validation reports."""

    model_config = ConfigDict(extra="forbid")

    json_path: str
    json_sha256: str
    markdown_path: str
    markdown_sha256: str


_VERDICT_BANNERS: dict[HardwareValidationVerdict, str] = {
    HardwareValidationVerdict.REAL_GPU_VALIDATED: (
        "REAL NVIDIA GPU VALIDATION COMPLETED (MEASURED hardware evidence verified)."
    ),
    HardwareValidationVerdict.CPU_ONLY_VERIFIED_NO_GPU: (
        "CPU-ONLY VALIDATION ONLY — No physical NVIDIA GPU was attached; "
        "GPU/inference/hardware claims are UNAVAILABLE."
    ),
    HardwareValidationVerdict.GPU_PRESENT_READ_ONLY: (
        "GPU DETECTED (READ-ONLY PROBE ONLY) — Live GPU benchmarks/experiments were not executed."
    ),
    HardwareValidationVerdict.INCOMPLETE_OR_FAILED: (
        "VALIDATION INCOMPLETE OR FAILED — Review failed/blocked stages before accepting results."
    ),
}


def render_report_json(report: ValidationReport) -> str:
    """Serialize ``ValidationReport`` to deterministic, secret-checked JSON."""
    rendered = (
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    )
    leaked = scan_for_secrets(rendered)
    if leaked:
        raise SecretLeakError(
            f"Generated validation_report.json contains unredacted secrets (rules: {leaked})."
        )
    return rendered


def render_report_markdown(
    report: ValidationReport,
    *,
    environment_details: dict[str, Any] | None = None,
) -> str:
    """Render a human-readable, secret-checked Markdown validation report."""
    duration_s = round((report.completed_at - report.started_at).total_seconds(), 3)
    verdict_banner = _VERDICT_BANNERS[report.hardware_verdict]

    lines: list[str] = [
        f"# AIPI Validation Report — `{report.run_id}`",
        "",
        f"> **Hardware Validation Verdict:** `{report.hardware_verdict.value}` — {verdict_banner}",
        f"> **Honesty Statement:** {report.honesty_statement}",
        "",
        "## 1. Execution Summary",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Run ID | `{report.run_id}` |",
        f"| Profile | `{report.profile_name}` |",
        f"| Execution Mode | `{report.execution_mode.value}` |",
        f"| Overall Status | `{report.overall_status.value}` |",
        f"| Hardware Verdict | `{report.hardware_verdict.value}` |",
        f"| Started At (UTC) | `{report.started_at.isoformat()}` |",
        f"| Completed At (UTC) | `{report.completed_at.isoformat()}` |",
        f"| Total Duration | `{duration_s} s` |",
        f"| Schema Version | `{report.schema_version}` |",
        "",
        "## 2. Environment Details",
        "",
        f"- **Agent Source Root:** `{report.agent_source_root}`",
        f"- **Authoritative Target Project Root:** `{report.target_project_root}`",
        f"- **Persistent Evidence Output Dir:** `{report.evidence_output_dir}`",
        f"- **Python Version:** `{report.python_version}`",
    ]

    if environment_details:
        for key in sorted(environment_details):
            lines.append(f"- **{key}:** `{environment_details[key]}`")

    lines.extend(["", "## 3. Target Project Integrity", ""])
    if report.target_integrity is None:
        lines.append("_Target integrity snapshot not recorded (`UNAVAILABLE`)._")
    else:
        ti = report.target_integrity
        lines.extend(
            [
                f"- **Target Root:** `{ti.target_root}`",
                f"- **Unchanged:** `{ti.unchanged}`",
                f"- **Files Checked:** `{ti.files_checked}`",
                f"- **Pre-Run Digest (`{ti.digest_algorithm}`):** `{ti.pre_run_digest}`",
                f"- **Post-Run Digest (`{ti.digest_algorithm}`):** `{ti.post_run_digest}`",
                f"- **Modified Files:** `{len(ti.modified_files)}`",
                f"- **Added Files:** `{len(ti.added_files)}`",
                f"- **Removed Files:** `{len(ti.removed_files)}`",
                f"- **Skipped Symlinks:** `{len(ti.skipped_symlinks)}`",
            ]
        )
        if ti.skipped_symlinks:
            lines.append(
                "  - Symlinks skipped: "
                + ", ".join(f"`{p}`" for p in ti.skipped_symlinks)
            )

    lines.extend(
        [
            "",
            "## 4. Validation Stage Results",
            "",
            "| Stage | Status | Provenance | Duration (s) | Evidence IDs | Summary |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for stage in report.stages:
        ev_str = (
            ", ".join(f"`{e}`" for e in stage.evidence_ids)
            if stage.evidence_ids
            else "—"
        )
        summary_escaped = stage.summary.replace("|", "\\|")
        lines.append(
            f"| `{stage.stage_id.value}` | `{stage.status.value}` | "
            f"`{stage.provenance.value}` | `{stage.duration_s}` | {ev_str} | {summary_escaped} |"
        )

    non_passing = [
        s
        for s in report.stages
        if s.status != ValidationStatus.PASSED or s.errors or s.warnings
    ]
    lines.extend(["", "## 5. Failure, Block & Warning Explanations", ""])
    if not non_passing:
        lines.append("No failures, blocks, or warnings reported.")
    else:
        for stage in non_passing:
            lines.append(
                f"### `{stage.stage_id.value}` (`{stage.status.value}` / `{stage.provenance.value}`)"
            )
            lines.append(f"- **Summary:** {stage.summary}")
            for err in stage.errors:
                lines.append(f"- **Error:** {err}")
            for warn in stage.warnings:
                lines.append(f"- **Warning:** {warn}")
            lines.append("")

    lines.extend(
        [
            "## 6. Evidence References & SHA-256 Hashes",
            "",
            "| Evidence ID | Stage | Kind | Relative Path | Size (B) | Provenance | SHA-256 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for ev in report.evidence:
        lines.append(
            f"| `{ev.evidence_id}` | `{ev.stage_id.value}` | `{ev.kind.value}` | "
            f"`{ev.relative_path}` | `{ev.size_bytes}` | `{ev.provenance.value}` | `{ev.sha256}` |"
        )
    if not report.evidence:
        lines.append(
            "| — | — | — | _No evidence artifacts recorded_ | 0 | `UNAVAILABLE` | — |"
        )

    lines.extend(["", "## 7. Recommendations", ""])
    if not report.recommendations:
        lines.append("No remediation recommendations generated.")
    else:
        for rec in report.recommendations:
            ev_refs = ", ".join(f"`{e}`" for e in rec.evidence_ids)
            lines.extend(
                [
                    f"### [{rec.severity.value}] {rec.title} (`{rec.recommendation_id}`)",
                    f"- **Stage:** `{rec.stage_id.value}`",
                    f"- **Rationale:** {rec.rationale}",
                    f"- **Suggested Action:** {rec.suggested_action}",
                    f"- **Supporting Evidence:** {ev_refs}",
                    f"- **Requires Human Approval:** `{rec.requires_human_approval}`",
                    "",
                ]
            )

    rendered = "\n".join(lines).rstrip() + "\n"
    leaked = scan_for_secrets(rendered)
    if leaked:
        raise SecretLeakError(
            f"Generated validation_report.md contains unredacted secrets (rules: {leaked})."
        )
    return rendered


def _atomic_write_report(
    dest_path: Path,
    content: bytes,
    write_fence: WriteFence,
    *,
    allow_overwrite: bool,
) -> Path:
    resolved = write_fence.resolve_writable_path(dest_path)
    if resolved.exists() and not allow_overwrite:
        raise ReportGenerationError(
            f"Refusing to overwrite existing report file: {resolved}"
        )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{resolved.name}.tmp.{uuid4().hex[:12]}"
    tmp_path = write_fence.resolve_writable_path(resolved.parent / tmp_name)
    try:
        with tmp_path.open("wb") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, resolved)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return resolved


def write_validation_reports(
    report: ValidationReport,
    *,
    output_dir: Path,
    write_fence: WriteFence,
    environment_details: dict[str, Any] | None = None,
    allow_overwrite: bool = False,
) -> GeneratedReports:
    """Write ``validation_report.json`` and ``validation_report.md`` safely inside WriteFence."""
    json_text = render_report_json(report)
    md_text = render_report_markdown(report, environment_details=environment_details)

    json_bytes = json_text.encode("utf-8")
    md_bytes = md_text.encode("utf-8")

    json_target = write_fence.resolve_writable_child(
        output_dir, "validation_report.json"
    )
    md_target = write_fence.resolve_writable_child(output_dir, "validation_report.md")

    json_written = _atomic_write_report(
        json_target, json_bytes, write_fence, allow_overwrite=allow_overwrite
    )
    md_written = _atomic_write_report(
        md_target, md_bytes, write_fence, allow_overwrite=allow_overwrite
    )

    return GeneratedReports(
        json_path=json_written.as_posix(),
        json_sha256=compute_sha256_bytes(json_bytes),
        markdown_path=md_written.as_posix(),
        markdown_sha256=compute_sha256_bytes(md_bytes),
    )
