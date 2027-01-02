"""Backend Test Validator: read-only ruff lint/format and isolated pytest execution."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from validation_agent.evidence.integrity import (
    capture_directory_snapshot,
    compare_directory_snapshots,
)
from validation_agent.orchestrator.contracts import (
    EvidenceKind,
    ProvenanceTag,
    StageResult,
    ValidationStageId,
    ValidationStatus,
)
from validation_agent.orchestrator.safety import PathSafetyError
from validation_agent.validators.base import ValidatorContext


def parse_junit_xml(junit_path: Path) -> dict[str, Any]:
    """Parse Pytest JUnit XML report into a deterministic summary dictionary."""
    if not junit_path.is_file():
        return {
            "available": False,
            "tests": 0,
            "failures": 0,
            "errors": 0,
            "skipped": 0,
            "failed_cases": [],
        }

    try:
        tree = ET.parse(junit_path)
        root = tree.getroot()
    except ET.ParseError as exc:
        return {
            "available": False,
            "parse_error": str(exc),
            "tests": 0,
            "failures": 0,
            "errors": 0,
            "skipped": 0,
            "failed_cases": [],
        }

    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    tests = sum(int(s.attrib.get("tests", 0)) for s in suites)
    failures = sum(int(s.attrib.get("failures", 0)) for s in suites)
    errors = sum(int(s.attrib.get("errors", 0)) for s in suites)
    skipped = sum(int(s.attrib.get("skipped", 0)) for s in suites)

    failed_cases: list[dict[str, str]] = []
    for case in root.iter("testcase"):
        failure_el = case.find("failure")
        error_el = case.find("error")
        problem = failure_el if failure_el is not None else error_el
        if problem is not None:
            failed_cases.append(
                {
                    "classname": case.attrib.get("classname", ""),
                    "name": case.attrib.get("name", ""),
                    "kind": problem.tag,
                    "message": (problem.attrib.get("message") or "").strip()[:300],
                }
            )

    return {
        "available": True,
        "tests": tests,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "passed": max(0, tests - failures - errors - skipped),
        "failed_cases": failed_cases,
    }


class BackendTestValidator:
    """Runs ruff check/format and pytest against isolated caches/DBs without mutating target."""

    stage_id = ValidationStageId.BACKEND_TESTS

    def __init__(
        self,
        *,
        ruff_executable: str = "ruff",
        run_ruff: bool = True,
        pytest_timeout_s: float = 300.0,
    ) -> None:
        self.ruff_executable = ruff_executable
        self.run_ruff = run_ruff
        self.pytest_timeout_s = pytest_timeout_s

    def run(self, context: ValidatorContext) -> StageResult:
        """Execute backend lint/format/test checks and verify zero target-project mutations."""
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()
        errors: list[str] = []
        warnings: list[str] = []
        evidence_ids: list[str] = []

        try:
            resolved_target = context.write_fence.validate_read_only_target(
                context.target_project_root
            )
        except PathSafetyError as exc:
            completed_at = datetime.now(UTC)
            return StageResult(
                stage_id=self.stage_id,
                status=ValidationStatus.BLOCKED,
                provenance=ProvenanceTag.UNAVAILABLE,
                started_at=started_at,
                completed_at=completed_at,
                duration_s=round(time.perf_counter() - t0, 4),
                summary=f"Backend test validation blocked: {exc}",
                errors=[str(exc)],
            )

        backend_dir = resolved_target / "backend"
        tests_dir = backend_dir / "tests"
        if not backend_dir.is_dir() or not tests_dir.is_dir():
            completed_at = datetime.now(UTC)
            return StageResult(
                stage_id=self.stage_id,
                status=ValidationStatus.BLOCKED,
                provenance=ProvenanceTag.UNAVAILABLE,
                started_at=started_at,
                completed_at=completed_at,
                duration_s=round(time.perf_counter() - t0, 4),
                summary="Backend directory or backend/tests missing in target project.",
                errors=[f"Missing backend/tests under {resolved_target}"],
            )

        # Capture pre-run SHA-256 snapshot of the authoritative target project.
        before_snapshot = capture_directory_snapshot(resolved_target)

        pytest_cache_dir = context.write_fence.resolve_writable_child(
            context.staging_run_dir, "backend_tests/_pytest_cache"
        )
        pytest_cache_dir.mkdir(parents=True, exist_ok=True)
        junit_path = context.write_fence.resolve_writable_child(
            context.staging_run_dir, "backend_tests/_pytest_junit.xml"
        )
        junit_path.parent.mkdir(parents=True, exist_ok=True)

        isolated_env = {
            "PYTHONDONTWRITEBYTECODE": "1",
            "AIPI_DATABASE_URL": context.profile.isolated_database_url,
            "PYTHONPATH": str(backend_dir),
        }

        checks_summary: dict[str, Any] = {}

        # 1. Read-only Ruff lint and format checks (no --fix, no Drive cache writes).
        if self.run_ruff:
            ruff_check = context.runner.run(
                [self.ruff_executable, "check", "--no-cache", str(backend_dir)],
                cwd=context.staging_run_dir,
                timeout_s=60.0,
                extra_env=isolated_env,
            )
            ev_ruff_check = context.evidence_collector.collect_text(
                stage_id=self.stage_id,
                kind=EvidenceKind.COMMAND_OUTPUT,
                relative_path="backend_tests/ruff_check.log",
                content=(
                    f"returncode={ruff_check.returncode} timed_out={ruff_check.timed_out}\n"
                    f"--- STDOUT ---\n{ruff_check.stdout_redacted}\n"
                    f"--- STDERR ---\n{ruff_check.stderr_redacted}\n"
                ),
                provenance=ProvenanceTag.MEASURED,
                evidence_id="backend-ruff-check",
            )
            evidence_ids.append(ev_ruff_check.evidence_id)
            checks_summary["ruff_check"] = {
                "returncode": ruff_check.returncode,
                "timed_out": ruff_check.timed_out,
                "passed": ruff_check.returncode == 0 and not ruff_check.timed_out,
            }
            if ruff_check.timed_out:
                errors.append("ruff check timed out.")
            elif ruff_check.returncode != 0:
                errors.append(
                    f"ruff check failed with exit code {ruff_check.returncode}."
                )

            ruff_fmt = context.runner.run(
                [
                    self.ruff_executable,
                    "format",
                    "--check",
                    "--no-cache",
                    str(backend_dir),
                ],
                cwd=context.staging_run_dir,
                timeout_s=60.0,
                extra_env=isolated_env,
            )
            ev_ruff_fmt = context.evidence_collector.collect_text(
                stage_id=self.stage_id,
                kind=EvidenceKind.COMMAND_OUTPUT,
                relative_path="backend_tests/ruff_format_check.log",
                content=(
                    f"returncode={ruff_fmt.returncode} timed_out={ruff_fmt.timed_out}\n"
                    f"--- STDOUT ---\n{ruff_fmt.stdout_redacted}\n"
                    f"--- STDERR ---\n{ruff_fmt.stderr_redacted}\n"
                ),
                provenance=ProvenanceTag.MEASURED,
                evidence_id="backend-ruff-format-check",
            )
            evidence_ids.append(ev_ruff_fmt.evidence_id)
            checks_summary["ruff_format_check"] = {
                "returncode": ruff_fmt.returncode,
                "timed_out": ruff_fmt.timed_out,
                "passed": ruff_fmt.returncode == 0 and not ruff_fmt.timed_out,
            }
            if ruff_fmt.timed_out:
                errors.append("ruff format --check timed out.")
            elif ruff_fmt.returncode != 0:
                errors.append(
                    f"ruff format --check failed with exit code {ruff_fmt.returncode}."
                )

        # 2. Isolated Pytest execution with redirected cache_dir and JUnit XML output.
        pytest_argv = [
            context.python_executable,
            "-m",
            "pytest",
            str(tests_dir),
            "-q",
            "-o",
            f"cache_dir={pytest_cache_dir}",
            f"--junitxml={junit_path}",
        ]
        pytest_res = context.runner.run(
            pytest_argv,
            cwd=context.staging_run_dir,
            timeout_s=min(self.pytest_timeout_s, context.profile.safety.max_timeout_s),
            extra_env=isolated_env,
        )
        ev_pytest_log = context.evidence_collector.collect_text(
            stage_id=self.stage_id,
            kind=EvidenceKind.COMMAND_OUTPUT,
            relative_path="backend_tests/pytest_output.log",
            content=(
                f"returncode={pytest_res.returncode} timed_out={pytest_res.timed_out}\n"
                f"--- STDOUT ---\n{pytest_res.stdout_redacted}\n"
                f"--- STDERR ---\n{pytest_res.stderr_redacted}\n"
            ),
            provenance=ProvenanceTag.MEASURED,
            evidence_id="backend-pytest-log",
        )
        evidence_ids.append(ev_pytest_log.evidence_id)

        junit_summary = parse_junit_xml(junit_path)
        if junit_path.is_file():
            junit_path.unlink(missing_ok=True)

        ev_junit = context.evidence_collector.collect_json(
            stage_id=self.stage_id,
            kind=EvidenceKind.TEST_REPORT,
            relative_path="backend_tests/pytest_summary.json",
            payload={
                "returncode": pytest_res.returncode,
                "timed_out": pytest_res.timed_out,
                "duration_s": pytest_res.duration_s,
                "junit": junit_summary,
            },
            provenance=ProvenanceTag.MEASURED,
            evidence_id="backend-pytest-summary",
        )
        evidence_ids.append(ev_junit.evidence_id)

        checks_summary["pytest"] = {
            "returncode": pytest_res.returncode,
            "timed_out": pytest_res.timed_out,
            "passed": pytest_res.returncode == 0 and not pytest_res.timed_out,
            "junit": junit_summary,
        }
        if pytest_res.timed_out:
            errors.append(f"pytest timed out after {self.pytest_timeout_s}s.")
        elif pytest_res.returncode != 0:
            errors.append(
                f"pytest failed with exit code {pytest_res.returncode} "
                f"(failures={junit_summary.get('failures', 0)}, "
                f"errors={junit_summary.get('errors', 0)})."
            )

        # 3. Post-run integrity verification proving zero target-project mutations.
        after_snapshot = capture_directory_snapshot(resolved_target)
        integrity = compare_directory_snapshots(before_snapshot, after_snapshot)
        ev_integrity = context.evidence_collector.collect_json(
            stage_id=self.stage_id,
            kind=EvidenceKind.INTEGRITY_MANIFEST,
            relative_path="backend_tests/target_integrity.json",
            payload=integrity.model_dump(mode="json"),
            provenance=ProvenanceTag.MEASURED,
            evidence_id="backend-target-integrity",
        )
        evidence_ids.append(ev_integrity.evidence_id)

        if not integrity.unchanged:
            errors.append(
                "target_project_mutated_during_tests: "
                f"modified={integrity.modified_files}, "
                f"added={integrity.added_files}, "
                f"removed={integrity.removed_files}"
            )

        status = ValidationStatus.FAILED if errors else ValidationStatus.PASSED
        summary_msg = (
            f"Backend tests passed ({junit_summary.get('tests', 0)} test(s), target unchanged)."
            if status == ValidationStatus.PASSED
            else f"Backend test validation failed ({len(errors)} error(s))."
        )

        completed_at = datetime.now(UTC)
        return StageResult(
            stage_id=self.stage_id,
            status=status,
            provenance=ProvenanceTag.MEASURED,
            started_at=started_at,
            completed_at=completed_at,
            duration_s=round(time.perf_counter() - t0, 4),
            summary=summary_msg,
            evidence_ids=evidence_ids,
            warnings=warnings,
            errors=errors,
            details={
                "checks": checks_summary,
                "target_integrity_unchanged": integrity.unchanged,
            },
        )
