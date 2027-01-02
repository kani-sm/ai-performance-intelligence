"""Isolated unit tests for Stage 3 BackendTestValidator."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from validation_agent.config.schema import (
    AgentDistributionMode,
    AgentSourceDistribution,
    EnvironmentType,
    ValidationProfileConfig,
)
from validation_agent.evidence.collector import EvidenceCollector, verify_manifest
from validation_agent.orchestrator.contracts import ProvenanceTag, ValidationStatus
from validation_agent.orchestrator.safety import (
    CommandExecutionResult,
    SafeSubprocessRunner,
    WriteFence,
)
from validation_agent.validators.backend_tests import BackendTestValidator
from validation_agent.validators.base import ValidatorContext

SAMPLE_JUNIT_PASS = """<?xml version="1.0" encoding="utf-8"?>
<testsuite name="pytest" tests="3" failures="0" errors="0" skipped="0">
  <testcase classname="tests.test_a" name="test_one" />
  <testcase classname="tests.test_a" name="test_two" />
  <testcase classname="tests.test_b" name="test_three" />
</testsuite>
"""

SAMPLE_JUNIT_FAIL = """<?xml version="1.0" encoding="utf-8"?>
<testsuite name="pytest" tests="2" failures="1" errors="0" skipped="0">
  <testcase classname="tests.test_a" name="test_ok" />
  <testcase classname="tests.test_a" name="test_broken">
    <failure message="AssertionError: expected 1 == 2">traceback</failure>
  </testcase>
</testsuite>
"""


class _MockBackendRunner(SafeSubprocessRunner):
    """Records allowlisted invocations and simulates ruff/pytest outcomes."""

    def __init__(
        self,
        *,
        ruff_check_rc: int = 0,
        ruff_format_rc: int = 0,
        pytest_rc: int = 0,
        pytest_timed_out: bool = False,
        junit_xml: str | None = SAMPLE_JUNIT_PASS,
        on_pytest: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self.ruff_check_rc = ruff_check_rc
        self.ruff_format_rc = ruff_format_rc
        self.pytest_rc = pytest_rc
        self.pytest_timed_out = pytest_timed_out
        self.junit_xml = junit_xml
        self.on_pytest = on_pytest
        self.recorded_calls: list[tuple[list[str], dict[str, str]]] = []

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None = None,
        timeout_s: float | None = None,
        extra_env: Mapping[str, str] | None = None,
    ) -> CommandExecutionResult:
        validated = self.allowlist.validate(argv)
        self.recorded_calls.append((validated, dict(extra_env or {})))

        if validated[0] == "ruff" and validated[1] == "check":
            return CommandExecutionResult(
                argv_redacted=validated,
                returncode=self.ruff_check_rc,
                duration_s=0.05,
                stdout_redacted="All checks passed!\n"
                if self.ruff_check_rc == 0
                else "E501\n",
                stderr_redacted="",
                provenance=ProvenanceTag.MEASURED,
            )

        if validated[0] == "ruff" and validated[1] == "format":
            return CommandExecutionResult(
                argv_redacted=validated,
                returncode=self.ruff_format_rc,
                duration_s=0.05,
                stdout_redacted="10 files already formatted\n",
                stderr_redacted="",
                provenance=ProvenanceTag.MEASURED,
            )

        # Pytest invocation
        if self.on_pytest is not None:
            self.on_pytest()
        for arg in validated:
            if arg.startswith("--junitxml=") and self.junit_xml is not None:
                Path(arg.split("=", 1)[1]).write_text(self.junit_xml, encoding="utf-8")

        return CommandExecutionResult(
            argv_redacted=validated,
            returncode=None if self.pytest_timed_out else self.pytest_rc,
            timed_out=self.pytest_timed_out,
            duration_s=0.2,
            stdout_redacted="3 passed\n" if self.pytest_rc == 0 else "1 failed\n",
            stderr_redacted="",
            provenance=ProvenanceTag.MEASURED,
        )


def _make_backend_context(
    tmp_path: Path,
    *,
    runner: SafeSubprocessRunner,
    create_tests_dir: bool = True,
) -> tuple[ValidatorContext, Path]:
    target_root = tmp_path / "working_project_from_backup"
    (target_root / "backend" / "app").mkdir(parents=True)
    (target_root / "backend" / "app" / "main.py").write_text(
        "x = 1\n", encoding="utf-8"
    )
    if create_tests_dir:
        (target_root / "backend" / "tests").mkdir(parents=True)
        (target_root / "backend" / "tests" / "test_sample.py").write_text(
            "def test_ok():\n    assert True\n", encoding="utf-8"
        )

    staging_root = tmp_path / "staging"
    evidence_root = tmp_path / "evidence"
    agent_root = tmp_path / "agent_src"
    agent_root.mkdir()
    staging_run = staging_root / "run_bt_1"
    staging_run.mkdir(parents=True)

    profile = ValidationProfileConfig(
        profile_name="local_backend_test",
        environment_type=EnvironmentType.LOCAL_TEST,
        require_drive_mount=False,
        agent_source=AgentSourceDistribution(
            mode=AgentDistributionMode.LOCAL_PATH,
            agent_root=agent_root.resolve().as_posix(),
        ),
        target_project_root=target_root.resolve().as_posix(),
        evidence_root=evidence_root.resolve().as_posix(),
        local_staging_root=staging_root.resolve().as_posix(),
    )
    fence = WriteFence(
        allowed_write_roots=[staging_root, evidence_root],
        forbidden_roots=[target_root, agent_root],
    )
    collector = EvidenceCollector(
        run_id="run_bt_1", run_dir=staging_run, write_fence=fence
    )
    ctx = ValidatorContext(
        profile=profile,
        target_project_root=target_root,
        staging_run_dir=staging_run,
        evidence_collector=collector,
        write_fence=fence,
        runner=runner,
        python_executable="python3.12",
    )
    return ctx, target_root


def test_backend_test_validator_passes_with_isolated_caches_and_verified_manifest(
    tmp_path: Path,
) -> None:
    runner = _MockBackendRunner()
    ctx, _ = _make_backend_context(tmp_path, runner=runner)

    validator = BackendTestValidator()
    result = validator.run(ctx)

    assert result.status == ValidationStatus.PASSED
    assert result.provenance == ProvenanceTag.MEASURED
    assert result.details["target_integrity_unchanged"] is True
    assert result.details["checks"]["pytest"]["junit"]["tests"] == 3
    assert len(result.evidence_ids) == 5

    # Verify isolation flags and environment variables were passed.
    assert len(runner.recorded_calls) == 3
    for argv, env in runner.recorded_calls:
        assert env["PYTHONDONTWRITEBYTECODE"] == "1"
        assert env["AIPI_DATABASE_URL"] == "sqlite:///:memory:"
        if argv[0] == "ruff":
            assert "--no-cache" in argv
        else:
            assert any(a.startswith("cache_dir=") for a in argv)

    # Finalize and verify evidence manifest integrity.
    manifest_path, _ = ctx.evidence_collector.finalize_manifest()
    verified = verify_manifest(manifest_path, ctx.staging_run_dir)
    assert verified.evidence_count == 5


def test_backend_test_validator_captures_pytest_and_ruff_failures(
    tmp_path: Path,
) -> None:
    runner = _MockBackendRunner(
        ruff_check_rc=1, pytest_rc=1, junit_xml=SAMPLE_JUNIT_FAIL
    )
    ctx, _ = _make_backend_context(tmp_path, runner=runner)

    result = BackendTestValidator().run(ctx)

    assert result.status == ValidationStatus.FAILED
    assert any("ruff check failed" in e for e in result.errors)
    assert any("pytest failed" in e for e in result.errors)
    failed_cases = result.details["checks"]["pytest"]["junit"]["failed_cases"]
    assert len(failed_cases) == 1
    assert failed_cases[0]["name"] == "test_broken"


def test_backend_test_validator_fails_hard_if_target_project_is_mutated(
    tmp_path: Path,
) -> None:
    target_holder: list[Path] = []

    def _mutate_target() -> None:
        (target_holder[0] / "backend" / "accidental_write.tmp").write_text(
            "oops", encoding="utf-8"
        )

    runner = _MockBackendRunner(on_pytest=_mutate_target)
    ctx, target_root = _make_backend_context(tmp_path, runner=runner)
    target_holder.append(target_root)

    result = BackendTestValidator().run(ctx)

    assert result.status == ValidationStatus.FAILED
    assert result.details["target_integrity_unchanged"] is False
    assert any("target_project_mutated_during_tests" in e for e in result.errors)


def test_backend_test_validator_blocks_when_backend_tests_missing_and_handles_timeout(
    tmp_path: Path,
) -> None:
    ctx_missing, _ = _make_backend_context(
        tmp_path / "missing", runner=_MockBackendRunner(), create_tests_dir=False
    )
    res_missing = BackendTestValidator().run(ctx_missing)
    assert res_missing.status == ValidationStatus.BLOCKED

    ctx_timeout, _ = _make_backend_context(
        tmp_path / "timeout",
        runner=_MockBackendRunner(pytest_timed_out=True, junit_xml=None),
    )
    res_timeout = BackendTestValidator(run_ruff=False).run(ctx_timeout)
    assert res_timeout.status == ValidationStatus.FAILED
    assert any("pytest timed out" in e for e in res_timeout.errors)
