"""Unit tests for Stage 1 safety guardrails: allowlist, injection, write-fence, redaction."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from validation_agent.orchestrator.safety import (
    CommandAllowlist,
    CommandPolicyError,
    PathSafetyError,
    SafeSubprocessRunner,
    WriteFence,
    redact_environment,
    redact_secrets,
    scan_for_secrets,
    validate_safe_relative_path,
)


def test_command_allowlist_accepts_safe_readonly_commands() -> None:
    allowlist = CommandAllowlist()
    assert allowlist.validate(["python3.12", "--version"]) == [
        "python3.12",
        "--version",
    ]
    assert allowlist.validate(["pytest", "-q"]) == ["pytest", "-q"]
    assert allowlist.validate(["ruff", "check", "validation_agent"]) == [
        "ruff",
        "check",
        "validation_agent",
    ]
    assert allowlist.validate(["ruff", "format", "--check", "validation_agent"]) == [
        "ruff",
        "format",
        "--check",
        "validation_agent",
    ]
    assert allowlist.validate(["git", "status", "--short"]) == [
        "git",
        "status",
        "--short",
    ]
    assert allowlist.validate(["alembic", "current"]) == ["alembic", "current"]
    assert allowlist.validate(["nvidia-smi", "--query-gpu=name", "--format=csv"]) == [
        "nvidia-smi",
        "--query-gpu=name",
        "--format=csv",
    ]


@pytest.mark.parametrize(
    "forbidden_argv",
    [
        ["pip", "install", "vllm"],
        ["python3.12", "-m", "pip", "install", "requests"],
        ["python3.12", "-c", "print('arbitrary')"],
        ["bash", "-c", "echo hi"],
        ["sh", "script.sh"],
        ["powershell", "-Command", "Get-Date"],
        ["git", "commit", "-m", "nope"],
        ["git", "push", "origin", "main"],
        ["git", "reset", "--hard"],
        ["alembic", "upgrade", "head"],
        ["alembic", "downgrade", "-1"],
        ["ruff", "check", "--fix", "."],
        ["ruff", "format", "."],
        ["rm", "-rf", "/tmp/x"],
        ["unknown_binary", "--help"],
        [],
    ],
)
def test_command_allowlist_blocks_forbidden_and_mutating_commands(
    forbidden_argv: list[str],
) -> None:
    allowlist = CommandAllowlist()
    with pytest.raises(CommandPolicyError):
        allowlist.validate(forbidden_argv)


@pytest.mark.parametrize(
    "injection_argv",
    [
        "python --version",
        ["pytest", "tests; rm -rf /"],
        ["pytest", "tests && whoami"],
        ["pytest", "tests || whoami"],
        ["pytest", "$(cat /etc/passwd)"],
        ["pytest", "`id`"],
        ["pytest", "tests | cat"],
        ["pytest", "tests > /tmp/out"],
        ["pytest", "tests\nwhoami"],
        ["pytest", "tests\x00bad"],
    ],
)
def test_command_allowlist_blocks_shell_injection_attempts(
    injection_argv: object,
) -> None:
    allowlist = CommandAllowlist()
    with pytest.raises(CommandPolicyError):
        allowlist.validate(injection_argv)  # type: ignore[arg-type]


def test_safe_subprocess_runner_executes_timeout_and_redacts_secrets(
    tmp_path: Path,
) -> None:
    runner = SafeSubprocessRunner(default_timeout_s=10.0, max_timeout_s=30.0)

    # 1. Basic safe execution (--version).
    ver_result = runner.run([sys.executable, "--version"])
    assert ver_result.returncode == 0
    assert ver_result.timed_out is False
    assert (
        "Python" in ver_result.stdout_redacted or "Python" in ver_result.stderr_redacted
    )

    # 2. Secret redaction in stdout/stderr from an isolated temp script.
    secret_script = tmp_path / "emit_secret.py"
    secret_script.write_text(
        "import sys\n"
        "print('token=hf_ABCDEFGHIJKLMNOP1234')\n"
        "print('Authorization: Bearer secret_bearer_token_99999', file=sys.stderr)\n",
        encoding="utf-8",
    )
    sec_result = runner.run([sys.executable, str(secret_script)])
    assert sec_result.returncode == 0
    assert "hf_ABCDEFGHIJKLMNOP1234" not in sec_result.stdout_redacted
    assert "[REDACTED_HF_TOKEN]" in sec_result.stdout_redacted
    assert "secret_bearer_token_99999" not in sec_result.stderr_redacted
    assert "hf_token" in sec_result.secrets_redacted
    assert "bearer_header" in sec_result.secrets_redacted

    # 3. Timeout enforcement.
    sleep_script = tmp_path / "slow.py"
    sleep_script.write_text("import time\ntime.sleep(5)\n", encoding="utf-8")
    timeout_result = runner.run([sys.executable, str(sleep_script)], timeout_s=0.25)
    assert timeout_result.timed_out is True
    assert timeout_result.returncode is None


def test_path_traversal_and_write_fence_enforcement(tmp_path: Path) -> None:
    target_dir = tmp_path / "target_project"
    target_dir.mkdir()
    evidence_dir = tmp_path / "validation_runs" / "run_001"
    evidence_dir.mkdir(parents=True)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    fence = WriteFence(
        allowed_write_roots=[evidence_dir],
        forbidden_roots=[target_dir],
    )

    # Valid read-only target validation.
    assert fence.validate_read_only_target(target_dir) == target_dir.resolve()

    # Non-existent target fails.
    with pytest.raises(PathSafetyError):
        fence.validate_read_only_target(tmp_path / "does_not_exist")

    # Valid write path inside evidence_dir passes.
    ok_path = fence.resolve_writable_child(
        evidence_dir, "reports/validation_report.json"
    )
    assert ok_path == (evidence_dir / "reports" / "validation_report.json").resolve()

    # Writes to forbidden target_project are blocked.
    with pytest.raises(PathSafetyError):
        fence.resolve_writable_path(target_dir / "backend" / "ai_perf_intel.db")

    # Writes outside allowed roots are blocked.
    with pytest.raises(PathSafetyError):
        fence.resolve_writable_path(outside_dir / "leak.txt")

    # Path traversal attempts are blocked.
    with pytest.raises(PathSafetyError):
        fence.resolve_writable_child(evidence_dir, "../target_project/hack.txt")

    with pytest.raises(PathSafetyError):
        fence.resolve_writable_path(f"{evidence_dir}/../outside/escape.txt")

    with pytest.raises(PathSafetyError):
        validate_safe_relative_path("../../etc/passwd")

    with pytest.raises(PathSafetyError):
        validate_safe_relative_path("/abs/path.json")

    # Overlapping allowed and forbidden roots rejected at construction.
    with pytest.raises(PathSafetyError):
        WriteFence(
            allowed_write_roots=[target_dir / "sub"], forbidden_roots=[target_dir]
        )


def test_secret_redaction_covers_tokens_flags_urls_and_env() -> None:
    sample = (
        "HF_TOKEN=hf_1234567890abcdef "
        "--api-key mysecretvalue123 "
        "https://alice:supersecret@example.com/v1 "
        "sk-1234567890abcdef1234"
    )
    rules = scan_for_secrets(sample)
    assert {
        "secret_env_assignment",
        "api_key_flag",
        "url_credentials",
        "sk_token",
    } <= set(rules)

    redacted, matched = redact_secrets(sample)
    assert "hf_1234567890abcdef" not in redacted
    assert "mysecretvalue123" not in redacted
    assert "supersecret" not in redacted
    assert "sk-1234567890abcdef1234" not in redacted
    assert len(matched) >= 4

    env_clean = redact_environment(
        {
            "PATH": "/usr/bin",
            "HF_TOKEN": "hf_secret_value_12345",
            "MY_CUSTOM_API_KEY": "abc",
            "SAFE_VAR": "ok",
        }
    )
    assert env_clean["PATH"] == "/usr/bin"
    assert env_clean["SAFE_VAR"] == "ok"
    assert env_clean["HF_TOKEN"] == "[REDACTED]"
    assert env_clean["MY_CUSTOM_API_KEY"] == "[REDACTED]"
