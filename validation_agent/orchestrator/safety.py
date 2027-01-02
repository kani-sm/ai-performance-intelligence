"""Safety guardrails: secret redaction, write-fence, command allowlist, safe subprocess.

All subprocess execution uses ``shell=False`` with explicit argument lists,
command allowlisting, injection-pattern rejection, strict timeouts, and automatic
secret redaction before returning stdout/stderr or command metadata.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath

from pydantic import BaseModel, ConfigDict, Field

from validation_agent.orchestrator.contracts import ProvenanceTag

DEFAULT_ALLOWED_EXECUTABLES: tuple[str, ...] = (
    "python",
    "python3",
    "python3.12",
    "pytest",
    "ruff",
    "nvidia-smi",
    "ncu",
    "nsys",
    "dcgmi",
    "alembic",
    "git",
)


class SafetyPolicyError(ValueError):
    """Base error raised when a validation-agent safety invariant is violated."""


class PathSafetyError(SafetyPolicyError):
    """Raised on path traversal, forbidden write targets, or invalid target paths."""


class CommandPolicyError(SafetyPolicyError):
    """Raised when a command violates the allowlist, subcommand policy, or injection rules."""


_SECRET_REDACTION_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "api_key_flag",
        re.compile(
            r"(?i)(--api[-_]?key|--auth[-_]?token)(\s+|=)(?!\[REDACTED\])[^\s'\"]+"
        ),
        r"\1\2[REDACTED]",
    ),
    (
        "secret_env_assignment",
        re.compile(
            r"(?i)\b(HF_TOKEN|HUGGING_FACE_HUB_TOKEN|OPENAI_API_KEY|VLLM_API_KEY|"
            r"AWS_SECRET_ACCESS_KEY|ANTHROPIC_API_KEY|API_KEY|ACCESS_TOKEN|"
            r"DATABASE_PASSWORD|SECRET_KEY)\s*=\s*(?!\[REDACTED\])['\"]?[^\s'\"]+"
        ),
        r"\1=[REDACTED]",
    ),
    (
        "bearer_header",
        re.compile(
            r"(?i)(authorization\s*:\s*bearer\s+)(?!\[REDACTED\])[A-Za-z0-9._\-]+"
        ),
        r"\1[REDACTED]",
    ),
    (
        "raw_bearer_token",
        re.compile(r"(?i)\b(bearer\s+)(?!\[REDACTED\])[A-Za-z0-9._\-]{12,}"),
        r"\1[REDACTED]",
    ),
    (
        "url_credentials",
        re.compile(
            r"(?i)(https?://)(?!\[REDACTED\]:\[REDACTED\]@)([^/\s:@]+):([^/\s@]+)@"
        ),
        r"\1[REDACTED]:[REDACTED]@",
    ),
    (
        "sk_token",
        re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"),
        "[REDACTED_SK_TOKEN]",
    ),
    (
        "hf_token",
        re.compile(r"\bhf_[A-Za-z0-9]{12,}\b"),
        "[REDACTED_HF_TOKEN]",
    ),
    (
        "github_pat",
        re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
        "[REDACTED_GH_TOKEN]",
    ),
    (
        "google_api_key",
        re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),
        "[REDACTED_GOOGLE_KEY]",
    ),
)

_SENSITIVE_ENV_KEY_SUBSTRINGS: tuple[str, ...] = (
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "API_KEY",
    "AUTH",
    "CREDENTIAL",
    "PRIVATE_KEY",
)

_SHELL_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("nul_byte", re.compile(r"\x00")),
    ("newline", re.compile(r"[\r\n]")),
    ("command_separator", re.compile(r";|&&|\|\|")),
    ("pipe_or_redirect", re.compile(r"[|<>]")),
    ("command_substitution", re.compile(r"`|\$\(")),
)

_FORBIDDEN_EXECUTABLES: frozenset[str] = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "dash",
        "fish",
        "cmd",
        "powershell",
        "pwsh",
        "pip",
        "pip3",
        "uv",
        "conda",
        "mamba",
        "apt",
        "apt-get",
        "yum",
        "dnf",
        "rm",
        "rmdir",
        "del",
        "mv",
        "sudo",
        "su",
        "chmod",
        "chown",
        "curl",
        "wget",
        "ssh",
        "scp",
    }
)

_ALLOWED_GIT_SUBCOMMANDS: frozenset[str] = frozenset(
    {"status", "rev-parse", "log", "diff", "show", "ls-files"}
)
_ALLOWED_ALEMBIC_SUBCOMMANDS: frozenset[str] = frozenset(
    {"current", "heads", "history", "show"}
)
_FORBIDDEN_PYTHON_MODULES: frozenset[str] = frozenset(
    {"pip", "ensurepip", "venv", "virtualenv", "uv", "conda"}
)


def scan_for_secrets(text: str) -> list[str]:
    """Return sorted rule names for any credential patterns detected in ``text``."""
    if not text:
        return []
    matched = [
        rule for rule, pattern, _ in _SECRET_REDACTION_RULES if pattern.search(text)
    ]
    return sorted(set(matched))


def redact_secrets(text: str) -> tuple[str, list[str]]:
    """Redact credentials in ``text`` and return ``(redacted_text, matched_rules)``."""
    if not text:
        return text, []
    redacted = text
    matched: list[str] = []
    for rule_name, pattern, replacement in _SECRET_REDACTION_RULES:
        updated, count = pattern.subn(replacement, redacted)
        if count > 0:
            matched.append(rule_name)
            redacted = updated
    return redacted, sorted(set(matched))


def redact_environment(env: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of ``env`` with sensitive keys and secret-like values redacted."""
    sanitized: dict[str, str] = {}
    for key, value in env.items():
        upper_key = key.upper()
        if any(tok in upper_key for tok in _SENSITIVE_ENV_KEY_SUBSTRINGS):
            sanitized[key] = "[REDACTED]"
            continue
        redacted_val, _ = redact_secrets(value)
        sanitized[key] = redacted_val
    return sanitized


def validate_safe_relative_path(relative_path: str | Path) -> Path:
    """Validate that ``relative_path`` is strictly relative and free of traversal."""
    raw = str(relative_path)
    if not raw or not raw.strip():
        raise PathSafetyError("Relative path must not be empty.")
    if "\x00" in raw:
        raise PathSafetyError("Relative path must not contain NUL bytes.")

    normalized = raw.replace("\\", "/")
    posix = PurePosixPath(normalized)
    win = PureWindowsPath(raw)
    if posix.is_absolute() or win.is_absolute() or win.drive:
        raise PathSafetyError(f"Expected relative path, got absolute path: {raw!r}")
    if ".." in posix.parts or ".." in win.parts:
        raise PathSafetyError(f"Path traversal ('..') is forbidden: {raw!r}")
    return Path(*posix.parts)


def _is_within_root(candidate: Path, root: Path) -> bool:
    try:
        candidate.relative_to(root)
        return True
    except ValueError:
        return False


class WriteFence:
    """Enforces that all agent file writes stay strictly within approved output roots."""

    def __init__(
        self,
        *,
        allowed_write_roots: Sequence[Path],
        forbidden_roots: Sequence[Path] = (),
    ) -> None:
        if not allowed_write_roots:
            raise PathSafetyError(
                "WriteFence requires at least one allowed_write_root."
            )

        self.allowed_write_roots: tuple[Path, ...] = tuple(
            Path(root).resolve(strict=False) for root in allowed_write_roots
        )
        self.forbidden_roots: tuple[Path, ...] = tuple(
            Path(root).resolve(strict=False) for root in forbidden_roots
        )

        for allowed in self.allowed_write_roots:
            for forbidden in self.forbidden_roots:
                if _is_within_root(allowed, forbidden) or _is_within_root(
                    forbidden, allowed
                ):
                    raise PathSafetyError(
                        f"Allowed write root {allowed} overlaps forbidden root {forbidden}."
                    )

    def resolve_writable_path(self, path: str | Path) -> Path:
        """Resolve ``path`` and verify it is inside allowed roots and outside forbidden roots."""
        raw = str(path)
        if not raw or not raw.strip():
            raise PathSafetyError("Target write path must not be empty.")
        if "\x00" in raw:
            raise PathSafetyError("Target write path must not contain NUL bytes.")

        raw_parts = PurePosixPath(raw.replace("\\", "/")).parts
        if ".." in raw_parts:
            raise PathSafetyError(
                f"Path traversal ('..') is forbidden in write path: {raw!r}"
            )

        resolved = Path(path).resolve(strict=False)

        for forbidden in self.forbidden_roots:
            if _is_within_root(resolved, forbidden):
                raise PathSafetyError(
                    f"Write blocked: {resolved} resides inside forbidden root {forbidden}."
                )

        if not any(
            _is_within_root(resolved, allowed) for allowed in self.allowed_write_roots
        ):
            raise PathSafetyError(
                f"Write blocked: {resolved} is outside all allowed write roots."
            )

        return resolved

    def resolve_writable_child(self, root: Path, relative_path: str | Path) -> Path:
        """Safely join ``root`` and ``relative_path``, enforcing traversal and fence checks."""
        safe_rel = validate_safe_relative_path(relative_path)
        return self.resolve_writable_path(root / safe_rel)

    def validate_read_only_target(self, target_root: str | Path) -> Path:
        """Verify an authoritative target directory exists and is outside writable roots."""
        raw = str(target_root)
        if not raw or not raw.strip():
            raise PathSafetyError("Target project path must not be empty.")
        if "\x00" in raw:
            raise PathSafetyError("Target project path must not contain NUL bytes.")
        if ".." in PurePosixPath(raw.replace("\\", "/")).parts:
            raise PathSafetyError(
                f"Path traversal ('..') is forbidden in target path: {raw!r}"
            )

        resolved = Path(target_root).resolve(strict=False)
        if not resolved.exists() or not resolved.is_dir():
            raise PathSafetyError(
                f"Target project directory does not exist: {resolved}"
            )

        for allowed in self.allowed_write_roots:
            if _is_within_root(resolved, allowed) or _is_within_root(allowed, resolved):
                raise PathSafetyError(
                    f"Target project root {resolved} overlaps writable root {allowed}."
                )

        return resolved


def _normalize_executable_name(executable: str) -> str:
    return Path(executable).name.strip().lower().removesuffix(".exe")


class CommandAllowlist:
    """Explicit allowlist and read-only subcommand validator for subprocess commands."""

    def __init__(
        self,
        allowed_executables: Sequence[str] = DEFAULT_ALLOWED_EXECUTABLES,
    ) -> None:
        self.allowed_executables: frozenset[str] = frozenset(
            _normalize_executable_name(exe) for exe in allowed_executables
        )

    def validate(self, argv: Sequence[str]) -> list[str]:
        """Validate ``argv`` and return a normalized list of string arguments."""
        if isinstance(argv, (str, bytes)):
            raise CommandPolicyError(
                "Commands must be passed as an argument list, never a raw shell string."
            )
        args = list(argv)
        if not args:
            raise CommandPolicyError("Command argument list must not be empty.")

        for idx, token in enumerate(args):
            if not isinstance(token, str) or not token:
                raise CommandPolicyError(
                    f"Argument at index {idx} must be a non-empty string."
                )
            for rule_name, pattern in _SHELL_INJECTION_PATTERNS:
                if pattern.search(token):
                    raise CommandPolicyError(
                        f"Disallowed shell metacharacter ({rule_name}) in argument {idx}."
                    )

        exe_name = _normalize_executable_name(args[0])
        if exe_name in _FORBIDDEN_EXECUTABLES:
            raise CommandPolicyError(
                f"Executable {exe_name!r} is explicitly forbidden."
            )
        if exe_name not in self.allowed_executables:
            raise CommandPolicyError(
                f"Executable {exe_name!r} is not in the validation command allowlist."
            )

        self._validate_subcommand_policy(exe_name, args[1:])
        return args

    def _validate_subcommand_policy(self, exe_name: str, sub_args: list[str]) -> None:
        if exe_name == "git":
            if not sub_args or sub_args[0] not in _ALLOWED_GIT_SUBCOMMANDS:
                sub = sub_args[0] if sub_args else "<none>"
                raise CommandPolicyError(
                    f"Git subcommand {sub!r} is not permitted; only read-only git inspection is "
                    f"allowed ({sorted(_ALLOWED_GIT_SUBCOMMANDS)})."
                )
            return

        if exe_name == "alembic":
            if not sub_args or sub_args[0] not in _ALLOWED_ALEMBIC_SUBCOMMANDS:
                sub = sub_args[0] if sub_args else "<none>"
                raise CommandPolicyError(
                    f"Alembic subcommand {sub!r} is not permitted; migrations/mutations are "
                    f"blocked ({sorted(_ALLOWED_ALEMBIC_SUBCOMMANDS)})."
                )
            return

        if exe_name == "ruff":
            if not sub_args:
                raise CommandPolicyError(
                    "ruff requires an explicit read-only subcommand."
                )
            if any(
                flag in {"--fix", "--unsafe-fixes", "--fix-only"} for flag in sub_args
            ):
                raise CommandPolicyError("ruff auto-fix flags are forbidden.")
            if sub_args[0] == "format" and "--check" not in sub_args:
                raise CommandPolicyError(
                    "ruff format requires '--check' (read-only mode)."
                )
            return

        if exe_name in {"python", "python3", "python3.12"}:
            if "-c" in sub_args:
                raise CommandPolicyError(
                    "Inline 'python -c' execution is disabled by default; invoke allowlisted "
                    "scripts or modules explicitly."
                )
            for idx, arg in enumerate(sub_args):
                if arg == "-m" and idx + 1 < len(sub_args):
                    mod = sub_args[idx + 1].split(".")[0].lower()
                    if mod in _FORBIDDEN_PYTHON_MODULES:
                        raise CommandPolicyError(
                            f"Python module {mod!r} is forbidden (dependency/env mutation)."
                        )


class CommandExecutionResult(BaseModel):
    """Secret-redacted result of a safe subprocess execution."""

    model_config = ConfigDict(extra="forbid")

    argv_redacted: list[str]
    returncode: int | None
    timed_out: bool = False
    duration_s: float = Field(ge=0.0)
    stdout_redacted: str = ""
    stderr_redacted: str = ""
    truncated: bool = False
    secrets_redacted: list[str] = Field(default_factory=list)
    provenance: ProvenanceTag = ProvenanceTag.MEASURED


class SafeSubprocessRunner:
    """Executes allowlisted commands with ``shell=False``, timeouts, and secret redaction."""

    def __init__(
        self,
        *,
        allowlist: CommandAllowlist | None = None,
        default_timeout_s: float = 120.0,
        max_timeout_s: float = 600.0,
        max_output_bytes: int = 1_048_576,
    ) -> None:
        if (
            default_timeout_s <= 0
            or max_timeout_s <= 0
            or default_timeout_s > max_timeout_s
        ):
            raise ValueError("Invalid timeout configuration for SafeSubprocessRunner.")
        self.allowlist = allowlist or CommandAllowlist()
        self.default_timeout_s = default_timeout_s
        self.max_timeout_s = max_timeout_s
        self.max_output_bytes = max_output_bytes

    def _truncate(self, text: str) -> tuple[str, bool]:
        encoded = text.encode("utf-8", errors="replace")
        if len(encoded) <= self.max_output_bytes:
            return text, False
        clipped = encoded[: self.max_output_bytes].decode("utf-8", errors="ignore")
        return clipped + "\n...[TRUNCATED]", True

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None = None,
        timeout_s: float | None = None,
        extra_env: Mapping[str, str] | None = None,
    ) -> CommandExecutionResult:
        """Validate and execute ``argv`` safely without a shell."""
        validated_argv = self.allowlist.validate(argv)
        effective_timeout = (
            self.default_timeout_s if timeout_s is None else float(timeout_s)
        )
        if effective_timeout <= 0 or effective_timeout > self.max_timeout_s:
            raise CommandPolicyError(
                f"timeout_s ({effective_timeout}) must be within (0, {self.max_timeout_s}]."
            )

        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if extra_env:
            env.update(extra_env)

        redacted_argv: list[str] = []
        redacted_rules: set[str] = set()
        for token in validated_argv:
            clean_tok, rules = redact_secrets(token)
            redacted_argv.append(clean_tok)
            redacted_rules.update(rules)

        t0 = time.perf_counter()
        timed_out = False
        returncode: int | None = None
        raw_stdout = ""
        raw_stderr = ""

        try:
            proc = subprocess.run(
                validated_argv,
                cwd=str(cwd) if cwd is not None else None,
                env=env,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                check=False,
                shell=False,
            )
            returncode = proc.returncode
            raw_stdout = proc.stdout or ""
            raw_stderr = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            raw_stdout = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            raw_stderr = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )

        duration_s = round(time.perf_counter() - t0, 4)

        stdout_clean, stdout_rules = redact_secrets(raw_stdout)
        stderr_clean, stderr_rules = redact_secrets(raw_stderr)
        redacted_rules.update(stdout_rules)
        redacted_rules.update(stderr_rules)

        stdout_final, stdout_trunc = self._truncate(stdout_clean)
        stderr_final, stderr_trunc = self._truncate(stderr_clean)

        return CommandExecutionResult(
            argv_redacted=redacted_argv,
            returncode=returncode,
            timed_out=timed_out,
            duration_s=duration_s,
            stdout_redacted=stdout_final,
            stderr_redacted=stderr_final,
            truncated=stdout_trunc or stderr_trunc,
            secrets_redacted=sorted(redacted_rules),
            provenance=ProvenanceTag.MEASURED,
        )
