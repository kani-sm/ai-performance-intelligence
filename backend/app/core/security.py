"""Security helpers for preventing credential persistence in launch commands."""

import re

_CREDENTIAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key_flag", re.compile(r"(?i)(?:--api[-_]?key|--auth[-_]?token)\b")),
    (
        "secret_env_assignment",
        re.compile(
            r"(?i)\b(?:HF_TOKEN|HUGGING_FACE_HUB_TOKEN|OPENAI_API_KEY|VLLM_API_KEY|"
            r"AWS_SECRET_ACCESS_KEY|ANTHROPIC_API_KEY|API_KEY|ACCESS_TOKEN)\s*="
        ),
    ),
    ("bearer_header", re.compile(r"(?i)\bauthorization\s*:\s*bearer\b")),
    ("raw_bearer_token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{8,}")),
    ("sk_token", re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{12,}\b")),
)


def validate_launch_command_no_secrets(command: str | None) -> str | None:
    """Reject launch commands containing likely credentials or secret flags.

    Returns the command unchanged when safe or ``None`` if unset.
    """
    if command is None:
        return None
    for rule_name, pattern in _CREDENTIAL_PATTERNS:
        if pattern.search(command):
            raise ValueError(
                f"full_vllm_launch_command must not contain credentials (matched {rule_name})"
            )
    return command
