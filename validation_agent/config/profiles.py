"""Built-in configuration profile loader for the AIPI Validation Agent."""

from __future__ import annotations

import json
from pathlib import Path

from validation_agent.config.schema import ValidationProfileConfig

CONFIG_DIR = Path(__file__).resolve().parent

BUILTIN_PROFILES: dict[str, str] = {
    "colab_cpu_py312": "colab_cpu_py312.json",
    "colab_gpu_py312": "colab_gpu_py312.json",
}


def get_builtin_profile_path(profile_name: str) -> Path:
    """Return the filesystem path for a built-in profile name."""
    if profile_name not in BUILTIN_PROFILES:
        valid = ", ".join(sorted(BUILTIN_PROFILES))
        raise ValueError(
            f"Unknown built-in profile {profile_name!r}. Valid profiles: {valid}"
        )
    return CONFIG_DIR / BUILTIN_PROFILES[profile_name]


def load_profile(name_or_path: str | Path) -> ValidationProfileConfig:
    """Load and strictly validate a profile by built-in name or JSON file path."""
    if isinstance(name_or_path, str) and name_or_path in BUILTIN_PROFILES:
        profile_path = get_builtin_profile_path(name_or_path)
    else:
        profile_path = Path(name_or_path)

    if not profile_path.is_file():
        raise FileNotFoundError(f"Validation profile not found: {profile_path}")

    raw_data = json.loads(profile_path.read_text(encoding="utf-8"))
    return ValidationProfileConfig.model_validate(raw_data)
