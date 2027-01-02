"""Configuration package for the AIPI Validation Agent."""

from __future__ import annotations

from validation_agent.config.profiles import (
    BUILTIN_PROFILES,
    get_builtin_profile_path,
    load_profile,
)
from validation_agent.config.schema import (
    CANONICAL_COLAB_AGENT_ROOT,
    CANONICAL_COLAB_EVIDENCE_ROOT,
    CANONICAL_COLAB_TARGET_PROJECT_ROOT,
    CANONICAL_LOCAL_STAGING_ROOT,
    DEFAULT_ALLOWED_EXECUTABLES,
    MANDATORY_PYTHON_MAJOR_MINOR,
    AgentDistributionMode,
    AgentSourceDistribution,
    EnvironmentType,
    SafetyPolicyConfig,
    ValidationProfileConfig,
)

__all__ = [
    "BUILTIN_PROFILES",
    "CANONICAL_COLAB_AGENT_ROOT",
    "CANONICAL_COLAB_EVIDENCE_ROOT",
    "CANONICAL_COLAB_TARGET_PROJECT_ROOT",
    "CANONICAL_LOCAL_STAGING_ROOT",
    "DEFAULT_ALLOWED_EXECUTABLES",
    "MANDATORY_PYTHON_MAJOR_MINOR",
    "AgentDistributionMode",
    "AgentSourceDistribution",
    "EnvironmentType",
    "SafetyPolicyConfig",
    "ValidationProfileConfig",
    "get_builtin_profile_path",
    "load_profile",
]
