"""Unit tests for Stage 1 configuration profiles and path-separation invariants."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from validation_agent.config import (
    CANONICAL_COLAB_EVIDENCE_ROOT,
    CANONICAL_COLAB_TARGET_PROJECT_ROOT,
    MANDATORY_PYTHON_MAJOR_MINOR,
    AgentSourceDistribution,
    EnvironmentType,
    SafetyPolicyConfig,
    ValidationProfileConfig,
    load_profile,
)
from validation_agent.orchestrator.contracts import ExecutionMode


def test_builtin_colab_cpu_profile_loads_with_canonical_paths() -> None:
    cfg = load_profile("colab_cpu_py312")
    assert cfg.environment_type == EnvironmentType.COLAB_CPU_PY312
    assert cfg.required_python_major_minor == MANDATORY_PYTHON_MAJOR_MINOR
    assert cfg.require_gpu is False
    assert cfg.execution_mode == ExecutionMode.READ_ONLY
    assert cfg.target_project_root == CANONICAL_COLAB_TARGET_PROJECT_ROOT
    assert cfg.evidence_root == CANONICAL_COLAB_EVIDENCE_ROOT
    assert cfg.safety.read_only_target is True
    assert cfg.safety.allow_dependency_install is False
    assert cfg.safety.allow_db_writes is False
    assert cfg.safety.allow_git_mutations is False


def test_builtin_colab_gpu_profile_loads_with_canonical_paths() -> None:
    cfg = load_profile("colab_gpu_py312")
    assert cfg.environment_type == EnvironmentType.COLAB_GPU_PY312
    assert cfg.required_python_major_minor == MANDATORY_PYTHON_MAJOR_MINOR
    assert cfg.require_gpu is True
    assert cfg.execution_mode == ExecutionMode.READ_ONLY
    assert cfg.target_project_root == CANONICAL_COLAB_TARGET_PROJECT_ROOT
    assert cfg.evidence_root == CANONICAL_COLAB_EVIDENCE_ROOT
    assert cfg.safety.allow_active_gpu_execution is False


def test_load_profile_from_custom_json_file(tmp_path: Path) -> None:
    custom = {
        "profile_name": "custom_local_test",
        "environment_type": "local_test",
        "require_drive_mount": False,
        "agent_source": {"mode": "local_path", "agent_root": "/opt/aipi_agent"},
        "target_project_root": "/opt/aipi_target",
        "evidence_root": "/var/tmp/aipi_runs",
        "local_staging_root": "/tmp/aipi_stage",
    }
    profile_file = tmp_path / "custom.json"
    profile_file.write_text(json.dumps(custom), encoding="utf-8")

    cfg = load_profile(profile_file)
    assert cfg.profile_name == "custom_local_test"
    assert cfg.target_project_root == "/opt/aipi_target"


@pytest.mark.parametrize(
    "bad_target",
    [
        "",
        "relative/path/project",
        "/content/drive/MyDrive/AIPI/../escape",
        "/content/drive/MyDrive/AIPI/\x00bad",
    ],
)
def test_config_rejects_invalid_target_paths(bad_target: str) -> None:
    with pytest.raises(ValidationError):
        ValidationProfileConfig(
            profile_name="bad_target",
            environment_type=EnvironmentType.COLAB_CPU_PY312,
            target_project_root=bad_target,
        )


def test_config_rejects_overlapping_agent_target_and_evidence_paths() -> None:
    # Evidence nested inside target project root is forbidden.
    with pytest.raises(ValidationError):
        ValidationProfileConfig(
            profile_name="nested_evidence",
            environment_type=EnvironmentType.COLAB_CPU_PY312,
            evidence_root=f"{CANONICAL_COLAB_TARGET_PROJECT_ROOT}/validation_runs",
        )

    # Agent source equal to target project root is forbidden.
    with pytest.raises(ValidationError):
        ValidationProfileConfig(
            profile_name="same_agent_and_target",
            environment_type=EnvironmentType.COLAB_CPU_PY312,
            agent_source=AgentSourceDistribution(
                agent_root=CANONICAL_COLAB_TARGET_PROJECT_ROOT
            ),
        )


def test_config_rejects_persistent_db_and_unsafe_policy_flags() -> None:
    with pytest.raises(ValidationError):
        ValidationProfileConfig(
            profile_name="bad_db",
            environment_type=EnvironmentType.COLAB_CPU_PY312,
            isolated_database_url="sqlite:///backend/ai_perf_intel.db",
        )

    with pytest.raises(ValidationError):
        SafetyPolicyConfig(read_only_target=False)

    with pytest.raises(ValidationError):
        SafetyPolicyConfig(allow_dependency_install=True)

    with pytest.raises(ValidationError):
        SafetyPolicyConfig(allow_db_writes=True)

    with pytest.raises(ValidationError):
        SafetyPolicyConfig(allow_git_mutations=True)

    with pytest.raises(ValidationError):
        ValidationProfileConfig(
            profile_name="unapproved_active",
            environment_type=EnvironmentType.COLAB_GPU_PY312,
            execution_mode=ExecutionMode.APPROVED_ACTIVE,
        )
