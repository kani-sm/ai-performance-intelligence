"""Configuration schemas and path-separation invariants for the Validation Agent."""

from __future__ import annotations

from enum import StrEnum
from pathlib import PurePosixPath, PureWindowsPath

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from validation_agent.orchestrator.contracts import ExecutionMode, ValidationStageId
from validation_agent.orchestrator.safety import DEFAULT_ALLOWED_EXECUTABLES

CANONICAL_COLAB_TARGET_PROJECT_ROOT = (
    "/content/drive/MyDrive/AIPI/experiments/stage_2b_new_ncu_importer/"
    "working_project_from_backup"
)
CANONICAL_COLAB_EVIDENCE_ROOT = "/content/drive/MyDrive/AIPI/validation_runs"
CANONICAL_COLAB_AGENT_ROOT = "/content/aipi_validation_agent"
CANONICAL_LOCAL_STAGING_ROOT = "/tmp/aipi_validation"
MANDATORY_PYTHON_MAJOR_MINOR: tuple[int, int] = (3, 12)


class EnvironmentType(StrEnum):
    """Supported execution profile environments."""

    COLAB_CPU_PY312 = "colab_cpu_py312"
    COLAB_GPU_PY312 = "colab_gpu_py312"
    LOCAL_TEST = "local_test"


class AgentDistributionMode(StrEnum):
    """Reproducible methods to make validation_agent/ available in Colab."""

    ISOLATED_CLONE = "isolated_clone"
    DRIVE_ARCHIVE_EXTRACT = "drive_archive_extract"
    LOCAL_PATH = "local_path"


def _normalize_path_str(raw: str, field_name: str) -> str:
    if not raw or not raw.strip():
        raise ValueError(f"{field_name} must not be empty.")
    if "\x00" in raw:
        raise ValueError(f"{field_name} must not contain NUL bytes.")
    cleaned = raw.strip().replace("\\", "/")
    posix = PurePosixPath(cleaned)
    win = PureWindowsPath(raw.strip())
    if ".." in posix.parts or ".." in win.parts:
        raise ValueError(
            f"{field_name} must not contain parent traversal ('..'): {raw!r}"
        )
    if not (posix.is_absolute() or win.is_absolute()):
        raise ValueError(f"{field_name} must be an absolute path: {raw!r}")
    return cleaned.rstrip("/") or "/"


def _paths_overlap(path_a: str, path_b: str) -> bool:
    """Return True if path_a and path_b are equal or one is nested inside the other."""
    a = path_a.lower().rstrip("/")
    b = path_b.lower().rstrip("/")
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


class AgentSourceDistribution(BaseModel):
    """Defines how validation_agent/ is provisioned in Colab outside the target project."""

    model_config = ConfigDict(extra="forbid")

    mode: AgentDistributionMode = AgentDistributionMode.ISOLATED_CLONE
    agent_root: str = CANONICAL_COLAB_AGENT_ROOT
    source_reference: str = Field(
        default="validation_agent/",
        description="Git ref, release archive path, or local source reference.",
    )

    @field_validator("agent_root")
    @classmethod
    def _check_agent_root(cls, value: str) -> str:
        return _normalize_path_str(value, "agent_source.agent_root")


class SafetyPolicyConfig(BaseModel):
    """Non-negotiable safety guardrails for Stage 1 and downstream execution."""

    model_config = ConfigDict(extra="forbid")

    read_only_target: bool = True
    allow_dependency_install: bool = False
    allow_db_writes: bool = False
    allow_git_mutations: bool = False
    allow_active_gpu_execution: bool = False
    default_timeout_s: float = Field(default=120.0, gt=0.0, le=1800.0)
    max_timeout_s: float = Field(default=600.0, gt=0.0, le=3600.0)
    max_output_bytes: int = Field(default=1_048_576, ge=4096, le=10_485_760)
    allowed_executables: tuple[str, ...] = DEFAULT_ALLOWED_EXECUTABLES

    @model_validator(mode="after")
    def _check_safety_invariants(self) -> SafetyPolicyConfig:
        if not self.read_only_target:
            raise ValueError(
                "read_only_target must remain True; target mutation is forbidden."
            )
        if self.allow_dependency_install:
            raise ValueError(
                "allow_dependency_install must be False without explicit approval."
            )
        if self.allow_db_writes:
            raise ValueError("allow_db_writes must be False for persistent databases.")
        if self.allow_git_mutations:
            raise ValueError("allow_git_mutations must remain False.")
        if self.default_timeout_s > self.max_timeout_s:
            raise ValueError("default_timeout_s must be <= max_timeout_s.")
        if not self.allowed_executables:
            raise ValueError("allowed_executables must not be empty.")
        return self


class ValidationProfileConfig(BaseModel):
    """Complete, validated execution profile for a validation agent run."""

    model_config = ConfigDict(extra="forbid")

    profile_name: str = Field(min_length=1, max_length=128)
    environment_type: EnvironmentType
    execution_mode: ExecutionMode = ExecutionMode.READ_ONLY
    required_python_major_minor: tuple[int, int] = MANDATORY_PYTHON_MAJOR_MINOR
    require_gpu: bool = False
    require_drive_mount: bool = True
    drive_mount_root: str = "/content/drive/MyDrive"
    agent_source: AgentSourceDistribution = Field(
        default_factory=AgentSourceDistribution
    )
    target_project_root: str = CANONICAL_COLAB_TARGET_PROJECT_ROOT
    evidence_root: str = CANONICAL_COLAB_EVIDENCE_ROOT
    local_staging_root: str = CANONICAL_LOCAL_STAGING_ROOT
    isolated_database_url: str = "sqlite:///:memory:"
    safety: SafetyPolicyConfig = Field(default_factory=SafetyPolicyConfig)
    enabled_stages: list[ValidationStageId] = Field(
        default_factory=lambda: [
            ValidationStageId.BOOTSTRAP,
            ValidationStageId.ENVIRONMENT,
            ValidationStageId.BACKEND_TESTS,
            ValidationStageId.GPU,
            ValidationStageId.INFERENCE,
            ValidationStageId.PERFORMANCE,
            ValidationStageId.EVIDENCE_MANIFEST,
            ValidationStageId.TRIAGE,
            ValidationStageId.REPORTING,
        ]
    )

    @field_validator(
        "drive_mount_root",
        "target_project_root",
        "evidence_root",
        "local_staging_root",
    )
    @classmethod
    def _check_abs_paths(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "path")
        return _normalize_path_str(value, field_name)

    @field_validator("isolated_database_url")
    @classmethod
    def _check_isolated_db(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("isolated_database_url must not be empty.")
        lowered = clean.replace("\\", "/").lower()
        if "ai_perf_intel.db" in lowered:
            raise ValueError(
                "isolated_database_url must never reference the persistent ai_perf_intel.db."
            )
        return clean

    @model_validator(mode="after")
    def _check_path_separation(self) -> ValidationProfileConfig:
        pairs = (
            (
                "agent_source.agent_root",
                self.agent_source.agent_root,
                "target_project_root",
                self.target_project_root,
            ),
            (
                "evidence_root",
                self.evidence_root,
                "target_project_root",
                self.target_project_root,
            ),
            (
                "local_staging_root",
                self.local_staging_root,
                "target_project_root",
                self.target_project_root,
            ),
            (
                "evidence_root",
                self.evidence_root,
                "agent_source.agent_root",
                self.agent_source.agent_root,
            ),
        )
        for name_a, path_a, name_b, path_b in pairs:
            if _paths_overlap(path_a, path_b):
                raise ValueError(
                    f"{name_a} ({path_a!r}) and {name_b} ({path_b!r}) must not overlap or nest."
                )

        if self.require_drive_mount:
            if not _paths_overlap(self.target_project_root, self.drive_mount_root):
                raise ValueError(
                    "When require_drive_mount=True, target_project_root must reside under "
                    f"drive_mount_root ({self.drive_mount_root!r})."
                )
            if not _paths_overlap(self.evidence_root, self.drive_mount_root):
                raise ValueError(
                    "When require_drive_mount=True, evidence_root must reside under "
                    f"drive_mount_root ({self.drive_mount_root!r})."
                )

        if (
            self.execution_mode == ExecutionMode.APPROVED_ACTIVE
            and not self.safety.allow_active_gpu_execution
        ):
            raise ValueError(
                "execution_mode='approved_active' requires safety.allow_active_gpu_execution=True."
            )

        return self
