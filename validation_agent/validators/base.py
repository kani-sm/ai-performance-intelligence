"""Shared validator context and protocol for AIPI Validation Agent validators."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from validation_agent.config.schema import ValidationProfileConfig
from validation_agent.evidence.collector import EvidenceCollector
from validation_agent.orchestrator.contracts import StageResult, ValidationStageId
from validation_agent.orchestrator.safety import SafeSubprocessRunner, WriteFence


@dataclass(slots=True)
class ValidatorContext:
    """Immutable runtime context passed into each read-only validator."""

    profile: ValidationProfileConfig
    target_project_root: Path
    staging_run_dir: Path
    evidence_collector: EvidenceCollector
    write_fence: WriteFence
    runner: SafeSubprocessRunner
    python_executable: str = field(default_factory=lambda: sys.executable)


class Validator(Protocol):
    """Protocol implemented by all validation_agent validators."""

    stage_id: ValidationStageId

    def run(self, context: ValidatorContext) -> StageResult:
        """Execute read-only validation and return a structured StageResult."""
        ...
