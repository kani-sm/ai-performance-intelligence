"""Per-run execution profile and approval-gate contracts for live validation."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ExecutionProfileMode(StrEnum):
    """Explicit separation between default static validation and per-run live execution."""

    STATIC_VALIDATION = "static_validation"
    APPROVED_LIVE_VALIDATION = "approved_live_validation"


class LiveExecutionApproval(BaseModel):
    """Single-run, non-persistent approval token bound to one run_id and target snapshot."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1, max_length=128)
    approved_by: str = Field(min_length=1, max_length=128)
    approved_at: datetime
    scope: str = Field(min_length=1, max_length=512)
    target_project_digest: str = Field(min_length=64, max_length=64)
    explicit_confirmation: bool

    @field_validator("approved_at")
    @classmethod
    def _check_tz_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("approved_at must be timezone-aware.")
        return value


class LiveExecutionPlan(BaseModel):
    """Validated, non-executing plan describing an approved live validation run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    approved: bool
    profile_mode: ExecutionProfileMode
    executed: bool = False
    blocking_reasons: list[str] = Field(default_factory=list)
    planned_commands: list[list[str]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


def verify_live_execution_approval(
    *,
    profile_mode: ExecutionProfileMode,
    run_id: str,
    target_project_digest: str,
    approval: LiveExecutionApproval | None,
) -> LiveExecutionPlan:
    """Verify per-run approval strictly; never assumes prior-run or static-mode approval."""
    if profile_mode == ExecutionProfileMode.STATIC_VALIDATION:
        return LiveExecutionPlan(
            run_id=run_id,
            approved=False,
            profile_mode=profile_mode,
            executed=False,
            blocking_reasons=["static_validation_forbids_live_workloads"],
        )

    reasons: list[str] = []
    if approval is None:
        reasons.append("missing_per_run_live_execution_approval")
    else:
        if not approval.explicit_confirmation:
            reasons.append("explicit_confirmation_is_false")
        if approval.run_id != run_id:
            reasons.append(
                f"approval_run_id_mismatch:expected={run_id},got={approval.run_id}"
            )
        if approval.target_project_digest.lower() != target_project_digest.lower():
            reasons.append("approval_target_project_digest_mismatch")

    return LiveExecutionPlan(
        run_id=run_id,
        approved=len(reasons) == 0,
        profile_mode=profile_mode,
        executed=False,
        blocking_reasons=reasons,
        metadata=(
            {
                "approved_by": approval.approved_by,
                "approved_at": approval.approved_at.isoformat(),
                "scope": approval.scope,
            }
            if approval is not None and not reasons
            else {}
        ),
    )
