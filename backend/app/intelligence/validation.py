"""Disjoint calibration vs. held-out validation runner for diagnostic rules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.intelligence.rules import DiagnosticAssessment

RuleEvaluator = Callable[[Session, str], DiagnosticAssessment]


class RuleValidationReport(BaseModel):
    """Structured summary of rule evaluation across strictly disjoint splits."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str
    calibration_run_ids: list[str]
    held_out_run_ids: list[str]
    calibration_outcomes: dict[str, str]
    held_out_outcomes: dict[str, str]
    validation_status: Literal["VALIDATED_PARTIAL", "INCONCLUSIVE", "FAILED_VALIDATION"]
    limitations: list[str] = Field(default_factory=list)


def validate_rule_on_splits(
    session: Session,
    *,
    rule_id: str,
    evaluator: RuleEvaluator,
    calibration_run_ids: Sequence[str],
    held_out_run_ids: Sequence[str],
    expected_held_out_statuses: dict[str, set[str]] | None = None,
) -> RuleValidationReport:
    """Evaluate a rule on strictly disjoint calibration and held-out benchmark runs.

    Raises ``ValueError`` if any run ID appears in both splits.
    """
    overlap = set(calibration_run_ids) & set(held_out_run_ids)
    if overlap:
        raise ValueError(
            f"Calibration and held-out splits must be disjoint; overlapping IDs: {sorted(overlap)}"
        )
    if not held_out_run_ids:
        raise ValueError("held_out_run_ids must be non-empty")

    cal_outcomes = {
        rid: evaluator(session, rid).finding.status.value for rid in calibration_run_ids
    }
    held_outcomes = {rid: evaluator(session, rid).finding.status.value for rid in held_out_run_ids}

    limitations: list[str] = []
    if len(calibration_run_ids) < 3 or len(held_out_run_ids) < 3:
        limitations.append(
            f"Small-sample limitation: calibration n={len(calibration_run_ids)}, "
            f"held-out n={len(held_out_run_ids)}; do not treat as universal thresholds."
        )

    if expected_held_out_statuses:
        mismatches = [
            rid
            for rid, allowed in expected_held_out_statuses.items()
            if rid in held_outcomes and held_outcomes[rid] not in allowed
        ]
        if mismatches:
            status: Literal["VALIDATED_PARTIAL", "INCONCLUSIVE", "FAILED_VALIDATION"] = (
                "FAILED_VALIDATION"
            )
            limitations.append(f"Held-out mismatches on: {', '.join(mismatches)}.")
        elif all(v == "INSUFFICIENT_EVIDENCE" for v in held_outcomes.values()):
            status = "INCONCLUSIVE"
        else:
            status = "VALIDATED_PARTIAL"
    elif all(v == "INSUFFICIENT_EVIDENCE" for v in held_outcomes.values()):
        status = "INCONCLUSIVE"
    else:
        status = "VALIDATED_PARTIAL"

    return RuleValidationReport(
        rule_id=rule_id,
        calibration_run_ids=list(calibration_run_ids),
        held_out_run_ids=list(held_out_run_ids),
        calibration_outcomes=cal_outcomes,
        held_out_outcomes=held_outcomes,
        validation_status=status,
        limitations=limitations,
    )
