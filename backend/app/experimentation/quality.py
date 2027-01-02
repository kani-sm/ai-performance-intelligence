"""Deterministic quality evaluation, paired baseline/candidate comparison, and quality gates.

Rules (AGENTS.md Section 9):
- Never mark an optimization successful solely because throughput or latency improved.
- Do not claim a small deterministic dataset measures general model capability.
- When model-graded evaluation is attached, record evaluator model, version, prompt,
  settings, limitations, and cost where known — never treat an LLM judge as ground truth.
- Violating a configured quality threshold produces ``QUALITY_REJECTED``.
- Missing or incomplete quality evaluation produces ``QUALITY_UNVERIFIED``.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.enums import (
    ProvenanceTag,
    QualityEvaluationStatus,
    QualityGateDecision,
    QualityStatus,
)
from app.data.models import QualityEvaluation

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"
DEFAULT_DATASET_ID = "aipi_eval_v1"

_TYPE_MAP: dict[str, type | tuple[type, ...]] = {
    "str": str,
    "int": int,
    "float": (int, float),
    "bool": bool,
    "list": list,
    "dict": dict,
}


class ModelGradedEvaluatorMeta(BaseModel):
    """Mandatory audit metadata whenever model-graded (LLM-as-judge) evaluation is used."""

    model_config = ConfigDict(extra="forbid")

    evaluator_model: str = Field(min_length=1)
    evaluator_version: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    settings: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(
        default_factory=lambda: [
            "Model-graded scores are NOT unquestionable ground truth and may exhibit position, "
            "verbosity, or self-preference bias."
        ]
    )
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)


class QualityGateThresholds(BaseModel):
    """Configurable acceptance thresholds for candidate quality gating."""

    model_config = ConfigDict(extra="forbid")

    max_accuracy_regression: float = Field(default=0.02, ge=0.0, le=1.0)
    min_exact_match: float | None = Field(default=None, ge=0.0, le=1.0)
    min_token_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    min_json_validity: float = Field(default=0.95, ge=0.0, le=1.0)
    max_invalid_output_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    min_paired_samples: int = Field(default=10, ge=1)


def load_quality_dataset(dataset_id: str = DEFAULT_DATASET_ID) -> dict[str, Any]:
    """Load a versioned deterministic evaluation dataset from the packaged datasets dir."""
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", dataset_id):
        raise ValueError(f"Invalid dataset_id: {dataset_id!r}")
    path = (DATASETS_DIR / f"{dataset_id}.json").resolve()
    if path.parent != DATASETS_DIR.resolve() or not path.exists():
        raise FileNotFoundError(f"Quality dataset not found: {dataset_id}")
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    return cleaned.strip(".,;:!?\"'")


def _tokenize(text: str) -> list[str]:
    norm = _normalize_text(text)
    if not norm:
        return []
    return re.findall(r"[a-z0-9]+", norm)


def compute_exact_match(prediction: str, reference: str) -> float:
    """Return 1.0 when normalized prediction matches normalized reference, else 0.0."""
    return 1.0 if _normalize_text(prediction) == _normalize_text(reference) else 0.0


def compute_token_f1(prediction: str, reference: str) -> float:
    """Compute bag-of-tokens F1 score between prediction and reference."""
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    overlap = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def validate_json_output(raw_output: str, schema: dict[str, Any]) -> tuple[bool, bool, str | None]:
    """Validate structured JSON output against required key types and optional exact values.

    Returns ``(is_valid_json_schema, matches_exact_values, error_reason)``.
    """
    stripped = raw_output.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return False, False, f"invalid_json: {exc.msg}"

    if not isinstance(parsed, dict):
        return False, False, "json_root_not_object"

    required = schema.get("required", {})
    for key, type_name in required.items():
        if key not in parsed:
            return False, False, f"missing_key:{key}"
        val = parsed[key]
        if type_name == "int" and isinstance(val, bool):
            return False, False, f"wrong_type:{key}:bool_not_int"
        if type_name == "float" and isinstance(val, bool):
            return False, False, f"wrong_type:{key}:bool_not_float"
        expected_type = _TYPE_MAP.get(type_name)
        if expected_type is not None and not isinstance(val, expected_type):
            return False, False, f"wrong_type:{key}:expected_{type_name}"

    exact_values = schema.get("exact_values", {})
    exact_ok = all(parsed.get(k) == v for k, v in exact_values.items())
    return True, exact_ok, None if exact_ok else "value_mismatch"


def _ci95_mean(values: list[float]) -> list[float] | None:
    n = len(values)
    if n < 2:
        return None
    mean = statistics.fmean(values)
    std = statistics.stdev(values)
    hw = 1.959964 * (std / math.sqrt(n))
    return [round(mean - hw, 6), round(mean + hw, 6)]


def evaluate_outputs(
    *,
    dataset: dict[str, Any],
    outputs_by_item_id: dict[str, str | None],
    errors_by_item_id: dict[str, str] | None = None,
    evaluator_type: Literal["deterministic", "model_graded"] = "deterministic",
    evaluator_meta: ModelGradedEvaluatorMeta | None = None,
) -> dict[str, Any]:
    """Score real or synthetic model outputs deterministically against a dataset."""
    if evaluator_type == "model_graded" and evaluator_meta is None:
        raise ValueError(
            "evaluator_meta (model, version, prompt, settings, limitations) is required "
            "for model_graded evaluations."
        )

    errors_map = errors_by_item_id or {}
    items = dataset.get("items", [])
    item_results: list[dict[str, Any]] = []

    em_scores: list[float] = []
    f1_scores: list[float] = []
    acc_scores: list[float] = []
    json_valid_scores: list[float] = []
    completed_count = 0
    invalid_count = 0

    for item in items:
        item_id = item["item_id"]
        task_type = item["task_type"]
        raw_out = outputs_by_item_id.get(item_id)
        err = errors_map.get(item_id)

        if err is not None or raw_out is None or not str(raw_out).strip():
            invalid_count += 1
            acc_scores.append(0.0)
            if task_type == "structured_json":
                json_valid_scores.append(0.0)
            elif task_type in {"qa_reference", "exact_match", "short_factual"}:
                em_scores.append(0.0)
                f1_scores.append(0.0)
            item_results.append(
                {
                    "item_id": item_id,
                    "task_type": task_type,
                    "completed": False,
                    "valid": False,
                    "score": 0.0,
                    "error": err or "empty_output",
                }
            )
            continue

        completed_count += 1
        out_str = str(raw_out)

        if task_type == "structured_json":
            is_valid, exact_ok, json_err = validate_json_output(
                out_str, item.get("json_schema", {})
            )
            json_valid_scores.append(1.0 if is_valid else 0.0)
            score = 1.0 if (is_valid and exact_ok) else 0.0
            acc_scores.append(score)
            if not is_valid:
                invalid_count += 1
            item_results.append(
                {
                    "item_id": item_id,
                    "task_type": task_type,
                    "completed": True,
                    "valid": is_valid,
                    "json_valid": is_valid,
                    "exact_match": 1.0 if (is_valid and exact_ok) else 0.0,
                    "score": score,
                    "error": json_err,
                }
            )
        elif task_type == "classification":
            norm = _normalize_text(out_str).upper()
            allowed = [lbl.upper() for lbl in item.get("allowed_labels", [])]
            is_valid = (not allowed) or (norm in allowed)
            if not is_valid:
                invalid_count += 1
            ref = str(item["reference_answer"]).upper()
            score = 1.0 if norm == ref else 0.0
            acc_scores.append(score)
            item_results.append(
                {
                    "item_id": item_id,
                    "task_type": task_type,
                    "completed": True,
                    "valid": is_valid,
                    "score": score,
                    "error": None if is_valid else "invalid_label",
                }
            )
        else:
            ref = str(item["reference_answer"])
            em = compute_exact_match(out_str, ref)
            f1 = compute_token_f1(out_str, ref)
            em_scores.append(em)
            f1_scores.append(f1)
            acc_scores.append(em)
            item_results.append(
                {
                    "item_id": item_id,
                    "task_type": task_type,
                    "completed": True,
                    "valid": True,
                    "exact_match": em,
                    "token_f1": round(f1, 6),
                    "score": em,
                    "error": None,
                }
            )

    total = len(items)
    metrics: dict[str, Any] = {
        "sample_count": total,
        "exact_match": round(statistics.fmean(em_scores), 6) if em_scores else None,
        "token_f1": round(statistics.fmean(f1_scores), 6) if f1_scores else None,
        "task_accuracy": round(statistics.fmean(acc_scores), 6) if acc_scores else None,
        "task_accuracy_ci95": _ci95_mean(acc_scores),
        "json_validity": (
            round(statistics.fmean(json_valid_scores), 6) if json_valid_scores else None
        ),
        "completion_rate": round(completed_count / total, 6) if total > 0 else None,
        "invalid_output_rate": round(invalid_count / total, 6) if total > 0 else None,
        "dataset_limitations": dataset.get("limitations", []),
    }
    if evaluator_meta is not None:
        metrics["evaluator_caveat"] = (
            "Model-graded score recorded for supplementary inspection only; "
            "not treated as unquestionable ground truth."
        )

    return {
        "sample_count": total,
        "metrics": metrics,
        "item_results": item_results,
    }


def compare_quality_evaluations(
    baseline_eval: QualityEvaluation | None,
    candidate_eval: QualityEvaluation | None,
    *,
    thresholds: QualityGateThresholds | None = None,
) -> dict[str, Any]:
    """Run paired baseline-vs-candidate quality comparison and apply quality gates."""
    gate = thresholds or QualityGateThresholds()

    if baseline_eval is None or candidate_eval is None:
        return {
            "quality_status": QualityStatus.UNVERIFIED.value,
            "gate_decision": QualityGateDecision.QUALITY_UNVERIFIED.value,
            "violations": ["Missing baseline or candidate quality evaluation."],
            "warnings": [],
            "paired_sample_count": 0,
            "baseline_metrics": baseline_eval.metrics_json if baseline_eval else None,
            "candidate_metrics": candidate_eval.metrics_json if candidate_eval else None,
            "deltas": {},
            "thresholds": gate.model_dump(),
        }

    if (
        baseline_eval.status != QualityEvaluationStatus.COMPLETED.value
        or candidate_eval.status != QualityEvaluationStatus.COMPLETED.value
    ):
        return {
            "quality_status": QualityStatus.UNVERIFIED.value,
            "gate_decision": QualityGateDecision.QUALITY_UNVERIFIED.value,
            "violations": [
                "Quality evaluation status is not COMPLETED "
                f"(baseline={baseline_eval.status}, candidate={candidate_eval.status})."
            ],
            "warnings": [],
            "paired_sample_count": 0,
            "baseline_metrics": baseline_eval.metrics_json,
            "candidate_metrics": candidate_eval.metrics_json,
            "deltas": {},
            "thresholds": gate.model_dump(),
        }

    mismatches: list[str] = []
    if baseline_eval.dataset_id != candidate_eval.dataset_id:
        mismatches.append("dataset_id")
    if baseline_eval.dataset_version != candidate_eval.dataset_version:
        mismatches.append("dataset_version")
    if baseline_eval.prompt_template_id != candidate_eval.prompt_template_id:
        mismatches.append("prompt_template_id")
    if baseline_eval.sampling_params_json != candidate_eval.sampling_params_json:
        mismatches.append("sampling_params")
    if mismatches:
        return {
            "quality_status": QualityStatus.INCONCLUSIVE.value,
            "gate_decision": QualityGateDecision.QUALITY_INCONCLUSIVE.value,
            "violations": [
                f"Baseline and candidate quality evaluations are not comparable; mismatched: "
                f"{', '.join(mismatches)}."
            ],
            "warnings": [],
            "paired_sample_count": 0,
            "baseline_metrics": baseline_eval.metrics_json,
            "candidate_metrics": candidate_eval.metrics_json,
            "deltas": {},
            "thresholds": gate.model_dump(),
        }

    # Paired item-level score differences.
    b_by_id = {r["item_id"]: r for r in baseline_eval.item_results_json}
    c_by_id = {r["item_id"]: r for r in candidate_eval.item_results_json}
    shared_ids = sorted(set(b_by_id.keys()) & set(c_by_id.keys()))
    paired_diffs = [
        float(c_by_id[iid].get("score", 0.0)) - float(b_by_id[iid].get("score", 0.0))
        for iid in shared_ids
    ]
    n_paired = len(paired_diffs)
    paired_delta_mean = statistics.fmean(paired_diffs) if paired_diffs else None
    paired_delta_ci95 = _ci95_mean(paired_diffs) if len(paired_diffs) >= 2 else None

    bm = baseline_eval.metrics_json
    cm = candidate_eval.metrics_json

    def _delta(key: str) -> float | None:
        bv, cv = bm.get(key), cm.get(key)
        if bv is None or cv is None:
            return None
        return round(float(cv) - float(bv), 6)

    deltas = {
        "task_accuracy": _delta("task_accuracy"),
        "exact_match": _delta("exact_match"),
        "token_f1": _delta("token_f1"),
        "json_validity": _delta("json_validity"),
        "completion_rate": _delta("completion_rate"),
        "invalid_output_rate": _delta("invalid_output_rate"),
        "paired_score_delta_mean": round(paired_delta_mean, 6)
        if paired_delta_mean is not None
        else None,
        "paired_score_delta_ci95": paired_delta_ci95,
    }

    violations: list[str] = []
    warnings: list[str] = []

    if (
        baseline_eval.provenance == ProvenanceTag.UNAVAILABLE.value
        or candidate_eval.provenance == ProvenanceTag.UNAVAILABLE.value
    ):
        return {
            "quality_status": QualityStatus.UNVERIFIED.value,
            "gate_decision": QualityGateDecision.QUALITY_UNVERIFIED.value,
            "baseline_provenance": baseline_eval.provenance,
            "candidate_provenance": candidate_eval.provenance,
            "violations": ["Quality evaluation provenance is UNAVAILABLE."],
            "warnings": warnings,
            "paired_sample_count": n_paired,
            "baseline_metrics": bm,
            "candidate_metrics": cm,
            "deltas": deltas,
            "thresholds": gate.model_dump(),
        }

    if n_paired < gate.min_paired_samples:
        warnings.append(
            f"Paired sample count ({n_paired}) is below min_paired_samples "
            f"({gate.min_paired_samples}); small sample cannot establish general model quality."
        )

    if deltas["task_accuracy"] is not None and deltas["task_accuracy"] < (
        -gate.max_accuracy_regression
    ):
        violations.append(
            f"task_accuracy regression ({deltas['task_accuracy']:+.4f}) exceeds "
            f"max_accuracy_regression ({-gate.max_accuracy_regression:.4f})."
        )
    if (
        gate.min_exact_match is not None
        and cm.get("exact_match") is not None
        and float(cm["exact_match"]) < gate.min_exact_match
    ):
        violations.append(
            f"candidate exact_match ({cm['exact_match']}) below min_exact_match "
            f"({gate.min_exact_match})."
        )
    if (
        gate.min_token_f1 is not None
        and cm.get("token_f1") is not None
        and float(cm["token_f1"]) < gate.min_token_f1
    ):
        violations.append(
            f"candidate token_f1 ({cm['token_f1']}) below min_token_f1 ({gate.min_token_f1})."
        )
    if cm.get("json_validity") is not None and float(cm["json_validity"]) < gate.min_json_validity:
        violations.append(
            f"candidate json_validity ({cm['json_validity']}) below min_json_validity "
            f"({gate.min_json_validity})."
        )
    if (
        cm.get("invalid_output_rate") is not None
        and float(cm["invalid_output_rate"]) > gate.max_invalid_output_rate
    ):
        violations.append(
            f"candidate invalid_output_rate ({cm['invalid_output_rate']}) exceeds "
            f"max_invalid_output_rate ({gate.max_invalid_output_rate})."
        )

    if violations:
        q_status = QualityStatus.DEGRADED.value
        decision = QualityGateDecision.QUALITY_REJECTED.value
    elif n_paired < gate.min_paired_samples:
        q_status = QualityStatus.INCONCLUSIVE.value
        decision = QualityGateDecision.QUALITY_INCONCLUSIVE.value
    else:
        q_status = QualityStatus.VERIFIED.value
        decision = QualityGateDecision.QUALITY_PASS.value

    if candidate_eval.quantization_method and not candidate_eval.model_artifact:
        warnings.append("Quantized candidate recorded without exact model_artifact identifier.")

    return {
        "quality_status": q_status,
        "gate_decision": decision,
        "baseline_provenance": baseline_eval.provenance,
        "candidate_provenance": candidate_eval.provenance,
        "violations": violations,
        "warnings": warnings,
        "paired_sample_count": n_paired,
        "baseline_metrics": bm,
        "candidate_metrics": cm,
        "deltas": deltas,
        "thresholds": gate.model_dump(),
        "quantization_audit": {
            "baseline_model_revision": baseline_eval.model_revision,
            "candidate_model_revision": candidate_eval.model_revision,
            "candidate_quantization_method": candidate_eval.quantization_method,
            "candidate_model_artifact": candidate_eval.model_artifact,
        },
    }
