"""Quality-gated optimization outcome finalization and prediction-error tracking."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.core.enums import (
    ConfigVerificationStatus,
    ExperimentOutcome,
    OptimizationDecision,
    OptimizationExperimentStatus,
    ProvenanceTag,
    QualityGateDecision,
    QualityStatus,
)
from app.data.models import (
    BenchmarkRun,
    ExperimentComparison,
    HardwareProfile,
    ModelSpec,
    OptimizationExperiment,
    OptimizationOutcome,
    OptimizationRecommendation,
    QualityEvaluation,
    Workload,
)
from app.experimentation.comparison import compare_benchmark_runs
from app.experimentation.quality import QualityGateThresholds, compare_quality_evaluations


def _snapshot_hardware(hw: HardwareProfile | None) -> dict[str, Any]:
    if hw is None:
        return {}
    return {
        "id": hw.id,
        "gpu_model": hw.gpu_model,
        "gpu_architecture": hw.gpu_architecture,
        "gpu_uuid": hw.gpu_uuid,
        "compute_capability": hw.compute_capability,
        "memory_type": hw.memory_type,
        "memory_capacity_gb": hw.memory_capacity_gb,
        "peak_memory_bandwidth_gbps": hw.peak_memory_bandwidth_gbps,
        "hardware_spec_provenance": hw.hardware_spec_provenance,
    }


def _snapshot_workload(wl: Workload | None) -> dict[str, Any]:
    if wl is None:
        return {}
    return {
        "id": wl.id,
        "workload_name": wl.workload_name,
        "workload_type": wl.workload_type,
        "prompt_length": wl.prompt_length,
        "output_length": wl.output_length,
        "arrival_rate_rps": wl.arrival_rate_rps,
        "concurrency": wl.concurrency,
        "seed": wl.seed,
        "cache_control": wl.cache_control,
    }


def _snapshot_model(ms: ModelSpec | None) -> dict[str, Any]:
    if ms is None:
        return {}
    return {
        "id": ms.id,
        "model_name": ms.model_name,
        "model_revision": ms.model_revision,
        "tokenizer_revision": ms.tokenizer_revision,
        "weight_dtype": ms.weight_dtype,
        "kv_dtype": ms.kv_dtype,
        "param_count_b": ms.param_count_b,
    }


def _compute_prediction_error(
    recommendation: OptimizationRecommendation | None,
    stat_comparison: dict[str, Any],
) -> dict[str, Any] | None:
    """Compare expected improvement direction against observed statistical summary."""
    if recommendation is None:
        return None
    return {
        "estimated_performance_impact": recommendation.estimated_performance_impact,
        "expected_direction": recommendation.expected_direction,
        "observed_performance_summary": stat_comparison.get("performance_summary"),
        "numeric_prediction_error": None,
        "note": (
            "No fabricated numeric percentage was predicted prior to the experiment; "
            "compare expected_direction qualitatively against observed_performance_summary."
        ),
    }


def _map_comparison_outcome(
    final_decision: OptimizationDecision,
    quality_status: QualityStatus,
) -> ExperimentOutcome:
    if final_decision == OptimizationDecision.OPTIMIZATION_ACCEPTED:
        assert quality_status == QualityStatus.VERIFIED
        return ExperimentOutcome.IMPROVED
    if final_decision == OptimizationDecision.QUALITY_REJECTED:
        return ExperimentOutcome.BLOCKED_BY_QUALITY
    if final_decision == OptimizationDecision.QUALITY_UNVERIFIED:
        return ExperimentOutcome.UNVERIFIED_QUALITY
    if final_decision == OptimizationDecision.PERFORMANCE_REGRESSED:
        return ExperimentOutcome.REGRESSED
    if final_decision == OptimizationDecision.NEUTRAL:
        return ExperimentOutcome.NEUTRAL
    return ExperimentOutcome.INCONCLUSIVE


def _decide_outcome(
    *,
    experiment: OptimizationExperiment,
    stat_comparison: dict[str, Any],
    quality_comparison: dict[str, Any],
) -> tuple[OptimizationDecision, QualityStatus, list[str]]:
    failure_reasons: list[str] = []
    q_status = QualityStatus(quality_comparison["quality_status"])
    gate_decision = QualityGateDecision(quality_comparison["gate_decision"])
    perf_summary = stat_comparison.get("performance_summary", "INCONCLUSIVE")

    if experiment.status == OptimizationExperimentStatus.FAILED.value:
        if experiment.failure_reason:
            failure_reasons.append(experiment.failure_reason)
        else:
            failure_reasons.append("Experiment marked FAILED.")
        return OptimizationDecision.EXPERIMENT_FAILED, q_status, failure_reasons

    if experiment.config_verification_status == ConfigVerificationStatus.MISMATCH.value:
        failure_reasons.append(
            "Observed candidate configuration does not match proposed configuration."
        )
        return OptimizationDecision.CONFIG_MISMATCH, q_status, failure_reasons

    if gate_decision == QualityGateDecision.QUALITY_REJECTED:
        failure_reasons.extend(quality_comparison.get("violations", []))
        return OptimizationDecision.QUALITY_REJECTED, QualityStatus.DEGRADED, failure_reasons

    if gate_decision == QualityGateDecision.QUALITY_UNVERIFIED:
        failure_reasons.extend(quality_comparison.get("violations", []))
        return OptimizationDecision.QUALITY_UNVERIFIED, QualityStatus.UNVERIFIED, failure_reasons

    if gate_decision == QualityGateDecision.QUALITY_INCONCLUSIVE:
        failure_reasons.extend(quality_comparison.get("warnings", []))
        failure_reasons.extend(quality_comparison.get("violations", []))
        return OptimizationDecision.INCONCLUSIVE, QualityStatus.INCONCLUSIVE, failure_reasons

    # Measured-only provenance invariant for OPTIMIZATION_ACCEPTED:
    # Degraded quality still triggers QUALITY_REJECTED above; non-MEASURED quality cannot
    # mark quality VERIFIED or support OPTIMIZATION_ACCEPTED.
    base_q_prov = quality_comparison.get("baseline_provenance")
    cand_q_prov = quality_comparison.get("candidate_provenance")
    if base_q_prov != ProvenanceTag.MEASURED.value or cand_q_prov != ProvenanceTag.MEASURED.value:
        failure_reasons.append(
            "Non-MEASURED quality evaluation provenance cannot support OPTIMIZATION_ACCEPTED "
            f"(baseline_quality={base_q_prov}, candidate_quality={cand_q_prov})."
        )
        return OptimizationDecision.QUALITY_UNVERIFIED, QualityStatus.UNVERIFIED, failure_reasons

    # Quality gate passed (MEASURED + VERIFIED) — now evaluate statistical performance.
    if perf_summary == "REGRESSED":
        failure_reasons.append("Candidate performance regressed on primary metrics.")
        return OptimizationDecision.PERFORMANCE_REGRESSED, QualityStatus.VERIFIED, failure_reasons

    if perf_summary == "IMPROVED" and stat_comparison.get("min_repetitions_met", False):
        ambiguous_metrics = list(stat_comparison.get("ambiguous_metrics") or [])
        if ambiguous_metrics:
            failure_reasons.append(
                "Ambiguous conflicting metric aliases cannot support OPTIMIZATION_ACCEPTED: "
                f"{', '.join(sorted(str(m) for m in ambiguous_metrics))}."
            )
            return OptimizationDecision.INCONCLUSIVE, QualityStatus.VERIFIED, failure_reasons
        stat_prov = stat_comparison.get("provenance")
        non_measured_metrics = {
            k: v.get("provenance")
            for k, v in (stat_comparison.get("metrics") or {}).items()
            if v.get("direction") != "unavailable"
            and v.get("provenance") != ProvenanceTag.MEASURED.value
        }
        if stat_prov != ProvenanceTag.MEASURED.value or non_measured_metrics:
            failure_reasons.append(
                "Non-MEASURED benchmark provenance cannot support OPTIMIZATION_ACCEPTED "
                f"(stat_comparison={stat_prov}, non_measured_metrics={non_measured_metrics})."
            )
            return OptimizationDecision.INCONCLUSIVE, QualityStatus.VERIFIED, failure_reasons
        return OptimizationDecision.OPTIMIZATION_ACCEPTED, QualityStatus.VERIFIED, []

    if perf_summary == "NEUTRAL":
        return OptimizationDecision.NEUTRAL, QualityStatus.VERIFIED, []

    # Mixed tradeoff, inconclusive stats, or insufficient repetitions.
    failure_reasons.extend(stat_comparison.get("warnings", []))
    if perf_summary == "MIXED_TRADEOFF":
        failure_reasons.append("Primary metrics show mixed improvements and regressions.")
    return OptimizationDecision.INCONCLUSIVE, QualityStatus.VERIFIED, failure_reasons


def resolve_experiment_run_ids(
    session: Session,
    experiment: OptimizationExperiment,
) -> tuple[list[str], list[str]]:
    """Resolve baseline and candidate run ID lists using repetition groups when present."""
    if experiment.baseline_repetition_group_id:
        base_rows = (
            session.query(BenchmarkRun)
            .filter_by(repetition_group_id=experiment.baseline_repetition_group_id)
            .order_by(BenchmarkRun.repetition_index.asc(), BenchmarkRun.id.asc())
            .all()
        )
        base_ids = [r.id for r in base_rows] or [experiment.baseline_run_id]
    else:
        base_ids = [experiment.baseline_run_id]

    if experiment.candidate_repetition_group_id:
        cand_rows = (
            session.query(BenchmarkRun)
            .filter_by(repetition_group_id=experiment.candidate_repetition_group_id)
            .order_by(BenchmarkRun.repetition_index.asc(), BenchmarkRun.id.asc())
            .all()
        )
        cand_ids = [r.id for r in cand_rows]
        if not cand_ids and experiment.candidate_run_id:
            cand_ids = [experiment.candidate_run_id]
    elif experiment.candidate_run_id:
        cand_ids = [experiment.candidate_run_id]
    else:
        cand_ids = []

    return base_ids, cand_ids


def finalize_optimization_outcome(
    session: Session,
    experiment: OptimizationExperiment,
    *,
    baseline_quality_eval: QualityEvaluation | None = None,
    candidate_quality_eval: QualityEvaluation | None = None,
    thresholds: QualityGateThresholds | None = None,
    stat_comparison: dict[str, Any] | None = None,
) -> OptimizationOutcome:
    """Compute, quality-gate, and persist an OptimizationOutcome + ExperimentComparison."""
    gate = thresholds or QualityGateThresholds()
    base_ids, cand_ids = resolve_experiment_run_ids(session, experiment)

    if stat_comparison is None:
        if experiment.status == OptimizationExperimentStatus.FAILED.value or not cand_ids:
            stat_comparison = {
                "baseline_run_ids": base_ids,
                "candidate_run_ids": cand_ids,
                "baseline_trial_count": len(base_ids),
                "candidate_trial_count": len(cand_ids),
                "min_repetitions_met": False,
                "performance_summary": "INCONCLUSIVE",
                "provenance": ProvenanceTag.UNAVAILABLE.value,
                "metrics": {},
                "warnings": ["Candidate benchmark runs unavailable for statistical comparison."],
            }
        else:
            stat_comparison = compare_benchmark_runs(
                session,
                baseline_run_ids=base_ids,
                candidate_run_ids=cand_ids,
            )

    quality_comparison = compare_quality_evaluations(
        baseline_quality_eval,
        candidate_quality_eval,
        thresholds=gate,
    )

    final_decision, q_status, failure_reasons = _decide_outcome(
        experiment=experiment,
        stat_comparison=stat_comparison,
        quality_comparison=quality_comparison,
    )

    # Persist ExperimentComparison when both baseline and candidate runs exist and are distinct.
    comparison_row: ExperimentComparison | None = None
    if experiment.candidate_run_id and experiment.candidate_run_id != experiment.baseline_run_id:
        bm = quality_comparison.get("baseline_metrics") or {}
        cm = quality_comparison.get("candidate_metrics") or {}
        deltas = quality_comparison.get("deltas") or {}
        comparison_row = ExperimentComparison(
            baseline_run_id=experiment.baseline_run_id,
            candidate_run_id=experiment.candidate_run_id,
            flag_diff_json=experiment.flag_diff_json,
            performance_delta_json=stat_comparison,
            quality_baseline=bm.get("task_accuracy"),
            quality_candidate=cm.get("task_accuracy"),
            quality_delta=deltas.get("task_accuracy"),
            quality_status=q_status.value,
            outcome=_map_comparison_outcome(final_decision, q_status).value,
        )
        session.add(comparison_row)
        session.flush()

    hardware = session.get(HardwareProfile, experiment.hardware_profile_id)
    workload = session.get(Workload, experiment.workload_id)
    model_spec = session.get(ModelSpec, experiment.model_spec_id)
    recommendation = (
        session.get(OptimizationRecommendation, experiment.recommendation_id)
        if experiment.recommendation_id
        else None
    )

    prediction_error = _compute_prediction_error(recommendation, stat_comparison)
    benchmark_results = {
        "baseline_run_ids": base_ids,
        "candidate_run_ids": cand_ids,
        "baseline_repetition_group_id": experiment.baseline_repetition_group_id,
        "candidate_repetition_group_id": experiment.candidate_repetition_group_id,
        "config_verification_status": experiment.config_verification_status,
        "config_verification_details": experiment.config_verification_details_json,
    }

    outcome = OptimizationOutcome(
        experiment_id=experiment.id,
        comparison_id=comparison_row.id if comparison_row else None,
        baseline_config_json=experiment.baseline_config_json,
        candidate_config_json=experiment.proposed_candidate_config_json,
        actual_applied_config_json=experiment.actual_applied_config_json,
        hardware_snapshot_json=_snapshot_hardware(hardware),
        workload_snapshot_json=_snapshot_workload(workload),
        model_snapshot_json=_snapshot_model(model_spec),
        benchmark_results_json=benchmark_results,
        statistical_comparison_json=stat_comparison,
        baseline_quality_eval_id=baseline_quality_eval.id if baseline_quality_eval else None,
        candidate_quality_eval_id=candidate_quality_eval.id if candidate_quality_eval else None,
        quality_comparison_json=quality_comparison,
        acceptance_thresholds_json=gate.model_dump(),
        quality_status=q_status.value,
        final_decision=final_decision.value,
        failure_reasons_json=failure_reasons,
        prediction_error_json=prediction_error,
        provenance=stat_comparison.get("provenance", ProvenanceTag.UNAVAILABLE.value),
    )
    session.add(outcome)
    if experiment.status != OptimizationExperimentStatus.FAILED.value:
        experiment.status = OptimizationExperimentStatus.COMPLETED.value
    session.commit()
    session.refresh(outcome)
    return outcome
