"""Versioned REST API endpoints for recommendations, experiments, quality, and outcomes."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.schemas.catalog import PageResponse
from app.api.schemas.optimization import (
    AttachCandidateRequest,
    CreateOptimizationExperimentRequest,
    CreateQualityEvaluationRequest,
    ExportModeRequest,
    FinalizeOutcomeRequest,
    GenerateRecommendationsRequest,
    MarkExperimentFailedRequest,
    ValidateConfigRequest,
)
from app.core.enums import (
    OptimizationExperimentStatus,
    QualityEvaluationStatus,
    RecommendationStatus,
)
from app.data.database import get_db
from app.data.models import (
    BenchmarkRun,
    HardwareProfile,
    ModelSpec,
    OptimizationExperiment,
    OptimizationOutcome,
    OptimizationRecommendation,
    QualityEvaluation,
)
from app.data.schemas import (
    OptimizationExperimentRead,
    OptimizationOutcomeRead,
    OptimizationRecommendationRead,
    QualityEvaluationRead,
)
from app.experimentation.capability_registry import ConfigValidationResult, validate_vllm_config
from app.experimentation.comparison import compare_benchmark_runs
from app.experimentation.export_mode import (
    compute_flag_diff,
    generate_export_artifact,
    parse_vllm_command_flags,
    verify_applied_config,
)
from app.experimentation.outcomes import finalize_optimization_outcome, resolve_experiment_run_ids
from app.experimentation.quality import evaluate_outputs, load_quality_dataset
from app.experimentation.recommendations import generate_recommendations_for_findings

router = APIRouter(tags=["optimization"])


@router.post(
    "/recommendations/generate",
    response_model=list[OptimizationRecommendationRead],
    status_code=status.HTTP_201_CREATED,
    summary="Generate hardware-aware recommendations from persisted BottleneckFinding IDs",
)
def generate_recommendations(
    payload: GenerateRecommendationsRequest,
    db: Session = Depends(get_db),
) -> list[OptimizationRecommendationRead]:
    try:
        rows = generate_recommendations_for_findings(
            db,
            payload.finding_ids,
            available_gpu_count=payload.available_gpu_count,
            persist=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return [OptimizationRecommendationRead.model_validate(r) for r in rows]


@router.get(
    "/recommendations",
    response_model=PageResponse[OptimizationRecommendationRead],
    summary="List persisted optimization recommendations",
)
def list_recommendations(
    baseline_benchmark_id: str | None = Query(default=None),
    rec_status: RecommendationStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PageResponse[OptimizationRecommendationRead]:
    query = db.query(OptimizationRecommendation)
    if baseline_benchmark_id is not None:
        query = query.filter(
            OptimizationRecommendation.baseline_benchmark_id == baseline_benchmark_id
        )
    if rec_status is not None:
        query = query.filter(OptimizationRecommendation.status == rec_status.value)
    total = query.count()
    rows = (
        query.order_by(
            OptimizationRecommendation.created_at.desc(), OptimizationRecommendation.id.asc()
        )
        .limit(limit)
        .offset(offset)
        .all()
    )
    return PageResponse(
        items=[OptimizationRecommendationRead.model_validate(r) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/recommendations/{recommendation_id}",
    response_model=OptimizationRecommendationRead,
    summary="Get optimization recommendation detail",
)
def get_recommendation(
    recommendation_id: str,
    db: Session = Depends(get_db),
) -> OptimizationRecommendationRead:
    row = db.get(OptimizationRecommendation, recommendation_id)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Recommendation not found: {recommendation_id}",
        )
    return OptimizationRecommendationRead.model_validate(row)


@router.post(
    "/config/validate",
    response_model=ConfigValidationResult,
    summary="Validate a candidate vLLM configuration against capability registry",
)
def validate_config(
    payload: ValidateConfigRequest,
    db: Session = Depends(get_db),
) -> ConfigValidationResult:
    hardware = (
        db.get(HardwareProfile, payload.hardware_profile_id)
        if payload.hardware_profile_id
        else None
    )
    model_spec = db.get(ModelSpec, payload.model_spec_id) if payload.model_spec_id else None
    if payload.hardware_profile_id and hardware is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"HardwareProfile not found: {payload.hardware_profile_id}",
        )
    if payload.model_spec_id and model_spec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"ModelSpec not found: {payload.model_spec_id}",
        )
    return validate_vllm_config(
        payload.config,
        hardware=hardware,
        model_spec=model_spec,
        vllm_version=payload.vllm_version,
        available_gpu_count=payload.available_gpu_count,
    )


@router.post(
    "/experiments",
    response_model=OptimizationExperimentRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create an optimization experiment from a baseline run",
)
def create_optimization_experiment(
    payload: CreateOptimizationExperimentRequest,
    db: Session = Depends(get_db),
) -> OptimizationExperimentRead:
    baseline_run = db.get(BenchmarkRun, payload.baseline_run_id)
    if baseline_run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Baseline BenchmarkRun not found: {payload.baseline_run_id}",
        )

    rec: OptimizationRecommendation | None = None
    candidate_delta = dict(payload.candidate_config)
    if payload.recommendation_id:
        rec = db.get(OptimizationRecommendation, payload.recommendation_id)
        if rec is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Recommendation not found: {payload.recommendation_id}",
            )
        if not candidate_delta:
            candidate_delta = dict(rec.suggested_config_change_json)

    baseline_cfg = dict(payload.baseline_config)
    if not baseline_cfg and baseline_run.full_vllm_launch_command:
        baseline_cfg = parse_vllm_command_flags(baseline_run.full_vllm_launch_command)

    merged_candidate = {**baseline_cfg, **candidate_delta}
    flag_diff = compute_flag_diff(baseline_cfg, merged_candidate)

    experiment = OptimizationExperiment(
        name=payload.name,
        recommendation_id=rec.id if rec else None,
        baseline_run_id=baseline_run.id,
        baseline_repetition_group_id=(
            payload.baseline_repetition_group_id or baseline_run.repetition_group_id
        ),
        workload_id=baseline_run.workload_id,
        model_spec_id=baseline_run.model_spec_id,
        hardware_profile_id=baseline_run.hardware_profile_id,
        baseline_config_json=baseline_cfg,
        proposed_candidate_config_json=merged_candidate,
        flag_diff_json=flag_diff,
        changed_dimensions_count=flag_diff["changed_dimensions_count"],
        status=OptimizationExperimentStatus.DRAFT.value,
    )
    db.add(experiment)
    db.commit()
    db.refresh(experiment)
    return OptimizationExperimentRead.model_validate(experiment)


@router.get(
    "/experiments/optimization",
    response_model=PageResponse[OptimizationExperimentRead],
    summary="List optimization experiments",
)
def list_optimization_experiments(
    exp_status: OptimizationExperimentStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PageResponse[OptimizationExperimentRead]:
    query = db.query(OptimizationExperiment)
    if exp_status is not None:
        query = query.filter(OptimizationExperiment.status == exp_status.value)
    total = query.count()
    rows = (
        query.order_by(OptimizationExperiment.created_at.desc(), OptimizationExperiment.id.asc())
        .limit(limit)
        .offset(offset)
        .all()
    )
    return PageResponse(
        items=[OptimizationExperimentRead.model_validate(r) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/experiments/optimization/{experiment_id}",
    response_model=OptimizationExperimentRead,
    summary="Get optimization experiment detail",
)
def get_optimization_experiment(
    experiment_id: str,
    db: Session = Depends(get_db),
) -> OptimizationExperimentRead:
    exp = db.get(OptimizationExperiment, experiment_id)
    if exp is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"OptimizationExperiment not found: {experiment_id}",
        )
    return OptimizationExperimentRead.model_validate(exp)


@router.post(
    "/experiments/optimization/{experiment_id}/export",
    summary="Generate Export Mode launch command and compatibility report (no server restart)",
)
def export_experiment_artifact(
    experiment_id: str,
    payload: ExportModeRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    exp = db.get(OptimizationExperiment, experiment_id)
    if exp is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"OptimizationExperiment not found: {experiment_id}",
        )
    baseline_run = db.get(BenchmarkRun, exp.baseline_run_id)
    assert baseline_run is not None
    model_spec = db.get(ModelSpec, exp.model_spec_id)
    hardware = db.get(HardwareProfile, exp.hardware_profile_id)

    artifact = generate_export_artifact(
        baseline_run=baseline_run,
        model_spec=model_spec,
        hardware=hardware,
        baseline_config=exp.baseline_config_json,
        candidate_config_delta=exp.proposed_candidate_config_json,
        host=payload.host,
        candidate_port=payload.candidate_port,
        available_gpu_count=payload.available_gpu_count,
    )
    exp.export_artifact_json = artifact
    exp.status = OptimizationExperimentStatus.EXPORTED.value
    if exp.recommendation_id:
        rec = db.get(OptimizationRecommendation, exp.recommendation_id)
        if rec is not None and rec.status == RecommendationStatus.PROPOSED.value:
            rec.status = RecommendationStatus.EXPORTED.value
    db.commit()
    return artifact


@router.post(
    "/experiments/optimization/{experiment_id}/attach-candidate",
    response_model=OptimizationExperimentRead,
    summary="Attach a user-executed candidate BenchmarkRun and verify applied configuration",
)
def attach_candidate_run(
    experiment_id: str,
    payload: AttachCandidateRequest,
    db: Session = Depends(get_db),
) -> OptimizationExperimentRead:
    exp = db.get(OptimizationExperiment, experiment_id)
    if exp is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"OptimizationExperiment not found: {experiment_id}",
        )
    cand_run = db.get(BenchmarkRun, payload.candidate_run_id)
    if cand_run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Candidate BenchmarkRun not found: {payload.candidate_run_id}",
        )
    if cand_run.id == exp.baseline_run_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Candidate BenchmarkRun must be distinct from baseline BenchmarkRun.",
        )

    obs_cmd = payload.observed_launch_command or cand_run.full_vllm_launch_command
    verification = verify_applied_config(
        exp.proposed_candidate_config_json,
        observed_config=payload.observed_config,
        observed_launch_command=obs_cmd,
    )
    exp.candidate_run_id = cand_run.id
    exp.candidate_repetition_group_id = (
        payload.candidate_repetition_group_id or cand_run.repetition_group_id
    )
    exp.actual_applied_config_json = (
        payload.observed_config
        if payload.observed_config is not None
        else parse_vllm_command_flags(obs_cmd) or None
    )
    exp.config_verification_status = verification["verification_status"]
    exp.config_verification_details_json = verification
    exp.status = OptimizationExperimentStatus.CANDIDATE_ATTACHED.value
    db.commit()
    db.refresh(exp)
    return OptimizationExperimentRead.model_validate(exp)


@router.post(
    "/experiments/optimization/{experiment_id}/fail",
    response_model=OptimizationExperimentRead,
    summary="Mark an optimization experiment as FAILED with an explicit reason",
)
def mark_experiment_failed(
    experiment_id: str,
    payload: MarkExperimentFailedRequest,
    db: Session = Depends(get_db),
) -> OptimizationExperimentRead:
    exp = db.get(OptimizationExperiment, experiment_id)
    if exp is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"OptimizationExperiment not found: {experiment_id}",
        )
    exp.status = OptimizationExperimentStatus.FAILED.value
    exp.failure_reason = payload.failure_reason
    db.commit()
    db.refresh(exp)
    return OptimizationExperimentRead.model_validate(exp)


@router.post(
    "/experiments/optimization/{experiment_id}/compare",
    summary="Run independent trial-level statistical comparison between baseline and candidate",
)
def compare_experiment(
    experiment_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    exp = db.get(OptimizationExperiment, experiment_id)
    if exp is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"OptimizationExperiment not found: {experiment_id}",
        )
    base_ids, cand_ids = resolve_experiment_run_ids(db, exp)
    if not cand_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Attach a candidate BenchmarkRun before running comparison.",
        )
    try:
        result = compare_benchmark_runs(db, baseline_run_ids=base_ids, candidate_run_ids=cand_ids)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    exp.status = OptimizationExperimentStatus.COMPARED.value
    db.commit()
    return result


@router.get(
    "/quality/datasets/{dataset_id}",
    summary="Load a versioned deterministic quality evaluation dataset",
)
def get_quality_dataset(dataset_id: str) -> dict[str, Any]:
    try:
        return load_quality_dataset(dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/quality/evaluations",
    response_model=QualityEvaluationRead,
    status_code=status.HTTP_201_CREATED,
    summary="Evaluate baseline or candidate outputs against a deterministic dataset",
)
def create_quality_evaluation(
    payload: CreateQualityEvaluationRequest,
    db: Session = Depends(get_db),
) -> QualityEvaluationRead:
    if payload.experiment_id and db.get(OptimizationExperiment, payload.experiment_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"OptimizationExperiment not found: {payload.experiment_id}",
        )
    if payload.benchmark_run_id and db.get(BenchmarkRun, payload.benchmark_run_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"BenchmarkRun not found: {payload.benchmark_run_id}",
        )
    try:
        dataset = load_quality_dataset(payload.dataset_id)
        scored = evaluate_outputs(
            dataset=dataset,
            outputs_by_item_id=payload.outputs_by_item_id,
            errors_by_item_id=payload.errors_by_item_id,
            evaluator_type=payload.evaluator_type,
            evaluator_meta=payload.evaluator_metadata,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    eval_row = QualityEvaluation(
        experiment_id=payload.experiment_id,
        benchmark_run_id=payload.benchmark_run_id,
        role=payload.role,
        dataset_id=dataset["dataset_id"],
        dataset_version=dataset["version"],
        prompt_template_id=dataset["prompt_template_id"],
        sampling_params_json=payload.sampling_params,
        model_revision=payload.model_revision,
        quantization_method=payload.quantization_method,
        model_artifact=payload.model_artifact,
        evaluator_type=payload.evaluator_type,
        evaluator_metadata_json=(
            payload.evaluator_metadata.model_dump() if payload.evaluator_metadata else None
        ),
        sample_count=scored["sample_count"],
        metrics_json=scored["metrics"],
        item_results_json=scored["item_results"],
        provenance=payload.provenance.value,
        status=QualityEvaluationStatus.COMPLETED.value,
    )
    db.add(eval_row)
    db.commit()
    db.refresh(eval_row)
    return QualityEvaluationRead.model_validate(eval_row)


@router.post(
    "/experiments/optimization/{experiment_id}/outcome",
    response_model=OptimizationOutcomeRead,
    status_code=status.HTTP_201_CREATED,
    summary="Apply quality gates and persist final OptimizationOutcome",
)
def finalize_outcome(
    experiment_id: str,
    payload: FinalizeOutcomeRequest,
    db: Session = Depends(get_db),
) -> OptimizationOutcomeRead:
    exp = db.get(OptimizationExperiment, experiment_id)
    if exp is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"OptimizationExperiment not found: {experiment_id}",
        )
    base_eval = (
        db.get(QualityEvaluation, payload.baseline_quality_eval_id)
        if payload.baseline_quality_eval_id
        else None
    )
    cand_eval = (
        db.get(QualityEvaluation, payload.candidate_quality_eval_id)
        if payload.candidate_quality_eval_id
        else None
    )
    if payload.baseline_quality_eval_id and base_eval is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Baseline QualityEvaluation not found: {payload.baseline_quality_eval_id}",
        )
    if payload.candidate_quality_eval_id and cand_eval is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Candidate QualityEvaluation not found: {payload.candidate_quality_eval_id}",
        )

    outcome = finalize_optimization_outcome(
        db,
        exp,
        baseline_quality_eval=base_eval,
        candidate_quality_eval=cand_eval,
        thresholds=payload.thresholds,
    )
    return OptimizationOutcomeRead.model_validate(outcome)


@router.get(
    "/outcomes",
    response_model=PageResponse[OptimizationOutcomeRead],
    summary="List persisted optimization outcomes",
)
def list_outcomes(
    experiment_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PageResponse[OptimizationOutcomeRead]:
    query = db.query(OptimizationOutcome)
    if experiment_id is not None:
        query = query.filter(OptimizationOutcome.experiment_id == experiment_id)
    total = query.count()
    rows = (
        query.order_by(OptimizationOutcome.created_at.desc(), OptimizationOutcome.id.asc())
        .limit(limit)
        .offset(offset)
        .all()
    )
    return PageResponse(
        items=[OptimizationOutcomeRead.model_validate(r) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/outcomes/{outcome_id}",
    response_model=OptimizationOutcomeRead,
    summary="Get optimization outcome detail",
)
def get_outcome(
    outcome_id: str,
    db: Session = Depends(get_db),
) -> OptimizationOutcomeRead:
    row = db.get(OptimizationOutcome, outcome_id)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"OptimizationOutcome not found: {outcome_id}",
        )
    return OptimizationOutcomeRead.model_validate(row)
