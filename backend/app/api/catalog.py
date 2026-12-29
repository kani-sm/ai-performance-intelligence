"""Read-only REST API endpoints for benchmarks, metrics, findings, experiments, and catalog data."""

from collections import defaultdict
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.api.schemas.catalog import (
    BenchmarkRunDetailResponse,
    BenchmarkRunSummaryResponse,
    ExperimentSummaryItem,
    PageResponse,
)
from app.core.enums import BenchmarkStatus, FindingStatus, ProvenanceTag
from app.data.database import get_db
from app.data.models import (
    BenchmarkRun,
    BottleneckFinding,
    HardwareProfile,
    MetricSample,
    ModelSpec,
)
from app.data.schemas import (
    BottleneckFindingRead,
    HardwareProfileRead,
    MetricSampleRead,
    ModelSpecRead,
    WorkloadRead,
)
from app.intelligence import (
    DiagnosticSuiteReport,
    RooflineResult,
    evaluate_roofline,
    run_diagnostic_suite,
)

router = APIRouter(tags=["catalog"])


@router.get(
    "/benchmarks",
    response_model=PageResponse[BenchmarkRunSummaryResponse],
    summary="List persisted benchmark runs",
)
def list_benchmarks(
    experiment_id: str | None = Query(default=None, max_length=128),
    configuration_label: str | None = Query(default=None, max_length=64),
    repetition_group_id: str | None = Query(default=None, max_length=64),
    run_status: BenchmarkStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PageResponse[BenchmarkRunSummaryResponse]:
    query = db.query(BenchmarkRun)
    if experiment_id is not None:
        query = query.filter(BenchmarkRun.experiment_id == experiment_id)
    if configuration_label is not None:
        query = query.filter(BenchmarkRun.configuration_label == configuration_label)
    if repetition_group_id is not None:
        query = query.filter(BenchmarkRun.repetition_group_id == repetition_group_id)
    if run_status is not None:
        query = query.filter(BenchmarkRun.status == run_status.value)

    total = query.count()
    rows = (
        query.order_by(BenchmarkRun.created_at.desc(), BenchmarkRun.id.asc())
        .limit(limit)
        .offset(offset)
        .all()
    )
    items = [
        BenchmarkRunSummaryResponse(
            **{
                **{col.name: getattr(row, col.name) for col in BenchmarkRun.__table__.columns},
                "model_name": row.model_spec.model_name if row.model_spec else None,
                "gpu_model": row.hardware_profile.gpu_model if row.hardware_profile else None,
                "workload_name": row.workload.workload_name if row.workload else None,
            }
        )
        for row in rows
    ]
    return PageResponse(items=items, total=total, limit=limit, offset=offset)


@router.get(
    "/benchmarks/{benchmark_id}",
    response_model=BenchmarkRunDetailResponse,
    summary="Get benchmark run detail",
)
def get_benchmark(
    benchmark_id: str,
    db: Session = Depends(get_db),
) -> BenchmarkRunDetailResponse:
    row = db.get(BenchmarkRun, benchmark_id)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark run not found: {benchmark_id}",
        )

    sample_count = (
        db.query(func.count(MetricSample.id)).filter_by(benchmark_id=benchmark_id).scalar() or 0
    )
    unavail_count = (
        db.query(func.count(MetricSample.id))
        .filter_by(benchmark_id=benchmark_id, provenance=ProvenanceTag.UNAVAILABLE.value)
        .scalar()
        or 0
    )
    finding_count = (
        db.query(func.count(BottleneckFinding.id)).filter_by(benchmark_id=benchmark_id).scalar()
        or 0
    )

    missing_summary: dict[str, Any] = {
        "collector_host_id_unavailable": row.collector_host_id is None,
        "full_vllm_launch_command_unavailable": row.full_vllm_launch_command is None,
        "vllm_version_unavailable": row.vllm_version is None,
        "unavailable_metric_sample_count": unavail_count,
    }

    return BenchmarkRunDetailResponse(
        **{col.name: getattr(row, col.name) for col in BenchmarkRun.__table__.columns},
        model_spec=ModelSpecRead.model_validate(row.model_spec) if row.model_spec else None,
        hardware_profile=(
            HardwareProfileRead.model_validate(row.hardware_profile)
            if row.hardware_profile
            else None
        ),
        workload=WorkloadRead.model_validate(row.workload) if row.workload else None,
        metric_sample_count=sample_count,
        unavailable_sample_count=unavail_count,
        finding_count=finding_count,
        missing_evidence_summary=missing_summary,
    )


@router.get(
    "/benchmarks/{benchmark_id}/metrics",
    response_model=PageResponse[MetricSampleRead],
    summary="List metric samples for a benchmark run",
)
def list_benchmark_metrics(
    benchmark_id: str,
    metric_name: str | None = Query(default=None, max_length=255),
    source: str | None = Query(default=None, max_length=128),
    provenance: ProvenanceTag | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PageResponse[MetricSampleRead]:
    if db.get(BenchmarkRun, benchmark_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark run not found: {benchmark_id}",
        )

    query = db.query(MetricSample).filter(MetricSample.benchmark_id == benchmark_id)
    if metric_name is not None:
        query = query.filter(MetricSample.metric_name == metric_name)
    if source is not None:
        query = query.filter(MetricSample.source == source)
    if provenance is not None:
        query = query.filter(MetricSample.provenance == provenance.value)

    total = query.count()
    rows = (
        query.order_by(MetricSample.timestamp.asc(), MetricSample.metric_name.asc())
        .limit(limit)
        .offset(offset)
        .all()
    )
    items = [MetricSampleRead.model_validate(row) for row in rows]
    return PageResponse(items=items, total=total, limit=limit, offset=offset)


@router.get(
    "/benchmarks/{benchmark_id}/findings",
    response_model=PageResponse[BottleneckFindingRead],
    summary="List diagnostic findings for a benchmark run",
)
def list_benchmark_findings(
    benchmark_id: str,
    finding_status: FindingStatus | None = Query(default=None, alias="status"),
    category: str | None = Query(default=None, max_length=128),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PageResponse[BottleneckFindingRead]:
    if db.get(BenchmarkRun, benchmark_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark run not found: {benchmark_id}",
        )

    query = db.query(BottleneckFinding).filter(BottleneckFinding.benchmark_id == benchmark_id)
    if finding_status is not None:
        query = query.filter(BottleneckFinding.status == finding_status.value)
    if category is not None:
        query = query.filter(BottleneckFinding.category == category)

    total = query.count()
    rows = (
        query.order_by(BottleneckFinding.created_at.desc(), BottleneckFinding.id.asc())
        .limit(limit)
        .offset(offset)
        .all()
    )
    items = [BottleneckFindingRead.model_validate(row) for row in rows]
    return PageResponse(items=items, total=total, limit=limit, offset=offset)


@router.get(
    "/experiments",
    response_model=PageResponse[ExperimentSummaryItem],
    summary="List grouped experiments",
)
def list_experiments(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PageResponse[ExperimentSummaryItem]:
    rows = (
        db.query(BenchmarkRun)
        .filter(BenchmarkRun.experiment_id.is_not(None))
        .order_by(BenchmarkRun.experiment_id.asc(), BenchmarkRun.id.asc())
        .all()
    )
    grouped: dict[str, list[BenchmarkRun]] = defaultdict(list)
    for row in rows:
        assert row.experiment_id is not None
        grouped[row.experiment_id].append(row)

    all_items: list[ExperimentSummaryItem] = []
    for exp_id in sorted(grouped.keys()):
        exp_runs = grouped[exp_id]
        starts = [r.started_at for r in exp_runs if r.started_at is not None]
        ends = [r.completed_at for r in exp_runs if r.completed_at is not None]
        all_items.append(
            ExperimentSummaryItem(
                experiment_id=exp_id,
                run_count=len(exp_runs),
                configurations=sorted(
                    {r.configuration_label for r in exp_runs if r.configuration_label}
                ),
                run_ids=[r.id for r in exp_runs],
                repetition_group_ids=sorted(
                    {r.repetition_group_id for r in exp_runs if r.repetition_group_id}
                ),
                artifact_filenames=sorted(
                    {r.artifact_filename for r in exp_runs if r.artifact_filename}
                ),
                artifact_sha256s=sorted({r.artifact_sha256 for r in exp_runs if r.artifact_sha256}),
                earliest_started_at=min(starts) if starts else None,
                latest_completed_at=max(ends) if ends else None,
            )
        )

    total = len(all_items)
    sliced = all_items[offset : offset + limit]
    return PageResponse(items=sliced, total=total, limit=limit, offset=offset)


@router.get(
    "/hardware",
    response_model=PageResponse[HardwareProfileRead],
    summary="List hardware profiles",
)
def list_hardware_profiles(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PageResponse[HardwareProfileRead]:
    query = db.query(HardwareProfile)
    total = query.count()
    rows = query.order_by(HardwareProfile.gpu_model.asc()).limit(limit).offset(offset).all()
    return PageResponse(
        items=[HardwareProfileRead.model_validate(r) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/models",
    response_model=PageResponse[ModelSpecRead],
    summary="List model specifications",
)
def list_model_specs(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PageResponse[ModelSpecRead]:
    query = db.query(ModelSpec)
    total = query.count()
    rows = query.order_by(ModelSpec.model_name.asc()).limit(limit).offset(offset).all()
    return PageResponse(
        items=[ModelSpecRead.model_validate(r) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/benchmarks/{benchmark_id}/diagnostics",
    response_model=DiagnosticSuiteReport,
    summary="Run read-only diagnostic suite against persisted normalized observations",
)
def get_benchmark_diagnostics(
    benchmark_id: str,
    db: Session = Depends(get_db),
) -> DiagnosticSuiteReport:
    if db.get(BenchmarkRun, benchmark_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark run not found: {benchmark_id}",
        )
    return run_diagnostic_suite(db, benchmark_id)


@router.get(
    "/benchmarks/{benchmark_id}/roofline",
    response_model=RooflineResult,
    summary="Compute analytical roofline bounds from persisted HardwareProfile and ModelSpec",
)
def get_benchmark_roofline(
    benchmark_id: str,
    phase: Literal["decode", "prefill"] = Query(default="decode"),
    batch_size: int | None = Query(default=None, gt=0),
    prompt_length: int | None = Query(default=None, gt=0),
    output_length: int | None = Query(default=None, gt=0),
    precision: str | None = Query(default=None, max_length=64),
    db: Session = Depends(get_db),
) -> RooflineResult:
    run = db.get(BenchmarkRun, benchmark_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark run not found: {benchmark_id}",
        )
    hw = run.hardware_profile
    ms = run.model_spec
    wl = run.workload
    eff_batch = batch_size or run.concurrency or (wl.concurrency if wl else None) or 0
    eff_prompt = prompt_length or (wl.prompt_length if wl else None) or 0
    eff_output = output_length or (wl.output_length if wl else None) or 0

    tps_sample = (
        db.query(MetricSample)
        .filter(
            MetricSample.benchmark_id == benchmark_id,
            MetricSample.metric_name == "output_tokens_per_sec",
            MetricSample.provenance != ProvenanceTag.UNAVAILABLE.value,
            MetricSample.value.is_not(None),
        )
        .order_by(MetricSample.timestamp.desc())
        .first()
    )
    bw_sample = (
        db.query(MetricSample)
        .filter(
            MetricSample.benchmark_id == benchmark_id,
            MetricSample.metric_name == "dram_bandwidth_achieved_gbps",
            MetricSample.provenance == ProvenanceTag.MEASURED.value,
            MetricSample.value.is_not(None),
        )
        .order_by(MetricSample.timestamp.desc())
        .first()
    )
    return evaluate_roofline(
        hw,
        ms,
        phase=phase,
        batch_size=eff_batch,
        prompt_length=eff_prompt,
        output_length=eff_output,
        precision=precision,
        achieved_dram_bandwidth_gbps=float(bw_sample.value)
        if (bw_sample and bw_sample.value is not None)
        else None,
        achieved_dram_bandwidth_metric_name=("dram_bandwidth_achieved_gbps" if bw_sample else None),
        observed_tokens_per_s=float(tps_sample.value)
        if (tps_sample and tps_sample.value is not None)
        else None,
    )
