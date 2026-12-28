"""Unit tests for CAPACITY_RELATED_SCHEDULER_QUEUING diagnostic (positive & negative cases)."""

from datetime import UTC, datetime, timedelta

from sqlalchemy.orm import Session

from app.core.enums import BenchmarkStatus, FindingSeverity, FindingStatus, ProvenanceTag
from app.data.models import BenchmarkRun, HardwareProfile, MetricSample, ModelSpec, Workload
from app.intelligence import (
    CATEGORY_CAPACITY_SCHEDULER_QUEUING,
    diagnose_capacity_scheduler_queuing,
    persist_finding,
)


def _create_run(db_session: Session, run_id: str) -> BenchmarkRun:
    ms = ModelSpec(model_name="Qwen/Qwen2.5-1.5B-Instruct")
    hw = HardwareProfile(
        gpu_model="Tesla T4",
        hardware_spec_provenance=ProvenanceTag.UNAVAILABLE.value,
    )
    wl = Workload(workload_name=f"wl-{run_id}", workload_type="text_generation")
    db_session.add_all([ms, hw, wl])
    db_session.flush()
    run = BenchmarkRun(
        id=run_id,
        workload_id=wl.id,
        model_spec_id=ms.id,
        hardware_profile_id=hw.id,
        status=BenchmarkStatus.COMPLETED.value,
        experiment_id="TEST_EXP",
        configuration_label="BASELINE",
        concurrency=80,
    )
    db_session.add(run)
    db_session.commit()
    return run


def _add_tick(
    db_session: Session,
    *,
    benchmark_id: str,
    ts: datetime,
    kv_ratio: float,
    running: float,
    cap_wait: float,
    def_wait: float,
    preemptions: float,
    include_preemption: bool = True,
) -> list[MetricSample]:
    items = [
        MetricSample(
            benchmark_id=benchmark_id,
            metric_name="vllm_kv_cache_usage_ratio",
            value=kv_ratio,
            unit="ratio",
            timestamp=ts,
            source="colab_vllm_telemetry",
            provenance=ProvenanceTag.MEASURED.value,
            raw_metric_name="vllm:kv_cache_usage_perc",
        ),
        MetricSample(
            benchmark_id=benchmark_id,
            metric_name="vllm_requests_running",
            value=running,
            unit="requests",
            timestamp=ts,
            source="colab_vllm_telemetry",
            provenance=ProvenanceTag.MEASURED.value,
            raw_metric_name="vllm:num_requests_running",
        ),
        MetricSample(
            benchmark_id=benchmark_id,
            metric_name="vllm_requests_waiting_by_reason",
            value=cap_wait,
            unit="requests",
            timestamp=ts,
            source="colab_vllm_telemetry",
            provenance=ProvenanceTag.MEASURED.value,
            labels_json={"reason": "capacity"},
            raw_metric_name="vllm:num_requests_waiting_by_reason",
        ),
        MetricSample(
            benchmark_id=benchmark_id,
            metric_name="vllm_requests_waiting_by_reason",
            value=def_wait,
            unit="requests",
            timestamp=ts,
            source="colab_vllm_telemetry",
            provenance=ProvenanceTag.MEASURED.value,
            labels_json={"reason": "deferred"},
            raw_metric_name="vllm:num_requests_waiting_by_reason",
        ),
    ]
    if include_preemption:
        items.append(
            MetricSample(
                benchmark_id=benchmark_id,
                metric_name="vllm_preemptions_total",
                value=preemptions,
                unit="count",
                timestamp=ts,
                source="colab_vllm_telemetry",
                provenance=ProvenanceTag.MEASURED.value,
                raw_metric_name="vllm:num_preemptions_total",
            )
        )
    db_session.add_all(items)
    db_session.commit()
    return items


def test_detects_capacity_queuing_without_claiming_preemption(db_session: Session) -> None:
    run = _create_run(db_session, "diag-pos-1")
    t0 = datetime(2026, 12, 28, 8, 0, 0, tzinfo=UTC)
    _add_tick(
        db_session,
        benchmark_id=run.id,
        ts=t0,
        kv_ratio=0.45,
        running=20.0,
        cap_wait=0.0,
        def_wait=0.0,
        preemptions=0.0,
    )
    _add_tick(
        db_session,
        benchmark_id=run.id,
        ts=t0 + timedelta(seconds=1),
        kv_ratio=0.92,
        running=80.0,
        cap_wait=78.0,
        def_wait=0.0,
        preemptions=0.0,
    )

    finding = diagnose_capacity_scheduler_queuing(db_session, run.id)
    assert finding.category == CATEGORY_CAPACITY_SCHEDULER_QUEUING
    assert finding.status == FindingStatus.DETECTED
    assert finding.severity == FindingSeverity.MEDIUM
    assert finding.provenance == ProvenanceTag.MEASURED
    assert len(finding.supporting_metric_ids) >= 4
    assert "no preemptions observed" in finding.explanation
    assert finding.thresholds_json is not None
    assert finding.thresholds_json["universal_kv_threshold_applied"] is False
    assert finding.thresholds_json["observed"]["preemption_counter_delta"] == 0.0
    assert any("sole causality" in lim for lim in (finding.limitations_json or []))

    # Persistence helper is idempotent by (benchmark_id, category).
    row_1 = persist_finding(db_session, finding)
    row_2 = persist_finding(db_session, finding)
    assert row_1.id == row_2.id


def test_deferred_waiting_alone_does_not_trigger_capacity_queuing(db_session: Session) -> None:
    run = _create_run(db_session, "diag-def-only")
    t0 = datetime(2026, 12, 28, 8, 5, 0, tzinfo=UTC)
    _add_tick(
        db_session,
        benchmark_id=run.id,
        ts=t0,
        kv_ratio=0.35,
        running=10.0,
        cap_wait=0.0,
        def_wait=5.0,
        preemptions=0.0,
    )

    finding = diagnose_capacity_scheduler_queuing(db_session, run.id)
    assert finding.status == FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED
    assert "tracked separately from capacity waiting" in finding.explanation


def test_missing_required_signals_returns_insufficient_evidence(db_session: Session) -> None:
    run = _create_run(db_session, "diag-missing")
    t0 = datetime(2026, 12, 28, 8, 10, 0, tzinfo=UTC)
    _add_tick(
        db_session,
        benchmark_id=run.id,
        ts=t0,
        kv_ratio=0.80,
        running=50.0,
        cap_wait=12.0,
        def_wait=0.0,
        preemptions=0.0,
        include_preemption=False,
    )

    finding = diagnose_capacity_scheduler_queuing(db_session, run.id)
    assert finding.status == FindingStatus.INSUFFICIENT_EVIDENCE
    assert finding.provenance == ProvenanceTag.UNAVAILABLE
    assert "vllm_preemptions_total" in (finding.missing_evidence_json or [])
