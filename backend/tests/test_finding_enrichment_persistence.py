"""Persistence tests for BottleneckFinding enrichment fields and migration 0004 preservation."""

from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.core.enums import BenchmarkStatus, FindingSeverity, FindingStatus, ProvenanceTag
from app.data.models import (
    BenchmarkRun,
    BottleneckFinding,
    HardwareProfile,
    MetricSample,
    ModelSpec,
    Workload,
)
from app.data.schemas import BottleneckFindingCreate, BottleneckFindingRead
from app.intelligence import (
    evaluate_rule_a_kv_cache_and_preemption,
    persist_finding,
)


def _seed_run_and_samples(session: Session, run_id: str) -> list[MetricSample]:
    ms = ModelSpec(model_name="example/model")
    hw = HardwareProfile(
        gpu_model="Example GPU",
        hardware_spec_provenance=ProvenanceTag.UNAVAILABLE.value,
    )
    wl = Workload(workload_name=f"wl-{run_id}", workload_type="text_generation")
    session.add_all([ms, hw, wl])
    session.flush()
    run = BenchmarkRun(
        id=run_id,
        workload_id=wl.id,
        model_spec_id=ms.id,
        hardware_profile_id=hw.id,
        status=BenchmarkStatus.COMPLETED.value,
    )
    session.add(run)
    session.flush()
    ts = datetime(2026, 12, 28, 10, 0, 0, tzinfo=UTC)
    s1 = MetricSample(
        benchmark_id=run.id,
        metric_name="vllm_kv_cache_usage_ratio",
        value=0.90,
        unit="ratio",
        timestamp=ts,
        source="unit_test",
        provenance=ProvenanceTag.SIMULATED.value,
    )
    s2 = MetricSample(
        benchmark_id=run.id,
        metric_name="vllm_preemptions_total",
        value=0.0,
        unit="count",
        timestamp=ts,
        source="unit_test",
        provenance=ProvenanceTag.SIMULATED.value,
    )
    session.add_all([s1, s2])
    session.commit()
    return [s1, s2]


def test_enrichment_round_trip_and_nullable_preservation(db_session: Session) -> None:
    samples = _seed_run_and_samples(db_session, "enrich-rt-1")

    # 1) Persist Rule A assessment including enrichment fields
    assessment = evaluate_rule_a_kv_cache_and_preemption(db_session, "enrich-rt-1")
    row = persist_finding(db_session, assessment.finding)
    read_dto = BottleneckFindingRead.model_validate(row)
    assert read_dto.alternative_explanations == assessment.alternative_explanations
    assert read_dto.suggested_next_measurement == assessment.suggested_next_measurement
    assert set(read_dto.supporting_metric_ids).issubset({s.id for s in samples})

    # 2) Missing enrichment stays NULL (never fabricated)
    minimal = BottleneckFindingCreate(
        benchmark_id="enrich-rt-1",
        category="CUSTOM_NULL_CHECK",
        severity=FindingSeverity.INFO,
        status=FindingStatus.INSUFFICIENT_EVIDENCE,
        explanation="No enrichment supplied.",
        supporting_metric_ids=[],
        provenance=ProvenanceTag.UNAVAILABLE,
    )
    null_row = persist_finding(db_session, minimal)
    fetched = db_session.get(BottleneckFinding, null_row.id)
    assert fetched is not None
    assert fetched.alternative_explanations is None
    assert fetched.suggested_next_measurement is None


def test_migration_0004_preserves_existing_finding_and_reverses(tmp_path: Path) -> None:
    backend_dir = Path(__file__).resolve().parents[1]
    db_path = tmp_path / "m0004.db"
    cfg = Config(str(backend_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_dir / "alembic"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path}")

    command.upgrade(cfg, "0003_experiment_artifact_fields")
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        with engine.begin() as conn:
            now = "2026-12-28 00:00:00"
            conn.execute(
                text(
                    "INSERT INTO model_specs (id, model_name, created_at, updated_at) "
                    "VALUES ('m1', 'example/m', :t, :t)"
                ),
                {"t": now},
            )
            conn.execute(
                text(
                    "INSERT INTO hardware_profiles "
                    "(id, gpu_model, hardware_spec_provenance, created_at, updated_at) "
                    "VALUES ('h1', 'Example GPU', 'UNAVAILABLE', :t, :t)"
                ),
                {"t": now},
            )
            conn.execute(
                text(
                    "INSERT INTO workloads "
                    "(id, workload_name, workload_type, created_at, updated_at) "
                    "VALUES ('w1', 'wl', 'text_generation', :t, :t)"
                ),
                {"t": now},
            )
            conn.execute(
                text(
                    "INSERT INTO benchmark_runs "
                    "(id, workload_id, model_spec_id, hardware_profile_id, "
                    "status, created_at, updated_at) "
                    "VALUES ('r1', 'w1', 'm1', 'h1', 'COMPLETED', :t, :t)"
                ),
                {"t": now},
            )
            conn.execute(
                text(
                    "INSERT INTO bottleneck_findings "
                    "(id, benchmark_id, category, severity, status, explanation, "
                    "supporting_metric_ids, provenance, created_at, updated_at) "
                    "VALUES ('f1', 'r1', 'CAPACITY_RELATED_SCHEDULER_QUEUING', 'MEDIUM', "
                    "'DETECTED', 'Preserved row', '[\"s1\"]', 'MEASURED', :t, :t)"
                ),
                {"t": now},
            )
    finally:
        engine.dispose()

    command.upgrade(cfg, "head")
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT id, category, supporting_metric_ids, "
                    "alternative_explanations, suggested_next_measurement "
                    "FROM bottleneck_findings WHERE id='f1'"
                )
            ).fetchone()
            assert row is not None
            assert row[0] == "f1"
            assert row[1] == "CAPACITY_RELATED_SCHEDULER_QUEUING"
            assert row[2] == '["s1"]'
            assert row[3] is None
            assert row[4] is None
    finally:
        engine.dispose()

    command.downgrade(cfg, "0003_experiment_artifact_fields")
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT id, supporting_metric_ids FROM bottleneck_findings WHERE id='f1'")
            ).fetchone()
            assert row == ("f1", '["s1"]')
    finally:
        engine.dispose()
