"""Tests verifying Alembic migrations upgrade and downgrade cleanly on SQLite."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

EXPECTED_TABLES = {
    "model_specs",
    "hardware_profiles",
    "workloads",
    "benchmark_runs",
    "metric_samples",
    "bottleneck_findings",
    "experiment_comparisons",
    "optimization_recommendations",
    "optimization_experiments",
    "quality_evaluations",
    "optimization_outcomes",
}
OPT_TABLES = {
    "optimization_recommendations",
    "optimization_experiments",
    "quality_evaluations",
    "optimization_outcomes",
}


def test_alembic_upgrade_and_downgrade(tmp_path: Path) -> None:
    backend_dir = Path(__file__).resolve().parents[1]
    db_path = tmp_path / "migrated.db"
    alembic_cfg = Config(str(backend_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_dir / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path}")

    command.upgrade(alembic_cfg, "head")
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        tables = set(inspect(engine).get_table_names())
        assert EXPECTED_TABLES.issubset(tables)

        hw_columns = {col["name"] for col in inspect(engine).get_columns("hardware_profiles")}
        assert "peak_memory_bandwidth_gbps" in hw_columns
        assert "peak_hbm_bandwidth_gbps" not in hw_columns

        br_columns = {col["name"] for col in inspect(engine).get_columns("benchmark_runs")}
        assert {
            "experiment_id",
            "configuration_label",
            "artifact_filename",
            "artifact_sha256",
        }.issubset(br_columns)

        br_indexes = {idx["name"] for idx in inspect(engine).get_indexes("benchmark_runs")}
        assert {
            "ix_benchmark_runs_experiment_id",
            "ix_benchmark_runs_configuration_label",
            "ix_benchmark_runs_artifact_sha256",
            "ix_benchmark_runs_experiment_config",
        }.issubset(br_indexes)

        bf_columns = {col["name"] for col in inspect(engine).get_columns("bottleneck_findings")}
        assert {"alternative_explanations", "suggested_next_measurement"}.issubset(bf_columns)
    finally:
        engine.dispose()

    command.downgrade(alembic_cfg, "0004_finding_enrichment_fields")
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        remaining = set(inspect(engine).get_table_names())
        assert OPT_TABLES.isdisjoint(remaining)
    finally:
        engine.dispose()

    command.downgrade(alembic_cfg, "0003_experiment_artifact_fields")
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        bf_columns = {col["name"] for col in inspect(engine).get_columns("bottleneck_findings")}
        assert {"alternative_explanations", "suggested_next_measurement"}.isdisjoint(bf_columns)
    finally:
        engine.dispose()

    command.downgrade(alembic_cfg, "0002_add_queued_benchmark_status")
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        br_columns = {col["name"] for col in inspect(engine).get_columns("benchmark_runs")}
        assert {
            "experiment_id",
            "configuration_label",
            "artifact_filename",
            "artifact_sha256",
        }.isdisjoint(br_columns)
    finally:
        engine.dispose()

    command.downgrade(alembic_cfg, "base")
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        remaining = set(inspect(engine).get_table_names())
        assert EXPECTED_TABLES.isdisjoint(remaining)
    finally:
        engine.dispose()
