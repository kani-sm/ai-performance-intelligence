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
    finally:
        engine.dispose()

    command.downgrade(alembic_cfg, "base")
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        remaining = set(inspect(engine).get_table_names())
        assert EXPECTED_TABLES.isdisjoint(remaining)
    finally:
        engine.dispose()
