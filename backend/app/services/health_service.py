"""Health (liveness/connectivity) and readiness (schema/migration) checks."""

from datetime import UTC, datetime
from typing import Any

from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import inspect, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import ALEMBIC_DIR, ALEMBIC_INI_PATH, Settings

EXPECTED_APPLICATION_TABLES: tuple[str, ...] = (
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
)
ALEMBIC_VERSION_TABLE = "alembic_version"


def get_expected_alembic_revision() -> tuple[str | None, list[str]]:
    """Return the single expected Alembic head revision from migration scripts."""
    alembic_cfg = Config(str(ALEMBIC_INI_PATH))
    alembic_cfg.set_main_option("script_location", str(ALEMBIC_DIR))
    script_dir = ScriptDirectory.from_config(alembic_cfg)
    heads = script_dir.get_heads()
    if len(heads) == 1:
        return heads[0], []
    if not heads:
        return None, ["no_alembic_head_found"]
    return None, ["multiple_alembic_heads_found"]


def check_health(db: Session, settings: Settings) -> dict[str, str]:
    """Return service liveness and database connectivity status."""
    try:
        db.execute(text("SELECT 1"))
        db_status = "ok"
        overall_status = "ok"
    except SQLAlchemyError:
        db_status = "error"
        overall_status = "degraded"

    return {
        "status": overall_status,
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "database_status": db_status,
        "timestamp": datetime.now(UTC).isoformat(),
    }


def check_readiness(db: Session, settings: Settings) -> dict[str, Any]:
    """Verify database connectivity, expected tables, and Alembic head revision.

    Never creates tables or exposes database URLs, paths, or credentials.
    """
    expected_revision, head_issues = get_expected_alembic_revision()
    issues: list[str] = list(head_issues)
    expected_tables = list(EXPECTED_APPLICATION_TABLES)
    timestamp = datetime.now(UTC).isoformat()

    try:
        db.execute(text("SELECT 1"))
        connection = db.connection()
        existing_tables = set(inspect(connection).get_table_names())
    except SQLAlchemyError:
        issues.append("database_connection_failed")
        return {
            "status": "not_ready",
            "service": settings.app_name,
            "version": settings.app_version,
            "environment": settings.environment,
            "database_connected": False,
            "alembic_version_table_present": False,
            "current_revision": None,
            "expected_revision": expected_revision,
            "schema_at_head": False,
            "expected_tables": expected_tables,
            "present_tables": [],
            "missing_tables": expected_tables,
            "issues": issues,
            "timestamp": timestamp,
        }

    present_tables = [t for t in expected_tables if t in existing_tables]
    missing_tables = [t for t in expected_tables if t not in existing_tables]
    if missing_tables:
        issues.append(f"missing_tables:{','.join(missing_tables)}")

    alembic_table_present = ALEMBIC_VERSION_TABLE in existing_tables
    current_revision: str | None = None
    schema_at_head = False

    if not alembic_table_present:
        issues.append("alembic_version_table_missing")
    else:
        try:
            rows = connection.execute(text("SELECT version_num FROM alembic_version")).fetchall()
        except SQLAlchemyError:
            issues.append("alembic_version_query_failed")
        else:
            if len(rows) == 0:
                issues.append("alembic_version_empty")
            elif len(rows) > 1:
                issues.append("multiple_alembic_revisions")
            else:
                current_revision = str(rows[0][0])
                if expected_revision is not None and current_revision == expected_revision:
                    schema_at_head = True
                else:
                    issues.append("alembic_revision_mismatch")

    is_ready = alembic_table_present and not missing_tables and schema_at_head and len(issues) == 0

    return {
        "status": "ready" if is_ready else "not_ready",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "database_connected": True,
        "alembic_version_table_present": alembic_table_present,
        "current_revision": current_revision,
        "expected_revision": expected_revision,
        "schema_at_head": schema_at_head,
        "expected_tables": expected_tables,
        "present_tables": present_tables,
        "missing_tables": missing_tables,
        "issues": issues,
        "timestamp": timestamp,
    }
