"""Tests separating GET /api/v1/health from GET /api/v1/ready on isolated DBs."""

from collections.abc import Generator
from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.orm import sessionmaker

from app.core.config import ALEMBIC_DIR, ALEMBIC_INI_PATH
from app.data.base import Base
from app.data.database import create_db_engine, get_db
from app.main import create_app
from app.services.health_service import EXPECTED_APPLICATION_TABLES, get_expected_alembic_revision


def _make_client_for_url(db_url: str) -> tuple[TestClient, Engine]:
    engine = create_db_engine(db_url)
    session_local = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    app = create_app()

    def _override_get_db() -> Generator:
        session = session_local()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _override_get_db
    return TestClient(app), engine


def _migrate_to_head(db_url: str) -> None:
    alembic_cfg = Config(str(ALEMBIC_INI_PATH))
    alembic_cfg.set_main_option("script_location", str(ALEMBIC_DIR))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")


def test_empty_database_health_ok_but_readiness_503(tmp_path: Path) -> None:
    db_file = tmp_path / "empty.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    client, engine = _make_client_for_url(db_url)
    try:
        with client:
            health = client.get("/api/v1/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"
            assert health.json()["database_status"] == "ok"

            ready = client.get("/api/v1/ready")
            assert ready.status_code == 503
            payload = ready.json()
            assert payload["status"] == "not_ready"
            assert payload["database_connected"] is True
            assert payload["alembic_version_table_present"] is False
            assert payload["schema_at_head"] is False
            assert set(payload["missing_tables"]) == set(EXPECTED_APPLICATION_TABLES)
            assert "alembic_version_table_missing" in payload["issues"]
            assert str(tmp_path) not in ready.text
    finally:
        engine.dispose()


def test_unmigrated_create_all_database_fails_readiness(tmp_path: Path) -> None:
    db_file = tmp_path / "unmigrated.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    client, engine = _make_client_for_url(db_url)
    try:
        Base.metadata.create_all(engine)
        with client:
            ready = client.get("/api/v1/ready")
            assert ready.status_code == 503
            payload = ready.json()
            assert payload["status"] == "not_ready"
            assert payload["database_connected"] is True
            assert payload["alembic_version_table_present"] is False
            assert payload["missing_tables"] == []
            assert payload["schema_at_head"] is False
            assert "alembic_version_table_missing" in payload["issues"]
    finally:
        engine.dispose()


def test_migrated_database_passes_readiness(tmp_path: Path) -> None:
    db_file = tmp_path / "migrated.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    _migrate_to_head(db_url)
    expected_rev, head_issues = get_expected_alembic_revision()
    assert head_issues == []
    assert expected_rev is not None

    client, engine = _make_client_for_url(db_url)
    try:
        with client:
            ready = client.get("/api/v1/ready")
            assert ready.status_code == 200
            payload = ready.json()
            assert payload["status"] == "ready"
            assert payload["database_connected"] is True
            assert payload["alembic_version_table_present"] is True
            assert payload["current_revision"] == expected_rev
            assert payload["expected_revision"] == expected_rev
            assert payload["schema_at_head"] is True
            assert payload["missing_tables"] == []
            assert set(payload["present_tables"]) == set(EXPECTED_APPLICATION_TABLES)
            assert payload["issues"] == []
    finally:
        engine.dispose()


def test_missing_table_fails_readiness(tmp_path: Path) -> None:
    db_file = tmp_path / "missing_table.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    _migrate_to_head(db_url)

    client, engine = _make_client_for_url(db_url)
    try:
        with engine.begin() as conn:
            conn.execute(text("DROP TABLE metric_samples"))

        with client:
            ready = client.get("/api/v1/ready")
            assert ready.status_code == 503
            payload = ready.json()
            assert payload["status"] == "not_ready"
            assert payload["missing_tables"] == ["metric_samples"]
            assert payload["schema_at_head"] is True
            assert any("missing_tables:metric_samples" in i for i in payload["issues"])
    finally:
        engine.dispose()


def test_wrong_alembic_revision_fails_readiness(tmp_path: Path) -> None:
    db_file = tmp_path / "wrong_rev.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    _migrate_to_head(db_url)

    client, engine = _make_client_for_url(db_url)
    try:
        with engine.begin() as conn:
            conn.execute(text("UPDATE alembic_version SET version_num = '0000_wrong'"))

        with client:
            ready = client.get("/api/v1/ready")
            assert ready.status_code == 503
            payload = ready.json()
            assert payload["status"] == "not_ready"
            assert payload["current_revision"] == "0000_wrong"
            assert payload["schema_at_head"] is False
            assert payload["missing_tables"] == []
            assert "alembic_revision_mismatch" in payload["issues"]
    finally:
        engine.dispose()
