"""Tests for deterministic database URL resolution and model metadata registration."""

from pathlib import Path

import pytest

from app.core.config import BACKEND_DIR, DEFAULT_DATABASE_URL, Settings, resolve_database_url
from app.data.base import Base

EXPECTED_TABLES = {
    "model_specs",
    "hardware_profiles",
    "workloads",
    "benchmark_runs",
    "metric_samples",
    "bottleneck_findings",
    "experiment_comparisons",
}


def test_default_database_url_independent_of_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("AIPI_DATABASE_URL", raising=False)

    monkeypatch.chdir(BACKEND_DIR)
    url_from_backend = Settings(_env_file=None).database_url

    monkeypatch.chdir(BACKEND_DIR.parent)
    url_from_root = Settings(_env_file=None).database_url

    monkeypatch.chdir(tmp_path)
    url_from_other = Settings(_env_file=None).database_url

    expected_path = (BACKEND_DIR / "ai_perf_intel.db").resolve()
    assert url_from_backend == DEFAULT_DATABASE_URL
    assert url_from_root == DEFAULT_DATABASE_URL
    assert url_from_other == DEFAULT_DATABASE_URL
    assert Path(url_from_backend.removeprefix("sqlite:///")).resolve() == expected_path


def test_relative_sqlite_url_resolves_against_backend_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    resolved = resolve_database_url("sqlite:///./custom_dir/test.db")
    expected = (BACKEND_DIR / "custom_dir" / "test.db").resolve().as_posix()
    assert resolved == f"sqlite:///{expected}"


def test_aipi_database_url_override_respected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    override_path = (tmp_path / "override.db").resolve()
    override_url = f"sqlite:///{override_path.as_posix()}"
    monkeypatch.setenv("AIPI_DATABASE_URL", override_url)

    settings = Settings(_env_file=None)
    assert settings.database_url == override_url


def test_external_and_memory_database_urls_preserved() -> None:
    assert resolve_database_url("sqlite:///:memory:") == "sqlite:///:memory:"
    pg_url = "postgresql+psycopg://user:pass@db.example.com:5432/aipi"
    assert resolve_database_url(pg_url) == pg_url
    posix_abs = "sqlite:////var/lib/aipi/prod.db"
    assert resolve_database_url(posix_abs) == posix_abs


def test_app_main_import_registers_all_orm_models() -> None:
    import app.main  # noqa: F401

    assert EXPECTED_TABLES.issubset(set(Base.metadata.tables.keys()))
