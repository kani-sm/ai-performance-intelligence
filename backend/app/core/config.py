"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SQLITE_DB_PATH = (BACKEND_DIR / "ai_perf_intel.db").resolve()
DEFAULT_DATABASE_URL = f"sqlite:///{DEFAULT_SQLITE_DB_PATH.as_posix()}"
ALEMBIC_DIR = (BACKEND_DIR / "alembic").resolve()
ALEMBIC_INI_PATH = (BACKEND_DIR / "alembic.ini").resolve()


def resolve_database_url(raw_url: str | None) -> str:
    """Resolve database URL deterministically relative to ``backend/``.

    - ``None`` or blank falls back to ``DEFAULT_DATABASE_URL``.
    - Relative SQLite file URLs (``sqlite:///./foo.db`` or ``sqlite:///foo.db``)
      are resolved relative to ``BACKEND_DIR`` rather than process ``cwd``.
    - ``:memory:``, SQLite URI paths (``file:``), absolute SQLite paths, and
      non-SQLite URLs (e.g., PostgreSQL) are preserved unchanged.
    """
    if raw_url is None or not raw_url.strip():
        return DEFAULT_DATABASE_URL

    url = raw_url.strip()
    sqlite_prefix = "sqlite:///"
    if not url.startswith(sqlite_prefix):
        return url

    target = url[len(sqlite_prefix) :]
    if not target or target == ":memory:" or target.startswith("file:"):
        return url

    # Preserve absolute POSIX paths (sqlite:////abs/path.db) and absolute Windows paths.
    if target.startswith("/") or Path(target).is_absolute():
        return url

    resolved = (BACKEND_DIR / target).resolve()
    return f"{sqlite_prefix}{resolved.as_posix()}"


class Settings(BaseSettings):
    """Runtime settings for the single-user MVP backend."""

    model_config = SettingsConfigDict(
        env_prefix="AIPI_",
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "ai-performance-intelligence"
    app_version: str = "0.1.0"
    environment: str = "development"
    database_url: str = DEFAULT_DATABASE_URL
    api_v1_prefix: str = "/api/v1"
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalize_database_url(cls, value: str | None) -> str:
        return resolve_database_url(value)


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
