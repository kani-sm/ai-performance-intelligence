"""Pydantic schemas for health and readiness endpoints."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):
    """Response payload for GET /api/v1/health (liveness + connectivity)."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    service: str
    version: str
    environment: str
    database_status: Literal["ok", "error"]
    timestamp: datetime


class ReadinessResponse(BaseModel):
    """Response payload for GET /api/v1/ready (schema and migration verification)."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready", "not_ready"]
    service: str
    version: str
    environment: str
    database_connected: bool
    alembic_version_table_present: bool
    current_revision: str | None
    expected_revision: str | None
    schema_at_head: bool
    expected_tables: list[str]
    present_tables: list[str]
    missing_tables: list[str]
    issues: list[str]
    timestamp: datetime
