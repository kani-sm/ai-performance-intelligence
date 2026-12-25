"""Health check service verifying live database connectivity."""

from datetime import UTC, datetime

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings


def check_health(db: Session, settings: Settings) -> dict[str, str]:
    """Return service and database health status without fabricating state."""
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
