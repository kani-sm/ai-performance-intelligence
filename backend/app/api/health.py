"""Health (liveness/connectivity) and readiness (schema/migration) endpoints."""

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.orm import Session

from app.api.schemas.health import HealthResponse, ReadinessResponse
from app.core.config import Settings, get_settings
from app.data.database import get_db
from app.services.health_service import check_health, check_readiness

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def get_health(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Return service metadata and live database connectivity status."""
    payload = check_health(db=db, settings=settings)
    return HealthResponse.model_validate(payload)


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Service readiness check",
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
)
def get_readiness(
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ReadinessResponse:
    """Verify database connectivity, required tables, and Alembic head revision."""
    payload = check_readiness(db=db, settings=settings)
    if payload["status"] != "ready":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse.model_validate(payload)
