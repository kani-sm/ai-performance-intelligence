"""Health check endpoint."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.schemas.health import HealthResponse
from app.core.config import Settings, get_settings
from app.data.database import get_db
from app.services.health_service import check_health

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def get_health(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Return service metadata and live SQLite connectivity status."""
    payload = check_health(db=db, settings=settings)
    return HealthResponse.model_validate(payload)
