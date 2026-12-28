"""Top-level API v1 router."""

from fastapi import APIRouter

from app.api.catalog import router as catalog_router
from app.api.health import router as health_router
from app.api.optimization import router as optimization_router

api_v1_router = APIRouter()
api_v1_router.include_router(health_router)
api_v1_router.include_router(catalog_router)
api_v1_router.include_router(optimization_router)
