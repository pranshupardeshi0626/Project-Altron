from fastapi import APIRouter, Response, status

from backend.core.config import settings
from backend.db.session import check_db_connection
from backend.schemas.common import HealthResponse, ReadinessResponse
from backend.services.llm_client import resolve_provider

router = APIRouter(tags=["health"])


@router.get("/")
def root() -> dict[str, str]:
    return {
        "message": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "status": "ok",
    }


@router.get("/health", response_model=HealthResponse)
def liveness() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service=settings.PROJECT_NAME,
        version=settings.VERSION,
        llm_provider=resolve_provider(),
    )


@router.get("/health/ready", response_model=ReadinessResponse)
def readiness(response: Response) -> ReadinessResponse:
    db_ok = check_db_connection()
    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadinessResponse(status="degraded", database="unavailable")
    return ReadinessResponse(status="ready", database="connected")
