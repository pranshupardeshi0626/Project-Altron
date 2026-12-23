import logging
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.core.logging import request_id_ctx

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base application exception mapped to a structured HTTP error response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_code: str = "internal_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class ResourceNotFoundError(AppError):
    def __init__(self, message: str = "Resource not found") -> None:
        super().__init__(message, status_code=404, error_code="not_found")


class ValidationError(AppError):
    def __init__(self, message: str = "Invalid request") -> None:
        super().__init__(message, status_code=400, error_code="validation_error")


class ConflictError(AppError):
    def __init__(self, message: str = "Resource state conflict") -> None:
        super().__init__(message, status_code=409, error_code="conflict")


class DocumentProcessingError(AppError):
    def __init__(self, message: str = "Failed to process uploaded document") -> None:
        super().__init__(message, status_code=400, error_code="document_error")


class AIServiceUnavailableError(AppError):
    def __init__(
        self, message: str = "AI service is busy. Please try again in a moment."
    ) -> None:
        super().__init__(message, status_code=503, error_code="ai_unavailable")


class AIResponseParseError(AppError):
    def __init__(self, message: str = "Failed to generate a valid AI response") -> None:
        super().__init__(message, status_code=502, error_code="ai_parse_error")


def _error_payload(status_code: int, error_code: str, message: str) -> JSONResponse:
    request_id = request_id_ctx.get("-")
    return JSONResponse(
        status_code=status_code,
        content={
            "detail": message,
            "error": {
                "code": error_code,
                "message": message,
                "request_id": request_id,
            },
        },
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register domain and fallback exception handlers on the FastAPI app."""

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.error("Application error (%s): %s", exc.error_code, exc.message)
        else:
            logger.warning("Client error (%s): %s", exc.error_code, exc.message)
        return _error_payload(exc.status_code, exc.error_code, exc.message)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return _error_payload(
            500,
            "internal_server_error",
            "An unexpected internal error occurred.",
        )
