"""Uniform HTTP errors without request data or internal exception details."""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from smartsupport.api.schemas import ErrorDetail, ErrorResponse


class ModelUnavailable(Exception):
    """The configured classifier artifact is missing."""


def error_response(status: int, code: str, message: str) -> JSONResponse:
    """Build the common error envelope."""
    body = ErrorResponse(error=ErrorDetail(code=code, message=message))
    return JSONResponse(status_code=status, content=body.model_dump())


def register_error_handlers(app: FastAPI) -> None:
    """Apply the same contract to framework and application errors."""

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        response = error_response(exc.status_code, f"http_{exc.status_code}", str(exc.detail))
        if exc.headers:
            response.headers.update(exc.headers)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(422, "validation_error", "Invalid request")

    @app.exception_handler(ModelUnavailable)
    async def missing_model(request: Request, exc: ModelUnavailable) -> JSONResponse:
        return error_response(
            503, "model_unavailable", "Classifier missing. Run python scripts/train.py"
        )

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception) -> JSONResponse:
        return error_response(500, "internal_error", "Internal server error")
