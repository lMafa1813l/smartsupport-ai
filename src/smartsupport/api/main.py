"""Punto de entrada de FastAPI."""

from importlib.metadata import version

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from smartsupport.config import Settings

app = FastAPI(title=Settings().app_name, version=version("smartsupport"))


def error_response(status: int, code: str, message: str) -> JSONResponse:
    """Construye el cuerpo común de los errores."""
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
    """Conserva el estado y las cabeceras del error HTTP."""
    response = error_response(exc.status_code, f"http_{exc.status_code}", str(exc.detail))
    if exc.headers:
        response.headers.update(exc.headers)
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Evita devolver los datos de entrada."""
    return error_response(422, "validation_error", "Invalid request")


@app.exception_handler(Exception)
async def internal_error(request: Request, exc: Exception) -> JSONResponse:
    """Oculta detalles internos al cliente."""
    return error_response(500, "internal_error", "Internal server error")


@app.get("/health")
def health() -> dict[str, str]:
    """Indica si la API responde y qué versión está instalada."""
    return {"status": "ok", "version": app.version}
