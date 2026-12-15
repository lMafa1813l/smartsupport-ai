"""Punto de entrada de FastAPI."""

from importlib.metadata import version

from fastapi import FastAPI

from smartsupport.api.errors import register_error_handlers
from smartsupport.api.routers import search, tickets
from smartsupport.api.schemas import ErrorResponse
from smartsupport.config import Settings

app = FastAPI(title=Settings().app_name, version=version("smartsupport"))
register_error_handlers(app)
for router in (tickets.router, search.router):
    app.include_router(
        router, responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}}
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Indica si la API responde y qué versión está instalada."""
    return {"status": "ok", "version": app.version}
