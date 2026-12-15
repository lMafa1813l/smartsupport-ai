"""Pruebas del contrato HTTP básico."""

from importlib.metadata import version

from fastapi.testclient import TestClient

from smartsupport.api.main import app


def test_health() -> None:
    """Comprueba el estado y la versión instalada."""
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": version("smartsupport")}


def test_unknown_route() -> None:
    """Comprueba el formato de errores del router."""
    with TestClient(app) as client:
        response = client.get("/missing")

    assert response.status_code == 404
    assert response.json() == {"error": {"code": "http_404", "message": "Not Found"}}
