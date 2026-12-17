"""HTTP boundary for the support API."""

from typing import Any
from urllib.parse import quote

import httpx

from ui.config import api_base_url

Record = dict[str, Any]


class ApiError(Exception):
    """Failure safe to display in the interface."""

    def __init__(self, code: str, message: str, status: int | None = None) -> None:
        self.code = code
        self.message = message
        self.status = status
        label = {422: "Datos inválidos", 503: "Servicio no disponible"}.get(status)
        prefix = f"HTTP {status} · " if status else ""
        super().__init__(f"{prefix}{label or code} · {message}")


class TicketClient:
    """Use one HTTP session per Streamlit run."""

    def __init__(self, http: httpx.Client) -> None:
        self.http = http
        self.base_url = api_base_url().rstrip("/")

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self.http.request(method, self.base_url + path, **kwargs)
        except httpx.TimeoutException as exc:
            raise ApiError("timeout", "La API tardó demasiado en responder.") from exc
        except httpx.RequestError as exc:
            raise ApiError(
                "network", "No se pudo contactar con la API. Revisa API_BASE_URL."
            ) from exc

        try:
            body = response.json()
        except ValueError:
            body = None
        if not response.is_success:
            error = body.get("error") if isinstance(body, dict) else None
            if isinstance(error, dict) and "code" in error and "message" in error:
                raise ApiError(error["code"], error["message"], response.status_code)
            raise ApiError("http_error", response.reason_phrase, response.status_code)
        if body is None:
            raise ApiError("invalid_response", "La API no devolvió datos JSON.")
        return body

    def analyze(self, text: str) -> Record:
        return self._request("POST", "/tickets/analyze", json={"text": text})

    def create(self, text: str, lang: str = "es") -> Record:
        return self._request("POST", "/tickets", json={"text": text, "lang": lang})

    def compare(self, query: str, k: int) -> dict[str, list[Record]]:
        return self._request("GET", "/search/compare", params={"q": query, "k": k})

    def list_tickets(self, limit: int = 20, offset: int = 0) -> list[Record]:
        return self._request("GET", "/tickets", params={"limit": limit, "offset": offset})

    def detail(self, ticket_id: str) -> Record:
        return self._request("GET", f"/tickets/{quote(ticket_id, safe='')}")

    def health(self) -> Record:
        return self._request("GET", "/health")
