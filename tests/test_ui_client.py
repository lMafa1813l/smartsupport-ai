"""Exercise the UI HTTP client without a server."""

import json

import httpx
import pytest

from ui.client import ApiError, TicketClient


def test_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_BASE_URL", "http://example.test/v1/")
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, str(request.url), json.loads(request.content or "null")))
        if request.url.path.endswith("/tickets"):
            if request.method == "POST":
                return httpx.Response(201, json={"ticket": {"id": "abc"}})
            return httpx.Response(200, json=[{"id": "abc"}])
        return httpx.Response(200, json={"ok": True})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        api = TicketClient(http)
        assert api.analyze("Help") == {"ok": True}
        assert api.create("Help", "en")["ticket"]["id"] == "abc"
        assert api.compare("error 504", 3) == {"ok": True}
        assert api.list_tickets(10, 20) == [{"id": "abc"}]
        assert api.detail("abc") == {"ok": True}
        assert api.health() == {"ok": True}

    base = "http://example.test/v1"
    assert requests == [
        ("POST", base + "/tickets/analyze", {"text": "Help"}),
        ("POST", base + "/tickets", {"text": "Help", "lang": "en"}),
        ("GET", base + "/search/compare?q=error+504&k=3", None),
        ("GET", base + "/tickets?limit=10&offset=20", None),
        ("GET", base + "/tickets/abc", None),
        ("GET", base + "/health", None),
    ]


@pytest.mark.parametrize("status", [422, 503, 404])
def test_uniform_error(status: int) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"code": "example", "message": "detalle"}})

    with (
        httpx.Client(transport=httpx.MockTransport(handle)) as http,
        pytest.raises(ApiError, match="detalle") as caught,
    ):
        TicketClient(http).analyze("Help")
    assert caught.value.status == status
    assert caught.value.code == "example"


def test_non_json_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_BASE_URL", raising=False)

    def handle(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://127.0.0.1:8000/health"
        return httpx.Response(502, text="gateway")

    with (
        httpx.Client(transport=httpx.MockTransport(handle)) as http,
        pytest.raises(ApiError, match="HTTP 502"),
    ):
        TicketClient(http).health()


@pytest.mark.parametrize(
    "error,code", [(httpx.ConnectError, "network"), (httpx.ReadTimeout, "timeout")]
)
def test_transport_failure(error: type[httpx.RequestError], code: str) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise error("offline", request=request)

    with (
        httpx.Client(transport=httpx.MockTransport(handle)) as http,
        pytest.raises(ApiError) as caught,
    ):
        TicketClient(http).health()
    assert caught.value.code == code
