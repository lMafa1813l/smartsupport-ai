"""Offline REST integration tests with calibrated predictions and real SQLite storage."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import get_args

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from smartsupport.adapters.embedders import FakeEmbedder
from smartsupport.adapters.repository import SqlTicketRepository
from smartsupport.api.deps import Resources, get_resources
from smartsupport.api.main import app
from smartsupport.config import Settings
from smartsupport.domain.models import Category, Ticket
from smartsupport.ml.classifier import CalibratedTicketClassifier
from smartsupport.services.triage import PLAYBOOKS

TEXTS = [
    "Cobro duplicado",
    "Error 504",
    "Recibo pendiente",
    "Factura incorrecta",
    "Solicitud de informe",
    "Plan anual",
]


@pytest.fixture(scope="module")
def classifier() -> CalibratedTicketClassifier:
    vectors = FakeEmbedder(4).embed(TEXTS)
    return CalibratedTicketClassifier(embedding_model="fake", seed=42, cv=2).fit(
        vectors, ["Billing", "Bug Report"] * 3, ["Low", "High", "High"] * 2
    )


def example(index: int, text: str) -> Ticket:
    return Ticket(
        id=f"T{index}",
        text=text,
        lang="es",
        category="Billing",
        priority="Low",
        resolution=f"Resolución {index}",
    )


@pytest.fixture
def resources(monkeypatch: pytest.MonkeyPatch, classifier: CalibratedTicketClassifier) -> Resources:
    monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.55")
    deps = Resources()
    deps.repository = SqlTicketRepository()
    deps.embedder = FakeEmbedder(4)
    deps.classifier = classifier
    for index, text in enumerate(TEXTS):
        deps.repository.add(example(index, text))
    return deps


@pytest.fixture
def client(resources: Resources, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setitem(app.dependency_overrides, get_resources, lambda: resources)
    with TestClient(app) as client:
        yield client


def assert_error(response: Response, status: int, code: str, message: str) -> None:
    assert response.status_code == status
    assert response.json() == {"error": {"code": code, "message": message}}


def test_analyze_uses_calibration_and_cosine(client: TestClient, resources: Resources) -> None:
    text = "Cobro en tarjeta"
    predicted = resources.classifier.predict(resources.embedder.embed([text])[0])
    response = client.post("/tickets/analyze", json={"text": text})
    assert response.status_code == 200
    hits = client.get("/search", params={"q": text}).json()
    assert hits[0]["ticket_id"] == "T0"
    assert hits[0]["score"] < 0.55  # RRF is small even when cosine is high.
    assert response.json() == {
        "category": predicted.category,
        "suggested_priority": predicted.priority,
        "confidence": pytest.approx(predicted.confidence),
        "needs_human_review": predicted.needs_human_review,
        "similar_tickets": hits,
        "suggested_action": "Resolución 0",
    }
    assert resources.repository.count() == len(TEXTS)


def test_playbook_uses_hybrid_winner_not_semantic_winner(client: TestClient) -> None:
    query = "Cobro"
    rankings = client.get("/search/compare", params={"q": query, "k": 6}).json()
    semantic = rankings["semantic"]
    assert semantic[0]["score"] > 0.55
    assert next(hit["score"] for hit in semantic if hit["ticket_id"] == "T0") < 0.55
    result = client.post("/tickets/analyze", json={"text": query}).json()
    winner = result["similar_tickets"][0]
    assert winner["ticket_id"] == "T0"
    assert set(PLAYBOOKS) == set(get_args(Category))
    assert result["suggested_action"] == PLAYBOOKS[result["category"]]


def test_analysis_reuses_resolution_of_cosine_tie_winner(client: TestClient) -> None:
    query = "Cobro extra"
    rankings = client.get("/search/compare", params={"q": query, "k": 5}).json()
    assert rankings["keyword"][0]["ticket_id"] == "T0"
    assert all(hit["ticket_id"] != "T0" for hit in rankings["semantic"])
    assert rankings["semantic"][0]["ticket_id"] == "T4"
    result = client.post("/tickets/analyze", json={"text": query}).json()
    assert result["similar_tickets"] == rankings["hybrid"]
    assert result["similar_tickets"][0]["ticket_id"] == "T4"
    assert result["suggested_action"] == "Resolución 4"


def test_configured_threshold_includes_equality(
    client: TestClient, resources: Resources, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = "Cobro"
    vector = resources.embedder.embed([text])[0]
    _, cosine = resources.search.hybrid_with_cosine(text, vector)
    monkeypatch.setenv("SIMILARITY_THRESHOLD", str(cosine))
    result = client.post("/tickets/analyze", json={"text": text}).json()
    assert result["suggested_action"] == "Resolución 0"


def test_create_and_read_without_indexing(client: TestClient, resources: Resources) -> None:
    text = "Unrecognized debit"
    response = client.post("/tickets", json={"text": text, "lang": "en"})
    assert response.status_code == 201
    ticket = response.json()["ticket"]
    analysis = response.json()["analysis"]
    assert ticket == {
        "id": ticket["id"],
        "text": text,
        "lang": "en",
        "resolution": None,
        "category": analysis["category"],
        "priority": analysis["suggested_priority"],
    }
    assert ticket["id"] not in {hit["ticket_id"] for hit in analysis["similar_tickets"]}
    assert client.get(f"/tickets/{ticket['id']}").json() == ticket
    search = resources.search
    second = client.post("/tickets", json={"text": text}).json()
    assert second["ticket"]["lang"] == "es"
    assert second["ticket"]["id"] != ticket["id"]
    assert second["analysis"] == analysis
    assert resources.search is search
    assert resources.repository.count() == len(TEXTS) + 2
    rankings = client.get("/search/compare", params={"q": text, "k": 20}).json()
    assert rankings["keyword"] == []
    assert len(rankings["semantic"]) == len(TEXTS)
    assert all(hit["ticket_id"].startswith("T") for hit in rankings["hybrid"])


def test_empty_resolved_index(client: TestClient, resources: Resources) -> None:
    resources.repository = SqlTicketRepository()
    resources.repository.add(example(0, TEXTS[0]).model_copy(update={"resolution": None}))
    result = client.post("/tickets/analyze", json={"text": TEXTS[0]}).json()
    assert result["similar_tickets"] == []
    assert result["suggested_action"] == PLAYBOOKS[result["category"]]


def test_pagination_and_missing_id(client: TestClient) -> None:
    tickets = client.get("/tickets").json()
    assert [ticket["id"] for ticket in tickets] == [f"T{i}" for i in range(len(TEXTS))]
    assert client.get("/tickets?limit=2&offset=2").json() == tickets[2:4]
    assert client.get("/tickets?offset=6").json() == []
    assert_error(client.get("/tickets/missing"), 404, "http_404", "Ticket not found")


def test_search_modes_and_compare(client: TestClient) -> None:
    params = {"q": "Cobro", "k": 2}
    rankings = client.get("/search/compare", params=params).json()
    assert rankings.keys() == {"keyword", "semantic", "hybrid"}
    assert [hit["ticket_id"] for hit in rankings["keyword"]] == ["T0"]
    assert [hit["ticket_id"] for hit in rankings["semantic"]] == ["T1", "T0"]
    assert [hit["ticket_id"] for hit in rankings["hybrid"]] == ["T0", "T1"]
    for mode, hits in rankings.items():
        assert client.get("/search", params={**params, "mode": mode}).json() == hits
    assert client.get("/search", params=params).json() == rankings["hybrid"]


@pytest.mark.parametrize(
    "text",
    ["", " \t\n", "x" * (Settings().max_ticket_text_length + 1)],
    ids=["empty", "blank", "too_long"],
)
def test_invalid_text(client: TestClient, text: str) -> None:
    for path in ("/tickets", "/tickets/analyze"):
        assert_error(
            client.post(path, json={"text": text}), 422, "validation_error", "Invalid request"
        )
    assert_error(
        client.get("/search", params={"q": text}), 422, "validation_error", "Invalid request"
    )


def test_invalid_parameters(client: TestClient) -> None:
    for path in (
        "/tickets?limit=0",
        "/tickets?offset=-1",
        "/search?q=q&mode=foo",
        "/search/compare?q=q&k=0",
    ):
        assert_error(client.get(path), 422, "validation_error", "Invalid request")


def test_lazy_loading_and_missing_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "lazy.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db.as_posix()}")
    monkeypatch.setenv("CLASSIFIER_MODEL_PATH", str(tmp_path / "missing.joblib"))
    deps = Resources()
    monkeypatch.setitem(app.dependency_overrides, get_resources, lambda: deps)
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").status_code == 200
        for path in ("/tickets/analyze", "/tickets"):
            assert_error(
                client.post(path, json={"text": "Error"}),
                503,
                "model_unavailable",
                "Classifier missing. Run python scripts/train.py",
            )
        assert not db.exists()
        assert not vars(deps)
        assert client.get("/tickets").json() == []
        assert set(vars(deps)) == {"repository"}
        deps.embedder = FakeEmbedder(4)
        assert client.get("/search?q=Error").json() == []
        assert "classifier" not in vars(deps)


def test_unexpected_error(resources: Resources, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> int:
        raise RuntimeError("private database details")

    monkeypatch.setattr(resources.repository, "count", fail)
    monkeypatch.setitem(app.dependency_overrides, get_resources, lambda: resources)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/search?q=Error")
        assert_error(response, 500, "internal_error", "Internal server error")


def test_existing_sqlite_preserves_resolutions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "legacy.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db.as_posix()}")
    original = example(0, TEXTS[0])
    with sqlite3.connect(db) as connection:
        connection.execute(
            "CREATE TABLE tickets (id TEXT PRIMARY KEY, text TEXT, lang TEXT, category TEXT, "
            "priority TEXT, resolution TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?)", tuple(original.model_dump().values())
        )
    repository = SqlTicketRepository()
    pending = example(1, TEXTS[1]).model_copy(update={"resolution": None})
    repository.add(pending)
    assert SqlTicketRepository().list_tickets() == [original, pending]
