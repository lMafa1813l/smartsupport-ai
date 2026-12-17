"""Deterministic retrieval checks using a tiny corpus and hand-picked vectors."""

from collections.abc import Sequence
from typing import ClassVar

import pytest

from smartsupport.adapters.vector_store import NumpyVectorStore
from smartsupport.data import EvalTicket, Ticket
from smartsupport.ml.bm25 import BM25Retriever, tokenize
from smartsupport.ml.hybrid import reciprocal_rank_fusion
from smartsupport.services.search import SearchHit, SearchService


def ticket(ticket_id: str, text: str) -> Ticket:
    """Build a resolved example whose metadata is never searched."""
    return Ticket(
        id=ticket_id,
        text=text,
        lang="es",
        category="Bug Report",
        priority="Medium",
        resolution="Corregido",
    )


class ControlledEmbedder:
    """The first axis represents timeouts and the second duplicate charges."""

    vectors: ClassVar[dict[str, list[float]]] = {
        "Error 504 de pasarela": [1.0, 1.0],
        "Error 401 de autenticación": [-1.0, 0.0],
        "Cobro duplicado": [0.0, 1.0],
        "Tiempo de espera agotado": [1.0, 0.0],
        "Error 504": [1.0, 0.0],
        "Cargo repetido": [0.0, 1.0],
    }

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.vectors[text] for text in texts]


@pytest.fixture
def service() -> SearchService:
    tickets = [
        ticket("B", "Error 504 de pasarela"),
        ticket("A", "Error 401 de autenticación"),
        ticket("C", "Cobro duplicado"),
        ticket("D", "Tiempo de espera agotado"),
    ]
    return SearchService.from_tickets(tickets, ControlledEmbedder(), NumpyVectorStore())


def test_tokenize() -> None:
    assert tokenize("sesión") == ["sesion"]
    assert tokenize("contraseña") == ["contrasena"]
    assert tokenize("Error 504") == ["error", "504"]
    assert tokenize("OAuth2") == ["oauth2"]
    assert tokenize("La sesio\u0301n, the API_401 / 東京") == [
        "la",
        "sesion",
        "the",
        "api",
        "401",
        "東京",
    ]


def test_rrf_manual_scores_and_ties() -> None:
    rankings = [["B", "A", "C", "E"], ["A", "B", "D", "C"]]
    assert reciprocal_rank_fusion(rankings, k=60) == [
        ("A", 1 / 62 + 1 / 61),
        ("B", 1 / 61 + 1 / 62),
        ("C", 1 / 63 + 1 / 64),
        ("D", 1 / 63),
        ("E", 1 / 64),
    ]
    assert reciprocal_rank_fusion([[], ["A"]], k=1) == [("A", 1 / 2)]
    assert reciprocal_rank_fusion([]) == []


def test_bm25_ties_and_small_corpora() -> None:
    retriever = BM25Retriever([ticket("Z", "Sesión"), ticket("A", "sesion")])
    hits = retriever.search("SESIÓN")
    assert [key for key, _ in hits] == ["A", "Z"]
    assert hits[0][1] == hits[1][1]
    assert retriever.search("sesion", k=1) == hits[:1]
    assert retriever.search("corregido") == []
    assert retriever.search("!!!") == []
    assert BM25Retriever([]).search("sesion") == []
    assert BM25Retriever([ticket("A", "...")]).search("sesion") == []


def test_evaluation_query_rejected_before_embedding() -> None:
    query = EvalTicket(**ticket("Q", "Reserved query").model_dump(), cross_lingual=False)
    tickets = [ticket("C", "Cobro duplicado"), query]
    with pytest.raises(ValueError, match="Evaluation queries"):
        SearchService.from_tickets(tickets, ControlledEmbedder(), NumpyVectorStore())


def test_keyword_wins_on_exact_code(service: SearchService) -> None:
    keyword = service.search("Error 504", mode="keyword")
    assert [hit.ticket_id for hit in keyword] == ["B", "A"]
    assert keyword[0].rank == keyword[0].keyword_rank == 1
    assert keyword[0].score > keyword[1].score
    assert service.search("Error 504", mode="semantic", k=1) == [
        SearchHit("D", 1.0, 1, semantic_rank=1)
    ]


def test_semantic_wins_on_synonyms_without_overlap(service: SearchService) -> None:
    assert service.search("Cargo repetido", mode="keyword") == []
    assert service.search("Cargo repetido", mode="semantic", k=1) == [
        SearchHit("C", 1.0, 1, semantic_rank=1)
    ]


def test_rrf_tie_uses_real_cosines_for_disjoint_top_one(monkeypatch: pytest.MonkeyPatch) -> None:
    # A zero placeholder for the BM25-only match would beat either negative cosine.
    monkeypatch.setitem(ControlledEmbedder.vectors, "Error 504 de pasarela", [-1.0, 0.0])
    monkeypatch.setitem(ControlledEmbedder.vectors, "Tiempo de espera agotado", [-1.0, 1.0])
    service = SearchService.from_tickets(
        [ticket("B", "Error 504 de pasarela"), ticket("D", "Tiempo de espera agotado")],
        ControlledEmbedder(),
        NumpyVectorStore(),
    )
    rankings = service.compare("Error 504", k=1)
    assert [hit.ticket_id for hit in rankings["keyword"]] == ["B"]
    assert [hit.ticket_id for hit in rankings["semantic"]] == ["D"]
    assert reciprocal_rank_fusion([["B"], ["D"]]) == [("B", 1 / 61), ("D", 1 / 61)]
    assert rankings["hybrid"] == [SearchHit("D", 1 / 61, 1, semantic_rank=1)]
    hits, cosine = service.hybrid_with_cosine("Error 504", [1.0, 0.0], k=1)
    assert hits == rankings["hybrid"]
    assert cosine == pytest.approx(-1 / 2**0.5)


def test_hybrid_combines_both_rankings(service: SearchService) -> None:
    rankings = service.compare("Error 504", k=3)
    assert rankings.keys() == {"keyword", "semantic", "hybrid"}
    assert [hit.ticket_id for hit in rankings["keyword"]] == ["B", "A"]
    assert [hit.ticket_id for hit in rankings["semantic"]] == ["D", "B", "C"]
    assert rankings["hybrid"] == [
        SearchHit("B", 1 / 61 + 1 / 62, 1, keyword_rank=1, semantic_rank=2),
        SearchHit("D", 1 / 61, 2, semantic_rank=1),
        SearchHit("A", 1 / 62, 3, keyword_rank=2),
    ]
    assert service.search("Error 504", mode="hybrid", k=3) == rankings["hybrid"]


def test_empty_queries_and_limits(service: SearchService) -> None:
    empty = {"keyword": [], "semantic": [], "hybrid": []}
    assert service.compare("") == service.compare(" \t") == empty
    assert service.compare("unused", k=0) == empty
    rankings = service.compare("Cargo repetido", k=100)
    assert rankings["keyword"] == []
    assert len(rankings["semantic"]) == len(rankings["hybrid"]) == 4
    assert rankings["hybrid"][0] == SearchHit("C", 1 / 61, 1, semantic_rank=1)
    with pytest.raises(ValueError, match="nonnegative"):
        service.search("Error 504", k=-1)
