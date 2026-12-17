"""Keyword, semantic and hybrid retrieval over the same resolved tickets."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Self

from smartsupport.domain.models import Ticket
from smartsupport.domain.ports import Embedder, VectorStore
from smartsupport.ml.bm25 import BM25Retriever
from smartsupport.ml.hybrid import reciprocal_rank_fusion

SearchMode = Literal["keyword", "semantic", "hybrid"]


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A mode-specific score and one-based positions in the contributing rankings."""

    ticket_id: str
    score: float
    rank: int
    keyword_rank: int | None = None
    semantic_rank: int | None = None


class SearchService:
    """Search prebuilt indexes or construct both from a single ticket collection."""

    def __init__(self, embedder: Embedder, vector_store: VectorStore, bm25: BM25Retriever) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25 = bm25

    @classmethod
    def from_tickets(
        cls, tickets: Sequence[Ticket], embedder: Embedder, vector_store: VectorStore
    ) -> Self:
        """Index training or repository tickets using an initially empty vector store."""
        bm25 = BM25Retriever(tickets)
        vectors = embedder.embed([ticket.text for ticket in tickets])
        for ticket, vector in zip(tickets, vectors, strict=True):
            vector_store.add(ticket.id, vector)
        return cls(embedder, vector_store, bm25)

    def _keyword(self, query: str, k: int) -> list[SearchHit]:
        matches = self._bm25.search(query, k)
        return [
            SearchHit(ticket_id, score, rank, keyword_rank=rank)
            for rank, (ticket_id, score) in enumerate(matches, start=1)
        ]

    def _semantic(
        self, query: str, k: int, vector: Sequence[float] | None = None
    ) -> list[SearchHit]:
        if k < 0:
            raise ValueError("k must be nonnegative")
        if not query.strip() or not k:
            return []
        if vector is None:
            (vector,) = self._embedder.embed([query])
        matches = self._vector_store.search(vector, k)
        return [
            SearchHit(ticket_id, score, rank, semantic_rank=rank)
            for rank, (ticket_id, score) in enumerate(matches, start=1)
        ]

    def search(self, query: str, mode: SearchMode = "hybrid", k: int = 5) -> list[SearchHit]:
        """Run just the retrievers required by the selected mode."""
        if mode == "keyword":
            return self._keyword(query, k)
        if mode == "semantic":
            return self._semantic(query, k)
        if mode == "hybrid":
            return self.compare(query, k)["hybrid"]
        raise ValueError(f"Unknown search mode: {mode}")

    def _hybrid(
        self, keyword: list[SearchHit], semantic: list[SearchHit], vector: Sequence[float], k: int
    ) -> tuple[list[SearchHit], float | None]:
        keyword_ranks = {hit.ticket_id: hit.rank for hit in keyword}
        semantic_ranks = {hit.ticket_id: hit.rank for hit in semantic}
        cosines = {hit.ticket_id: hit.score for hit in semantic}
        for ticket_id in keyword_ranks.keys() - semantic_ranks.keys():
            cosines[ticket_id] = self._vector_store.cosine(ticket_id, vector)
        fused = reciprocal_rank_fusion(
            [list(keyword_ranks), list(semantic_ranks)], tie_breaker_scores=cosines
        )
        hits = [
            SearchHit(
                ticket_id,
                score,
                rank,
                keyword_rank=keyword_ranks.get(ticket_id),
                semantic_rank=semantic_ranks.get(ticket_id),
            )
            for rank, (ticket_id, score) in enumerate(fused[:k], start=1)
        ]
        return hits, cosines[hits[0].ticket_id] if hits else None

    def compare(self, query: str, k: int = 5) -> dict[SearchMode, list[SearchHit]]:
        """Fuse the two visible top-k lists once, keeping RRF's offset fixed at 60."""
        keyword = self._keyword(query, k)
        if not query.strip() or not k:
            return {"keyword": keyword, "semantic": [], "hybrid": []}
        (vector,) = self._embedder.embed([query])
        semantic = self._semantic(query, k, vector)
        hybrid, _ = self._hybrid(keyword, semantic, vector, k)
        return {
            "keyword": keyword,
            "semantic": semantic,
            "hybrid": hybrid,
        }

    def hybrid_with_cosine(
        self, query: str, vector: Sequence[float], k: int = 5
    ) -> tuple[list[SearchHit], float | None]:
        """Reuse the classification vector and return the RRF winner's cosine."""
        return self._hybrid(self._keyword(query, k), self._semantic(query, k, vector), vector, k)
