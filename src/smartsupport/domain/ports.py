"""Structural contracts for inference, retrieval and persistence."""

from collections.abc import Sequence
from typing import NamedTuple, Protocol

from .models import Category, Priority, Ticket


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class Classification(NamedTuple):
    """Calibrated predictions for a single ticket."""

    category: Category
    confidence: float
    priority: Priority
    priority_confidence: float
    needs_human_review: bool


class Classifier(Protocol):
    def predict(self, embedding: Sequence[float]) -> Classification: ...


class VectorStore(Protocol):
    def add(self, ticket_id: str, vector: Sequence[float]) -> None: ...

    def cosine(self, ticket_id: str, query: Sequence[float]) -> float:
        """Score one indexed ticket, even outside the semantic top k."""
        ...

    def search(self, query: Sequence[float], k: int) -> list[tuple[str, float]]:
        """Return ticket IDs and cosine scores in descending order."""
        ...


class TicketRepository(Protocol):
    def add(self, ticket: Ticket) -> None: ...

    def get_by_id(self, ticket_id: str) -> Ticket | None: ...

    def list_tickets(self, limit: int = 100, offset: int = 0) -> list[Ticket]: ...

    def count(self) -> int: ...
