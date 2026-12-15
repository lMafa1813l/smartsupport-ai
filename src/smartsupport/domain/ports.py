"""Structural contracts for inference, retrieval and persistence."""

from collections.abc import Sequence
from typing import Protocol

from .models import Ticket


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class VectorStore(Protocol):
    def add(self, ticket_id: str, vector: Sequence[float]) -> None: ...

    def search(self, query: Sequence[float], k: int) -> list[tuple[str, float]]:
        """Return ticket IDs and cosine scores in descending order."""
        ...


class TicketRepository(Protocol):
    def add(self, ticket: Ticket) -> None: ...

    def get_by_id(self, ticket_id: str) -> Ticket | None: ...

    def list_tickets(self, limit: int = 100, offset: int = 0) -> list[Ticket]: ...

    def count(self) -> int: ...
