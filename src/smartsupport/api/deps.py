"""Lazy resources shared by requests within one API process."""

from functools import cache, cached_property
from typing import Annotated

from fastapi import Depends

from smartsupport.api.errors import ModelUnavailable
from smartsupport.config import Settings
from smartsupport.domain.ports import Classifier, Embedder, TicketRepository
from smartsupport.services.search import SearchService
from smartsupport.services.triage import TriageService


class Resources:
    """Resolve only the dependencies used by a validated request."""

    @cached_property
    def repository(self) -> TicketRepository:
        from smartsupport.adapters.repository import SqlTicketRepository

        return SqlTicketRepository()

    @cached_property
    def embedder(self) -> Embedder:
        from smartsupport.adapters.embedders import FastEmbedEmbedder

        return FastEmbedEmbedder()

    @cached_property
    def classifier(self) -> Classifier:
        settings = Settings()
        if not settings.classifier_model_path.is_file():
            raise ModelUnavailable
        from smartsupport.ml.classifier import CalibratedTicketClassifier

        try:
            return CalibratedTicketClassifier.load(
                settings.classifier_model_path, expected_embedding_model=settings.embedding_model
            )
        except FileNotFoundError as exc:
            raise ModelUnavailable from exc

    @cached_property
    def search(self) -> SearchService:
        from smartsupport.adapters.vector_store import NumpyVectorStore

        tickets = self.repository.list_tickets(limit=self.repository.count())
        resolved = [ticket for ticket in tickets if ticket.resolution is not None]
        return SearchService.from_tickets(resolved, self.embedder, NumpyVectorStore())

    @cached_property
    def triage(self) -> TriageService:
        # Fail before creating the database or loading ONNX if the artifact is absent.
        return TriageService(
            self.classifier,
            self.embedder,
            self.repository,
            self.search,
            Settings().similarity_threshold,
        )


@cache
def get_resources() -> Resources:
    """Create an empty container. Each resource is cached only after successful loading."""
    return Resources()


Dependencies = Annotated[Resources, Depends(get_resources)]
