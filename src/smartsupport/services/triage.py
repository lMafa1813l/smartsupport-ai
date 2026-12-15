"""Calibrated triage over a fixed index of resolved tickets."""

from uuid import uuid4

from pydantic import BaseModel, Field

from smartsupport.domain.models import Category, Language, Priority, Ticket
from smartsupport.domain.ports import Classifier, Embedder, TicketRepository
from smartsupport.services.search import SearchHit, SearchService

# First steps for agents when the hybrid winner has no sufficiently similar resolution.
PLAYBOOKS: dict[Category, str] = {
    "Account Access": "Verificar la identidad y revisar el último intento de acceso.",
    "Billing": "Comprobar la factura y cotejar los cargos con el historial de pagos.",
    "Bug Report": "Solicitar pasos para reproducir el fallo y la versión afectada.",
    "Performance": "Identificar la operación lenta y revisar su latencia en el periodo afectado.",
    "Integration/API": "Revisar el endpoint, el código HTTP y el identificador de la solicitud.",
    "Feature Request": "Registrar el caso de uso y el impacto esperado para producto.",
}


class TriageResult(BaseModel):
    """Calibrated prediction and supporting hits in RRF order."""

    category: Category
    suggested_priority: Priority
    confidence: float = Field(ge=0, le=1)
    needs_human_review: bool
    similar_tickets: list[SearchHit]
    suggested_action: str


class TriageService:
    """Analyze without side effects, or save the prediction as an open ticket."""

    def __init__(
        self,
        classifier: Classifier,
        embedder: Embedder,
        repository: TicketRepository,
        search: SearchService,
        similarity_threshold: float,
    ) -> None:
        self._classifier = classifier
        self._embedder = embedder
        self._repository = repository
        self._search = search
        self._threshold = similarity_threshold

    def analyze(self, text: str) -> TriageResult:
        """Use cosine only for the action, keeping the hybrid ranking intact."""
        (vector,) = self._embedder.embed([text])
        prediction = self._classifier.predict(vector)
        hits, cosine = self._search.hybrid_with_cosine(text, vector)
        action = PLAYBOOKS[prediction.category]
        if cosine is not None and cosine >= self._threshold:
            winner = self._repository.get_by_id(hits[0].ticket_id)
            if winner and winner.resolution:
                action = winner.resolution
        return TriageResult(
            category=prediction.category,
            suggested_priority=prediction.priority,
            confidence=prediction.confidence,
            needs_human_review=prediction.needs_human_review,
            similar_tickets=hits,
            suggested_action=action,
        )

    def create(self, text: str, lang: Language) -> tuple[Ticket, TriageResult]:
        """Analyze before inserting. Open tickets never update the search indexes."""
        analysis = self.analyze(text)
        ticket = Ticket(
            id=str(uuid4()),
            text=text,
            lang=lang,
            category=analysis.category,
            priority=analysis.suggested_priority,
            resolution=None,
        )
        self._repository.add(ticket)
        return ticket, analysis
