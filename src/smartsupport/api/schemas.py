"""REST request and response contracts."""

from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, StringConstraints

from smartsupport.config import Settings
from smartsupport.domain.models import Language, Ticket
from smartsupport.services.search import SearchHit
from smartsupport.services.triage import TriageResult

TicketText = Annotated[
    str,
    StringConstraints(min_length=1, max_length=Settings().max_ticket_text_length, pattern=r"\S"),
    AfterValidator(str.strip),
]


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


class AnalyzeRequest(BaseModel):
    """Only the ticket text contributes to the prediction."""

    model_config = ConfigDict(extra="forbid")
    text: TicketText


class CreateRequest(AnalyzeRequest):
    """Default to Spanish when the caller omits the language."""

    lang: Language = "es"


class CreatedTicket(BaseModel):
    ticket: Ticket
    analysis: TriageResult


class SearchComparison(BaseModel):
    keyword: list[SearchHit]
    semantic: list[SearchHit]
    hybrid: list[SearchHit]
