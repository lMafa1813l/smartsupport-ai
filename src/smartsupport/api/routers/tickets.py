"""Ticket analysis, creation and retrieval."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from smartsupport.api.deps import Dependencies
from smartsupport.api.schemas import AnalyzeRequest, CreatedTicket, CreateRequest, ErrorResponse
from smartsupport.domain.models import Ticket
from smartsupport.services.triage import TriageResult

router = APIRouter(prefix="/tickets", tags=["tickets"])


@router.post("/analyze", responses={503: {"model": ErrorResponse}})
def analyze(body: AnalyzeRequest, deps: Dependencies) -> TriageResult:
    """Analyze a ticket without storing it."""
    return deps.triage.analyze(body.text)


@router.post("", status_code=201, responses={503: {"model": ErrorResponse}})
def create(body: CreateRequest, deps: Dependencies) -> CreatedTicket:
    """Create an open ticket and return its initial analysis."""
    ticket, analysis = deps.triage.create(body.text, body.lang)
    return CreatedTicket(ticket=ticket, analysis=analysis)


@router.get("")
def list_tickets(
    deps: Dependencies,
    limit: Annotated[int, Query(gt=0)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Ticket]:
    """List open and resolved tickets in stable ID order."""
    return deps.repository.list_tickets(limit=limit, offset=offset)


@router.get("/{id}", responses={404: {"model": ErrorResponse}})
def detail(id: str, deps: Dependencies) -> Ticket:
    """Look up one stored ticket."""
    ticket = deps.repository.get_by_id(id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return ticket
