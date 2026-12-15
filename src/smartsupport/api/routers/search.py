"""Retrieval over resolved tickets only."""

from typing import Annotated

from fastapi import APIRouter, Query

from smartsupport.api.deps import Dependencies
from smartsupport.api.schemas import SearchComparison, TicketText
from smartsupport.services.search import SearchHit, SearchMode

router = APIRouter(prefix="/search", tags=["search"])
TopK = Annotated[int, Query(gt=0)]


@router.get("")
def search(
    q: TicketText, deps: Dependencies, mode: SearchMode = "hybrid", k: TopK = 5
) -> list[SearchHit]:
    """Return BM25, cosine or RRF scores in descending order."""
    return deps.search.search(q, mode=mode, k=k)


@router.get("/compare")
def compare(q: TicketText, deps: Dependencies, k: TopK = 5) -> SearchComparison:
    """Return all three rankings for the same query and depth."""
    return SearchComparison(**deps.search.compare(q, k=k))
