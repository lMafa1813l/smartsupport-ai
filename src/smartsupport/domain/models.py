"""Validated support records and analysis output."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Category = Literal[
    "Account Access", "Billing", "Bug Report", "Performance", "Integration/API", "Feature Request"
]
Priority = Literal["Low", "Medium", "High", "Critical"]
Language = Literal["es", "en"]


class Ticket(BaseModel):
    """A support ticket, optionally resolved."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    lang: Language
    category: Category
    priority: Priority
    resolution: str | None = Field(default=None, min_length=1)


class SimilarTicket(BaseModel):
    """Resolved ticket with a cosine similarity score."""

    ticket: Ticket
    score: float = Field(ge=-1, le=1)


class AnalysisResult(BaseModel):
    """Predictions with calibrated probabilities for each task."""

    category: Category
    category_confidence: float = Field(ge=0, le=1)
    priority: Priority
    priority_confidence: float = Field(ge=0, le=1)
    similar_tickets: list[SimilarTicket]
    suggested_action: str
