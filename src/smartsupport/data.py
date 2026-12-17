"""Validated JSONL records for training and held-out evaluation."""

from pathlib import Path
from typing import TypeVar

from pydantic import ValidationError

from smartsupport.domain.models import Category, Language, Priority, Ticket

__all__ = [
    "SYNTHETIC_TICKETS",
    "Category",
    "EvalTicket",
    "Language",
    "Priority",
    "Ticket",
    "load_jsonl",
]

SYNTHETIC_TICKETS = Path("data/synthetic/tickets.jsonl")


class EvalTicket(Ticket):
    """A curated query with an explicit retrieval flag."""

    cross_lingual: bool


T = TypeVar("T", bound=Ticket)


def load_jsonl(path: Path, model: type[T]) -> list[T]:
    """Validate every line and identify the first invalid record."""
    records = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                records.append(model.model_validate_json(line))
            except ValidationError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    return records
