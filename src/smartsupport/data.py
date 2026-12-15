"""Validated JSONL records for training and held-out evaluation."""

from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

Category = Literal[
    "Account Access", "Billing", "Bug Report", "Performance", "Integration/API", "Feature Request"
]
Priority = Literal["Low", "Medium", "High", "Critical"]
Language = Literal["es", "en"]


class Ticket(BaseModel):
    """A resolved support example."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    lang: Language
    category: Category
    priority: Priority
    resolution: str = Field(min_length=1)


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
