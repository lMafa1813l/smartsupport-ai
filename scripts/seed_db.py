"""Populate the configured database with missing synthetic tickets."""

from pathlib import Path

from smartsupport.adapters.repository import SqlTicketRepository
from smartsupport.data import load_jsonl
from smartsupport.domain.models import Ticket
from smartsupport.domain.ports import TicketRepository

SOURCE = Path(__file__).resolve().parents[1] / "data/synthetic/tickets.jsonl"


def seed(repository: TicketRepository) -> int:
    """Preserve existing records, including partially seeded databases."""
    inserted = 0
    for ticket in load_jsonl(SOURCE, Ticket):
        if repository.get_by_id(ticket.id) is None:
            repository.add(ticket)
            inserted += 1
    return inserted


if __name__ == "__main__":
    print(f"Inserted {seed(SqlTicketRepository())} tickets")
