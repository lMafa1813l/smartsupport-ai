"""Populate the configured database with missing synthetic tickets."""

from smartsupport.adapters.repository import SqlTicketRepository
from smartsupport.data import SYNTHETIC_TICKETS, load_jsonl
from smartsupport.domain.models import Ticket
from smartsupport.domain.ports import TicketRepository


def seed(repository: TicketRepository) -> int:
    """Preserve existing records, including partially seeded databases."""
    inserted = 0
    for ticket in load_jsonl(SYNTHETIC_TICKETS, Ticket):
        if repository.get_by_id(ticket.id) is None:
            repository.add(ticket)
            inserted += 1
    return inserted


if __name__ == "__main__":
    print(f"Inserted {seed(SqlTicketRepository())} tickets")
