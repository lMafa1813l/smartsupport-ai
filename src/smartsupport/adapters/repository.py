"""SQLAlchemy Core persistence for resolved tickets."""

from sqlalchemy import Column, MetaData, String, Table, Text, create_engine, func, select

from smartsupport.config import Settings
from smartsupport.domain.models import Ticket

_metadata = MetaData()
_tickets = Table(
    "tickets",
    _metadata,
    Column("id", String, primary_key=True),
    Column("text", Text, nullable=False),
    Column("lang", String, nullable=False),
    Column("category", String, nullable=False),
    Column("priority", String, nullable=False),
    Column("resolution", Text, nullable=False),
)


class SqlTicketRepository:
    """Create the schema and reuse one engine per repository."""

    def __init__(self) -> None:
        self._engine = create_engine(Settings().database_url)
        _metadata.create_all(self._engine)

    def add(self, ticket: Ticket) -> None:
        """Insert a resolved ticket in a transaction."""
        with self._engine.begin() as connection:
            connection.execute(_tickets.insert(), ticket.model_dump())

    def get_by_id(self, ticket_id: str) -> Ticket | None:
        """Return None for an unknown ID."""
        statement = select(_tickets).where(_tickets.c.id == ticket_id)
        with self._engine.connect() as connection:
            row = connection.execute(statement).mappings().one_or_none()
            return Ticket.model_validate(dict(row)) if row is not None else None

    def list_tickets(self, limit: int = 100, offset: int = 0) -> list[Ticket]:
        """Page through tickets in stable ID order."""
        if limit < 0 or offset < 0:
            raise ValueError("Pagination values must be nonnegative")
        statement = select(_tickets).order_by(_tickets.c.id).limit(limit).offset(offset)
        with self._engine.connect() as connection:
            return [
                Ticket.model_validate(dict(row)) for row in connection.execute(statement).mappings()
            ]

    def count(self) -> int:
        """Count all stored tickets."""
        with self._engine.connect() as connection:
            return connection.execute(select(func.count()).select_from(_tickets)).scalar_one()
