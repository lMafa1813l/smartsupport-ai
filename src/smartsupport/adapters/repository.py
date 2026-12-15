"""SQLAlchemy Core persistence for open and resolved tickets."""

from sqlalchemy import Column, MetaData, String, Table, Text, create_engine, func, select
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.pool import StaticPool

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
    Column("resolution", Text, nullable=True),
)


def _upgrade_sqlite(engine: Engine) -> None:
    """Relax the original NOT NULL constraint without losing seeded resolutions."""
    with engine.begin() as connection:
        columns = connection.exec_driver_sql("PRAGMA table_info(tickets)").mappings()
        if not any(c["name"] == "resolution" and c["notnull"] for c in columns):
            return
        # sqlite3 in Python 3.11 does not implicitly begin a transaction for DDL.
        connection.exec_driver_sql("BEGIN IMMEDIATE")
        connection.exec_driver_sql("ALTER TABLE tickets ADD COLUMN new_resolution TEXT")
        connection.exec_driver_sql("UPDATE tickets SET new_resolution = resolution")
        connection.exec_driver_sql("ALTER TABLE tickets DROP COLUMN resolution")
        connection.exec_driver_sql("ALTER TABLE tickets RENAME COLUMN new_resolution TO resolution")


class SqlTicketRepository:
    """Create the schema and reuse one engine per repository."""

    def __init__(self) -> None:
        url = make_url(Settings().database_url)
        if url.get_backend_name() == "sqlite" and url.database in (None, "", ":memory:"):
            # Keep a single in-memory database across FastAPI worker threads.
            self._engine = create_engine(
                url, poolclass=StaticPool, connect_args={"check_same_thread": False}
            )
        else:
            self._engine = create_engine(url)
        _metadata.create_all(self._engine)
        if self._engine.dialect.name == "sqlite":
            _upgrade_sqlite(self._engine)

    def add(self, ticket: Ticket) -> None:
        """Insert a ticket in a transaction."""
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
