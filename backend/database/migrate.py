"""
MindCare AI — lightweight, idempotent schema migrations.

`Base.metadata.create_all()` creates *new tables* but never alters existing ones.
When a column is added to an existing table we add it here with ALTER TABLE so an
existing `mindcare.db` keeps working without being deleted.

Each migration is safe to run on every start-up: it checks first.
"""
from __future__ import annotations

import logging

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

# (table, column, SQL type)
_ADDED_COLUMNS: list[tuple[str, str, str]] = [
    ("screenings", "functional_impact", "INTEGER"),
    ("screenings", "safety_followup", "JSON"),
]


def run_migrations(engine: Engine) -> list[str]:
    """Add any missing columns. Returns a list of 'table.column' that were added."""
    added: list[str] = []
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())

    with engine.begin() as conn:
        for table, column, sql_type in _ADDED_COLUMNS:
            if table not in existing_tables:
                continue  # create_all() will build it with the column already present
            cols = {c["name"] for c in inspect(conn).get_columns(table)}
            if column in cols:
                continue
            conn.execute(text(f'ALTER TABLE "{table}" ADD COLUMN "{column}" {sql_type}'))
            logger.info("Migration: added %s.%s", table, column)
            added.append(f"{table}.{column}")
    return added
