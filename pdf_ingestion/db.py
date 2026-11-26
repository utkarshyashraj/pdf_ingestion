"""
Database access helpers.

Inserts are filtered against the columns that actually exist, so a schema that
differs from what a module expects degrades to writing fewer fields instead of
raising an undefined-column error mid-ingest.
"""
from __future__ import annotations

import hashlib
import logging
from typing import Any

import psycopg2

from pdf_ingestion.config import VectorDBConfig, vectordb_config

logger = logging.getLogger(__name__)

SOURCES_TABLE = "rag_sources"
DOCUMENTS_TABLE = "rag_documents"
CHUNKS_TABLE = "rag_knowledge_chunks"

COLUMN_QUERY = """
SELECT column_name, is_generated
FROM information_schema.columns
WHERE table_name = %s;
"""


def connect(db_config: VectorDBConfig | None = None):
    """Connect to the configured database, or raise ConfigurationError naming what is unset."""
    config = db_config or vectordb_config
    config.require()
    return psycopg2.connect(
        host=config.host,
        port=config.port,
        dbname=config.dbname,
        user=config.user,
        password=config.password,
        connect_timeout=10,
    )


def stable_id(*parts: Any) -> str:
    """Deterministic id so re-ingesting a document updates instead of duplicating."""
    joined = ":".join("" if part is None else str(part) for part in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def writable_columns(cur, table: str) -> set[str]:
    """Columns that exist and are not generated, so safe to insert into."""
    cur.execute(COLUMN_QUERY, (table,))
    rows = cur.fetchall()
    if not rows:
        raise RuntimeError(f"Table {table!r} not found in the target database")
    return {name for name, generated in rows if generated != "ALWAYS"}


def build_insert(
    table: str,
    row: dict[str, Any],
    available: set[str],
    *,
    casts: dict[str, str] | None = None,
    conflict_key: str = "id",
    update_on_conflict: bool = False,
) -> tuple[str, list[Any]]:
    """Build an INSERT restricted to columns the live table actually has."""
    casts = casts or {}
    columns = [name for name in row if name in available]
    if not columns:
        raise RuntimeError(f"No writable columns matched for {table!r}")

    placeholders = [f"%s::{casts[name]}" if name in casts else "%s" for name in columns]
    values = [row[name] for name in columns]

    if update_on_conflict:
        assignments = [
            f"{name} = EXCLUDED.{name}" for name in columns if name != conflict_key
        ]
        action = (
            f"DO UPDATE SET {', '.join(assignments)}" if assignments else "DO NOTHING"
        )
    else:
        action = "DO NOTHING"

    sql = (
        f"INSERT INTO {table} ({', '.join(columns)}) "
        f"VALUES ({', '.join(placeholders)}) "
        f"ON CONFLICT ({conflict_key}) {action}"
    )
    return sql, values
