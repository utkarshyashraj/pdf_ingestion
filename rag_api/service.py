"""
Read-only knowledge operations behind the RAG API.

Thin over the existing library: search is KnowledgeRetriever.retrieve and the
catalog is KnowledgeRetriever.list_documents, reshaped into the compact chunk
form. Its own SQL is limited to by-id lookups (chunks, evidence, and their
neighbours) and the per-document title, none of which the library offers.
Library failures are classified into ServiceError so the HTTP layer can map
them without inspecting exception types.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Callable, TypeVar

import psycopg2
import psycopg2.extras
import requests

from pdf_ingestion.config import ConfigurationError, gemini_config, is_unset, vectordb_config
from pdf_ingestion.db import CHUNKS_TABLE, connect
from pdf_ingestion.embeddings import EmbeddingResponseError, GeminiEmbedder
from pdf_ingestion.retrieve import KnowledgeRetriever

logger = logging.getLogger(__name__)

T = TypeVar("T")

CHUNKS_BY_ID_SQL = f"""
SELECT id, content, record_id, content_type, section, page_number, metadata
FROM {CHUNKS_TABLE}
WHERE id = ANY(%(ids)s);
"""

EVIDENCE_BY_ID_SQL = f"""
SELECT id, document_id, content, raw_text, semantic_text, record_id,
       content_type, chunk_type, section, page_number, metadata
FROM {CHUNKS_TABLE}
WHERE id = ANY(%(ids)s);
"""

# The parser's inferred title is stamped on every chunk. rag_documents.title is
# not used: ingestion fills it with the model's topic summary.
DOCUMENT_TITLES_SQL = f"""
SELECT metadata->>'file_name' AS file_name,
       MAX(metadata->>'document_title') AS document_title
FROM {CHUNKS_TABLE}
WHERE metadata->>'file_name' IS NOT NULL
GROUP BY metadata->>'file_name';
"""

# Gemini authenticates with ?key= on the URL, and requests puts the full URL
# into its exception text, so any error message can carry the key.
_URL_KEY = re.compile(r"(key=)[^&\s'\"]+")
_DSN_PASSWORD = re.compile(r"(postgres(?:ql)?://[^:/\s]+:)[^@\s]+(@)")


class ServiceError(Exception):
    """A failure the caller can act on, carrying its API error code and HTTP status."""

    def __init__(self, code: str, status: int, message: str):
        super().__init__(message)
        self.code = code
        self.status = status
        self.message = message


def redact(text: str) -> str:
    """Strip the Gemini key and database password from text bound for a client or a log."""
    text = _URL_KEY.sub(r"\1<redacted>", text)
    text = _DSN_PASSWORD.sub(r"\1<redacted>\2", text)
    for secret in (gemini_config.api_key, vectordb_config.password):
        if secret:
            text = text.replace(secret, "<redacted>")
    return text


class RedactingFormatter(logging.Formatter):
    """
    Redacts the whole formatted record, traceback included.

    The embedder logs each failed attempt with the request URL, key and all.
    """

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


class _LazyEmbedder:
    """
    Stands in for GeminiEmbedder until a query actually needs embedding.

    GeminiEmbedder raises at construction without GEMINI_API_KEY, which would
    take the catalog and chunk lookups down with it although neither embeds.
    KnowledgeRetriever only ever calls embed_query.
    """

    def __init__(self) -> None:
        self._embedder: GeminiEmbedder | None = None

    def embed_query(self, text: str) -> list[float]:
        if self._embedder is None:
            self._embedder = GeminiEmbedder(gemini_config)
        return self._embedder.embed_query(text)


retriever = KnowledgeRetriever(db_config=vectordb_config, embedder=_LazyEmbedder())


def _describe(exc: Exception) -> str:
    return redact(f"{type(exc).__name__}: {exc}".strip())


def _database_call(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    try:
        return fn(*args, **kwargs)
    except ConfigurationError as exc:
        raise ServiceError("config_missing", 500, str(exc)) from exc
    except psycopg2.OperationalError as exc:
        raise ServiceError("db_unavailable", 503, _describe(exc)) from exc
    except psycopg2.Error as exc:
        raise ServiceError("db_error", 500, _describe(exc)) from exc


def compact_chunk(row: dict) -> dict:
    """
    Lift the navigational and citation fields out of a chunk row.

    The full metadata blob repeats document-wide fields on every chunk, so it
    is not passed through.
    """
    metadata = row.get("metadata") or {}
    return {
        "chunk_id": str(row["id"]),
        "file_name": metadata.get("file_name"),
        "document_title": metadata.get("document_title"),
        "version_label": metadata.get("version_label"),
        "page": row.get("page_number"),
        "section": row.get("section"),
        "section_path": metadata.get("section_path"),
        "content_type": row.get("content_type"),
        "record_id": row.get("record_id"),
        "content": row.get("content"),
        "prev_chunk_id": metadata.get("prev_chunk_id"),
        "next_chunk_id": metadata.get("next_chunk_id"),
        "table_columns": metadata.get("table_columns") or None,
    }


def _search_result(row: dict) -> dict:
    return {
        **compact_chunk(row),
        "score": row.get("score") or 0.0,
        "vector_distance": row.get("vector_distance"),
        "vector_rank": row.get("vector_rank"),
        "keyword_rank": row.get("keyword_rank"),
        "identifier_match": bool(row.get("identifier_match")),
        "is_boilerplate": bool(row.get("is_boilerplate")),
    }


def search(
    query: str,
    top_k: int,
    file_name: str | None = None,
    version_label: str | None = None,
    document_type: str | None = None,
) -> dict:
    """Hybrid retrieval through KnowledgeRetriever, compacted. No relevance threshold is applied."""
    # Checked up front so a missing key is reported before the database is
    # queried; any other missing setting surfaces as config_missing below.
    if is_unset(gemini_config.api_key):
        raise ServiceError(
            "config_missing",
            500,
            "GEMINI_API_KEY is not set for the RAG API; set it in .env and restart the API.",
        )

    filters = {
        key: value
        for key, value in (
            ("file_name", file_name),
            ("version_label", version_label),
            ("document_type", document_type),
        )
        if value
    }
    try:
        # The retriever's context expansion joins neighbouring text into one
        # unattributed string, which agents then cite as if it were the hit.
        # Neighbours are reached by id through get_chunks / trace_evidence.
        rows = _database_call(
            retriever.retrieve, query, filters or None, top_k, expand_context=False
        )
    except (requests.RequestException, ValueError, EmbeddingResponseError) as exc:
        raise ServiceError("embedding_failed", 502, _describe(exc)) from exc

    return {
        "query": query,
        "filters": filters,
        "results": [_search_result(row) for row in rows],
    }


def _read_only_queries(*queries: tuple[str, dict]) -> list[list[dict]]:
    """Run queries on one read-only connection, returning each one's rows."""
    conn = connect(vectordb_config)
    try:
        conn.set_session(readonly=True)
        results = []
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            for sql, params in queries:
                cur.execute(sql, params)
                results.append([dict(row) for row in cur.fetchall()])
        return results
    finally:
        conn.close()


def _in_request_order(rows: list[dict], ids: list[str]) -> list[dict]:
    found = {str(row["id"]): row for row in rows}
    return [found[chunk_id] for chunk_id in ids if chunk_id in found]


def _fetch_chunk_rows(ids: list[str]) -> list[dict]:
    (rows,) = _read_only_queries((CHUNKS_BY_ID_SQL, {"ids": ids}))
    return _in_request_order(rows, ids)


def get_chunks(chunk_ids: list[str]) -> dict:
    """Chunks by id, in request order, with unknown ids reported. Embeddings are never selected."""
    ids = list(dict.fromkeys(chunk_ids))
    chunks = [compact_chunk(row) for row in _database_call(_fetch_chunk_rows, ids)]
    returned = {chunk["chunk_id"] for chunk in chunks}
    return {
        "chunks": chunks,
        "missing": [chunk_id for chunk_id in ids if chunk_id not in returned],
    }


def _fetch_evidence_rows(ids: list[str]) -> tuple[list[dict], dict[str, dict]]:
    """Requested rows in request order, plus their stored neighbours keyed by id."""
    (rows,) = _read_only_queries((EVIDENCE_BY_ID_SQL, {"ids": ids}))
    rows = _in_request_order(rows, ids)

    neighbour_ids = sorted(
        {
            link
            for row in rows
            for link in (
                (row.get("metadata") or {}).get("prev_chunk_id"),
                (row.get("metadata") or {}).get("next_chunk_id"),
            )
            if link
        }
    )
    if not neighbour_ids:
        return rows, {}
    (neighbours,) = _read_only_queries((CHUNKS_BY_ID_SQL, {"ids": neighbour_ids}))
    return rows, {str(row["id"]): row for row in neighbours}


def _neighbour(chunk_id: str | None, neighbours: dict[str, dict]) -> dict | None:
    if not chunk_id:
        return None
    row = neighbours.get(chunk_id)
    if row is None:
        return {"chunk_id": chunk_id, "found": False, "page_number": None, "section": None, "content": None}
    return {
        "chunk_id": chunk_id,
        "found": True,
        "page_number": row.get("page_number"),
        "section": row.get("section"),
        "content": row.get("content"),
    }


def _evidence(row: dict, neighbours: dict[str, dict]) -> dict:
    metadata = row.get("metadata") or {}
    return {
        "chunk_id": str(row["id"]),
        "document_id": row.get("document_id"),
        "file_name": metadata.get("file_name"),
        "document_title": metadata.get("document_title"),
        "source_path": metadata.get("source_path"),
        "page_number": row.get("page_number"),
        "page_start": metadata.get("page_start"),
        "page_end": metadata.get("page_end"),
        "section": row.get("section"),
        "section_path": metadata.get("section_path"),
        "heading_chain": metadata.get("heading_chain") or None,
        "chunk_type": row.get("chunk_type"),
        "content_type": row.get("content_type"),
        "record_id": row.get("record_id"),
        "ordinal": metadata.get("ordinal"),
        "chunk_count": metadata.get("chunk_count"),
        "table_columns": metadata.get("table_columns") or None,
        "table_row_index": metadata.get("table_row_index"),
        "is_boilerplate": metadata.get("is_boilerplate"),
        "content": row.get("content"),
        "raw_text": row.get("raw_text"),
        "semantic_text": row.get("semantic_text"),
        "metadata": metadata,
        "previous": _neighbour(metadata.get("prev_chunk_id"), neighbours),
        "next": _neighbour(metadata.get("next_chunk_id"), neighbours),
    }


def trace_evidence(chunk_ids: list[str]) -> dict:
    """
    Stored provenance for each chunk, with its neighbours attributed by id and page.

    Only what ingestion recorded is returned; nothing is re-derived from the PDF.
    """
    ids = list(dict.fromkeys(chunk_ids))
    rows, neighbours = _database_call(_fetch_evidence_rows, ids)
    evidence = [_evidence(row, neighbours) for row in rows]
    returned = {item["chunk_id"] for item in evidence}
    return {
        "evidence": evidence,
        "missing": [chunk_id for chunk_id in ids if chunk_id not in returned],
    }


def _fetch_document_titles() -> dict[str, str | None]:
    (rows,) = _read_only_queries((DOCUMENT_TITLES_SQL, {}))
    return {row["file_name"]: row["document_title"] for row in rows}


def list_documents() -> list[dict]:
    """
    KnowledgeRetriever.list_documents, with each document's parsed title added.

    The title is the one the parser inferred at ingestion, or null when a
    document's chunks carry none.
    """
    documents = _database_call(retriever.list_documents)
    titles = _database_call(_fetch_document_titles)
    return [
        {**document, "document_title": titles.get(document.get("file_name"))}
        for document in documents
    ]


def _ping_database() -> None:
    conn = connect(vectordb_config)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1;")
    finally:
        conn.close()


def health() -> dict:
    """Database reachability and key presence. Gemini itself is not called."""
    database_error = None
    try:
        _database_call(_ping_database)
    except ServiceError as exc:
        database_error = exc.message

    key_configured = not is_unset(gemini_config.api_key)
    return {
        "status": "ok" if database_error is None and key_configured else "degraded",
        "database": database_error is None,
        "database_error": database_error,
        "gemini_key_configured": key_configured,
    }
