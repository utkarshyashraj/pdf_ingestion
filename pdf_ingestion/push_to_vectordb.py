from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from pdf_ingestion.chunker import chunk_elements
from pdf_ingestion.config import (
    IngestionConfig,
    GeminiConfig,
    VectorDBConfig,
    ingestion_config,
    gemini_config,
    vectordb_config,
)
from pdf_ingestion.db import (
    CHUNKS_TABLE,
    DOCUMENTS_TABLE,
    SOURCES_TABLE,
    build_insert,
    connect,
    stable_id,
    writable_columns,
)
from pdf_ingestion.embeddings import GeminiEmbedder
from pdf_ingestion.identifiers import flatten_identifiers
from pdf_ingestion.metadata_extractor import extract_document_metadata
from pdf_ingestion.parser import parse_document
from pdf_ingestion.semantic_text import build_semantic_text

logger = logging.getLogger(__name__)

CHUNK_CASTS = {"embedding": "vector", "metadata": "jsonb"}

DEFAULT_SOURCE = "pdf_uploads"

# Chunks embedded and written per round trip. Small enough that a failure
# costs little work, large enough to keep the embedding host busy.
WRITE_BATCH_SIZE = 128


def parse_timestamp(value: str | None) -> datetime | None:
    """Best-effort parse of an LLM-supplied date; never blocks ingestion."""
    if not value or not isinstance(value, str):
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d %B %Y", "%B %Y", "%Y"):
        try:
            return datetime.strptime(value.strip(), fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def document_keys(file_path: Path, source_name: str) -> tuple[str, str]:
    """
    Deterministic source and document ids for a file.

    Exposed so offline tooling can show the very ids an ingest will write.

    The document id is keyed on the path alone: rag_documents.source_path is
    UNIQUE, so folding the source into it would make the same file ingested
    under a second source name collide on that constraint instead of updating
    in place.
    """
    return (
        stable_id(SOURCES_TABLE, source_name),
        stable_id(DOCUMENTS_TABLE, str(file_path)),
    )


def merge_document_metadata(document: dict, llm_meta: dict | None = None) -> dict:
    """
    Combine parsed cover evidence with the model's document summary.

    The parsed cover date is concrete evidence from the page while the model's
    effective_date is an inference, so the inference only fills a gap. Offline
    callers pass no llm_meta and get the parse-only view, which is exactly what
    ingestion falls back to when the metadata model returns nothing.
    """
    meta = dict(llm_meta or {})
    meta.setdefault("document_title", document.get("title"))
    if document.get("cover_date") and not meta.get("effective_date"):
        meta["effective_date"] = document["cover_date"]
    return meta


def build_chunk_rows(
    chunks: list[dict],
    *,
    source_id: str,
    document_id: str,
    doc_meta: dict,
    file_path: Path,
    embedding_model: str,
    doc_timestamp: datetime | None,
) -> list[dict]:
    """
    Assemble every rag_knowledge_chunks row for a document, without embeddings.

    This is the single definition of what a stored chunk looks like. The
    ingest fills in each row's embedding as it batches; the dry run and the
    inspect command render these rows untouched, so what you inspect is the
    row that gets written rather than a separate preview that drifts from it.

    Ids for the whole document are computed up front so each row can record
    its neighbours, which lets a retrieved fragment be widened into context.
    """
    semantic_texts = [
        build_semantic_text(chunk, doc_meta, file_path.name) for chunk in chunks
    ]
    chunk_ids = [
        stable_id(document_id, chunk["stable_path"], chunk["ordinal"])
        for chunk in chunks
    ]

    return [
        _build_chunk_row(
            chunk,
            chunk_id=chunk_ids[index],
            source_id=source_id,
            document_id=document_id,
            semantic=semantic_texts[index],
            embedding=None,
            doc_meta=doc_meta,
            file_path=file_path,
            embedding_model=embedding_model,
            doc_timestamp=doc_timestamp,
            prev_id=chunk_ids[index - 1] if index else None,
            next_id=chunk_ids[index + 1] if index + 1 < len(chunk_ids) else None,
        )
        for index, chunk in enumerate(chunks)
    ]


def _build_chunk_row(
    chunk: dict,
    *,
    chunk_id: str,
    source_id: str,
    document_id: str,
    semantic: str,
    embedding: list[float] | None,
    doc_meta: dict,
    file_path: Path,
    embedding_model: str,
    doc_timestamp: datetime | None,
    prev_id: str | None = None,
    next_id: str | None = None,
) -> dict:
    # Document metadata is applied first so per-chunk structure wins on any
    # key they share; a chunk's own section must not be overwritten by a
    # document-wide guess.
    metadata = {
        **doc_meta,
        **chunk["structural_meta"],
        "stable_path": chunk["stable_path"],
        "identifiers": flatten_identifiers(chunk["identifiers"]),
        "identifiers_by_kind": chunk["identifiers"],
        "object_type": chunk["object_type"],
        "structural_type": chunk["chunk_type"],
        "embedding_model": embedding_model,
        "ordinal": chunk["ordinal"],
        "source_path": str(file_path),
        "file_name": file_path.name,
        "record_id": chunk["record_id"],
        "prev_chunk_id": prev_id,
        "next_chunk_id": next_id,
    }

    return {
        "id": chunk_id,
        "source_id": source_id,
        "document_id": document_id,
        "record_id": chunk["record_id"],
        "content_type": chunk["object_type"],
        "chunk_type": chunk["chunk_type"],
        "content": chunk["content"],
        "semantic_text": semantic,
        "raw_text": chunk["raw_text"],
        "page_number": chunk["page_number"],
        "section": chunk["section"],
        "timestamp": doc_timestamp,
        "metadata": json.dumps(metadata, default=str),
        "embedding": None if embedding is None else str(embedding),
    }


OBSOLETE_CHUNKS_SQL = f"""
DELETE FROM {CHUNKS_TABLE}
WHERE document_id = %(document_id)s
  AND NOT (id = ANY(%(keep)s));
"""


def remove_obsolete_chunks(cur, document_id: str, keep_ids: list[str]) -> int:
    """
    Delete this document's stored chunks that the new ingest did not write.

    Chunk ids follow the document's structure, so a re-ingest after the
    parser changes writes some new ids and stops writing old ones; without
    this the old rows would linger beside the new and keep being retrieved.
    Only rows of ``document_id`` are touched. Run inside the ingest's
    transaction, so the deletion commits or rolls back with the new rows.

    A parse that produced no chunks at all deletes nothing: an empty result is
    far more likely a parsing failure than a document that is now blank.
    """
    if not keep_ids:
        logger.warning(
            "No chunks written for document %s; keeping its stored chunks", document_id
        )
        return 0
    cur.execute(OBSOLETE_CHUNKS_SQL, {"document_id": document_id, "keep": keep_ids})
    return cur.rowcount


def ingest_pdf(
    file_path: str | Path,
    source_name: str = DEFAULT_SOURCE,
    db_config: VectorDBConfig | None = None,
    llm_config: GeminiConfig | None = None,
    ing_config: IngestionConfig | None = None,
) -> dict:
    """
    Parse, chunk, enrich, embed, and persist a single PDF.

    Chunk ids are derived from the document and stable path, so re-ingesting
    the same file refreshes rows rather than duplicating them, and the
    document's chunks that the new parse no longer produces are removed.
    """
    db_config = db_config or vectordb_config
    llm_config = llm_config or gemini_config
    ing_config = ing_config or ingestion_config

    file_path = Path(file_path)
    logger.info("Starting ingestion: %s", file_path.name)

    parsed = parse_document(file_path)
    elements = parsed["elements"]
    document = parsed["document"]
    if not elements:
        logger.warning("No elements parsed from %s", file_path.name)
        return {"file": file_path.name, "elements": 0, "chunks": 0}

    source_id, document_id = document_keys(file_path, source_name)

    chunks = chunk_elements(
        elements, doc_id=document_id, config=ing_config, document=document
    )

    full_text = "\n\n".join(element["text"] for element in elements)
    metadata_report: dict = {}
    doc_meta = merge_document_metadata(
        document,
        extract_document_metadata(
            full_text,
            llm_config=llm_config,
            max_tokens=ing_config.metadata_max_tokens,
            report=metadata_report,
        ),
    )
    if metadata_report.get("status") == "failed":
        logger.warning(
            "Document metadata unavailable for %s; stored as unknown: %s",
            file_path.name,
            metadata_report.get("error"),
        )

    doc_timestamp = parse_timestamp(doc_meta.get("effective_date"))

    rows = build_chunk_rows(
        chunks,
        source_id=source_id,
        document_id=document_id,
        doc_meta=doc_meta,
        file_path=file_path,
        embedding_model=llm_config.embedding_model,
        doc_timestamp=doc_timestamp,
    )

    embedder = GeminiEmbedder(llm_config)

    conn = connect(db_config)
    try:
        with conn:
            with conn.cursor() as cur:
                source_columns = writable_columns(cur, SOURCES_TABLE)
                document_columns = writable_columns(cur, DOCUMENTS_TABLE)
                chunk_columns = writable_columns(cur, CHUNKS_TABLE)

                sql, values = build_insert(
                    SOURCES_TABLE,
                    {
                        "id": source_id,
                        "name": source_name,
                        "source_type": "pdf",
                        "description": f"PDF ingestion source: {source_name}",
                    },
                    source_columns,
                )
                cur.execute(sql, values)

                sql, values = build_insert(
                    DOCUMENTS_TABLE,
                    {
                        "id": document_id,
                        "source_id": source_id,
                        "file_name": file_path.name,
                        "source_path": str(file_path),
                        "title": doc_meta.get("topic_summary"),
                        "doc_meta_json": json.dumps(doc_meta, default=str),
                        "metadata": json.dumps(doc_meta, default=str),
                    },
                    document_columns,
                    casts={"doc_meta_json": "jsonb", "metadata": "jsonb"},
                    update_on_conflict=True,
                )
                cur.execute(sql, values)

                # Every write below shares one transaction: the connection
                # commits only if the whole document succeeds and rolls back
                # on any exception, so a failure part-way through leaves the
                # previously stored chunks exactly as they were.
                written = 0
                total = len(rows)
                for start in range(0, total, WRITE_BATCH_SIZE):
                    batch = rows[start : start + WRITE_BATCH_SIZE]
                    embeddings = embedder.embed_documents(
                        [row["semantic_text"] for row in batch]
                    )

                    for row, embedding in zip(batch, embeddings):
                        row["embedding"] = str(embedding)
                        sql, values = build_insert(
                            CHUNKS_TABLE,
                            row,
                            chunk_columns,
                            casts=CHUNK_CASTS,
                            update_on_conflict=True,
                        )
                        cur.execute(sql, values)
                        written += 1

                    logger.info(
                        "%s: embedded and wrote %d/%d (%.0f%%)",
                        file_path.name,
                        written,
                        total,
                        100 * written / max(total, 1),
                    )

                removed = remove_obsolete_chunks(cur, document_id, [row["id"] for row in rows])

        logger.info(
            "Ingested %s: %d elements, %d knowledge objects, %d obsolete removed",
            file_path.name,
            len(elements),
            written,
            removed,
        )
        return {
            "file": file_path.name,
            "elements": len(elements),
            "chunks": written,
            "removed": removed,
            "metadata": metadata_report.get("status", "unknown"),
            **({"metadata_error": metadata_report["error"]} if "error" in metadata_report else {}),
            "document_id": document_id,
            "source_id": source_id,
        }
    finally:
        conn.close()


def ingest_directory(
    dir_path: str | Path,
    source_name: str = DEFAULT_SOURCE,
    db_config: VectorDBConfig | None = None,
    llm_config: GeminiConfig | None = None,
    ing_config: IngestionConfig | None = None,
) -> list[dict]:
    """Ingest every PDF in a directory, isolating per-file failures."""
    dir_path = Path(dir_path)
    results = []

    for pdf_file in sorted(dir_path.glob("*.pdf")):
        try:
            results.append(
                ingest_pdf(
                    pdf_file,
                    source_name=source_name,
                    db_config=db_config,
                    llm_config=llm_config,
                    ing_config=ing_config,
                )
            )
        except Exception as exc:
            logger.exception("Failed to ingest %s", pdf_file.name)
            results.append({"file": pdf_file.name, "error": str(exc)})

    return results
