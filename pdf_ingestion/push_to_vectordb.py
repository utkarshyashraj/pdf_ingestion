from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from pdf_ingestion.chunker import chunk_elements
from pdf_ingestion.config import (
    IngestionConfig,
    OllamaConfig,
    VectorDBConfig,
    ingestion_config,
    ollama_config,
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
from pdf_ingestion.embeddings import NomicEmbedder
from pdf_ingestion.identifiers import flatten_identifiers
from pdf_ingestion.metadata_extractor import extract_document_metadata
from pdf_ingestion.parser import parse_document
from pdf_ingestion.semantic_text import build_semantic_text

logger = logging.getLogger(__name__)

CHUNK_CASTS = {"embedding": "vector", "metadata": "jsonb"}

# Chunks embedded and written per round trip. Small enough that a failure
# costs little work, large enough to keep the embedding host busy.
WRITE_BATCH_SIZE = 128


def _parse_timestamp(value: str | None) -> datetime | None:
    """Best-effort parse of an LLM-supplied date; never blocks ingestion."""
    if not value or not isinstance(value, str):
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d %B %Y", "%B %Y", "%Y"):
        try:
            return datetime.strptime(value.strip(), fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _build_chunk_row(
    chunk: dict,
    *,
    chunk_id: str,
    source_id: str,
    document_id: str,
    semantic: str,
    embedding: list[float],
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
        "embedding": str(embedding),
    }


def ingest_pdf(
    file_path: str | Path,
    source_name: str = "pdf_uploads",
    db_config: VectorDBConfig | None = None,
    llm_config: OllamaConfig | None = None,
    ing_config: IngestionConfig | None = None,
) -> dict:
    """
    Parse, chunk, enrich, embed, and persist a single PDF.

    Chunk ids are derived from the document and stable path, so re-ingesting
    the same file refreshes rows rather than duplicating them.
    """
    db_config = db_config or vectordb_config
    llm_config = llm_config or ollama_config
    ing_config = ing_config or ingestion_config

    file_path = Path(file_path)
    logger.info("Starting ingestion: %s", file_path.name)

    parsed = parse_document(file_path)
    elements = parsed["elements"]
    document = parsed["document"]
    if not elements:
        logger.warning("No elements parsed from %s", file_path.name)
        return {"file": file_path.name, "elements": 0, "chunks": 0}

    source_id = stable_id(SOURCES_TABLE, source_name)
    # Keyed on the path alone: rag_documents.source_path is UNIQUE, so folding
    # the source into the id would make the same file ingested under a second
    # source name collide on that constraint instead of updating in place.
    document_id = stable_id(DOCUMENTS_TABLE, str(file_path))

    chunks = chunk_elements(
        elements, doc_id=document_id, config=ing_config, document=document
    )

    full_text = "\n\n".join(element["text"] for element in elements)
    doc_meta = extract_document_metadata(
        full_text, llm_config=llm_config, max_tokens=ing_config.metadata_max_tokens
    )
    # The parsed cover date is concrete evidence from the page; the model's
    # effective_date is an inference, so it only fills a gap.
    doc_meta.setdefault("document_title", document["title"])
    if document.get("cover_date") and not doc_meta.get("effective_date"):
        doc_meta["effective_date"] = document["cover_date"]

    doc_timestamp = _parse_timestamp(doc_meta.get("effective_date"))

    semantic_texts = [
        build_semantic_text(chunk, doc_meta, file_path.name) for chunk in chunks
    ]

    # Ids are computed for the whole document first so each row can record its
    # neighbours, letting a retrieved fragment be widened into its context.
    chunk_ids = [
        stable_id(document_id, chunk["stable_path"], chunk["ordinal"])
        for chunk in chunks
    ]

    embedder = NomicEmbedder(llm_config)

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

                # Embedding and writing are interleaved so a failure late in a
                # large document does not discard everything already embedded.
                # Deterministic ids make the resumed run overwrite cleanly.
                written = 0
                total = len(chunks)
                for start in range(0, total, WRITE_BATCH_SIZE):
                    batch = chunks[start : start + WRITE_BATCH_SIZE]
                    batch_texts = semantic_texts[start : start + WRITE_BATCH_SIZE]
                    embeddings = embedder.embed_documents(batch_texts)

                    for offset, (chunk, semantic, embedding) in enumerate(
                        zip(batch, batch_texts, embeddings)
                    ):
                        index = start + offset
                        row = _build_chunk_row(
                            chunk,
                            chunk_id=chunk_ids[index],
                            source_id=source_id,
                            document_id=document_id,
                            semantic=semantic,
                            embedding=embedding,
                            doc_meta=doc_meta,
                            file_path=file_path,
                            embedding_model=llm_config.embedding_model,
                            doc_timestamp=doc_timestamp,
                            prev_id=chunk_ids[index - 1] if index else None,
                            next_id=(
                                chunk_ids[index + 1]
                                if index + 1 < len(chunk_ids)
                                else None
                            ),
                        )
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

        logger.info(
            "Ingested %s: %d elements, %d knowledge objects",
            file_path.name,
            len(elements),
            written,
        )
        return {
            "file": file_path.name,
            "elements": len(elements),
            "chunks": written,
            "document_id": document_id,
            "source_id": source_id,
        }
    finally:
        conn.close()


def ingest_directory(
    dir_path: str | Path,
    source_name: str = "pdf_uploads",
    db_config: VectorDBConfig | None = None,
    llm_config: OllamaConfig | None = None,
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
