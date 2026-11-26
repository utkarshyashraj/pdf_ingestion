"""
Request and response models for the RAG API.

These are the contract the TypeScript MCP server codes against. Fields that
may be absent are still always present, as null, so a client never has to
distinguish a missing key from an empty value.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_TOP_K = 20
MAX_CHUNK_IDS = 20


class _Request(BaseModel):
    # A misspelt field such as "topk" would otherwise be ignored silently and
    # the request would run with the default.
    model_config = ConfigDict(extra="forbid")


class SearchRequest(_Request):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=MAX_TOP_K)
    file_name: str | None = None
    version_label: str | None = None
    document_type: str | None = None


class ChunksRequest(_Request):
    chunk_ids: list[str] = Field(min_length=1, max_length=MAX_CHUNK_IDS)


class EvidenceRequest(_Request):
    chunk_ids: list[str] = Field(min_length=1, max_length=MAX_CHUNK_IDS)


class Chunk(BaseModel):
    """The fields an agent needs to read, cite, and navigate a chunk."""

    chunk_id: str
    file_name: str | None
    document_title: str | None
    version_label: str | None
    page: int | None
    section: str | None
    section_path: str | None
    content_type: str | None
    record_id: str | None
    content: str | None
    prev_chunk_id: str | None
    next_chunk_id: str | None
    table_columns: list[str] | None


class SearchResult(Chunk):
    """
    A chunk plus the retriever's raw ranking signals.

    Neighbouring text is deliberately not inlined: context is fetched through
    get_chunks or trace_evidence, where every piece carries its own chunk id
    and page.
    """

    score: float
    vector_distance: float | None
    vector_rank: int | None
    keyword_rank: int | None
    identifier_match: bool
    is_boilerplate: bool


class SearchResponse(BaseModel):
    query: str
    filters: dict[str, str]
    results: list[SearchResult]


class ChunksResponse(BaseModel):
    chunks: list[Chunk]
    missing: list[str]


class NeighbourChunk(BaseModel):
    """
    A chunk adjacent to an evidence chunk, attributed by id and page.

    found is false when the stored link points at a row that no longer
    exists, so a broken link is visible rather than silently dropped.
    """

    chunk_id: str
    found: bool
    page_number: int | None
    section: str | None
    content: str | None


class Evidence(BaseModel):
    """
    Where a chunk came from, as recorded at ingestion.

    raw_text is the text extracted for this chunk before normalisation; the
    database does not store whole-page text or page images.
    """

    chunk_id: str
    document_id: str | None
    file_name: str | None
    document_title: str | None
    source_path: str | None
    page_number: int | None
    page_start: int | None
    page_end: int | None
    section: str | None
    section_path: str | None
    heading_chain: list[str] | None
    chunk_type: str | None
    content_type: str | None
    record_id: str | None
    ordinal: int | None
    chunk_count: int | None
    table_columns: list[str] | None
    table_row_index: int | None
    is_boilerplate: bool | None
    content: str | None
    raw_text: str | None
    semantic_text: str | None
    metadata: dict[str, Any]
    previous: NeighbourChunk | None
    next: NeighbourChunk | None


class EvidenceResponse(BaseModel):
    evidence: list[Evidence]
    missing: list[str]


class Document(BaseModel):
    file_name: str
    document_title: str | None
    document_type: str | None
    topic_summary: str | None
    version_label: str | None
    chunk_count: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    database: bool
    database_error: str | None
    gemini_key_configured: bool


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[dict] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
