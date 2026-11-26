"""
Read-only HTTP API over the PDF knowledge base.

The TypeScript MCP server calls this; it never touches the database or
Gemini itself, so every credential stays in this process. Binds to localhost
only.

    python -m rag_api.app          # port from RAG_API_PORT, default 8765
"""
from __future__ import annotations

import logging
import os
import sys

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_api import service
from rag_api.models import (
    ChunksRequest,
    ChunksResponse,
    Document,
    ErrorResponse,
    EvidenceRequest,
    EvidenceResponse,
    HealthResponse,
    SearchRequest,
    SearchResponse,
)
from rag_api.service import ServiceError

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
DEFAULT_PORT = 8765

ERROR_RESPONSES = {
    422: {"model": ErrorResponse, "description": "Request failed validation"},
    500: {"model": ErrorResponse, "description": "Configuration, database, or internal error"},
    502: {"model": ErrorResponse, "description": "Embedding request to Gemini failed"},
    503: {"model": ErrorResponse, "description": "Database unavailable"},
}

app = FastAPI(
    title="PDF Knowledge RAG API",
    version="1.0.0",
    description="Read-only search and lookup over PDFs indexed by pdf_ingestion.",
)


def _error(status: int, code: str, message: str, details: list[dict] | None = None) -> JSONResponse:
    body = {"code": code, "message": message}
    if details:
        body["details"] = details
    return JSONResponse(status_code=status, content={"error": body})


@app.exception_handler(ServiceError)
async def _service_error(_request: Request, exc: ServiceError) -> JSONResponse:
    logger.warning("%s: %s", exc.code, exc.message)
    return _error(exc.status, exc.code, exc.message)


@app.exception_handler(RequestValidationError)
async def _validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    # Only location, message, and type: the raw error context can hold
    # objects that are not JSON-serialisable.
    details = [
        {
            "loc": [str(part) for part in error.get("loc", ())],
            "msg": error.get("msg", ""),
            "type": error.get("type", ""),
        }
        for error in exc.errors()
    ]
    summary = "; ".join(
        f"{'.'.join(d['loc'][1:] or d['loc'])}: {d['msg']}" for d in details
    )
    return _error(422, "validation_error", summary or "Invalid request", details)


@app.exception_handler(StarletteHTTPException)
async def _http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
    return _error(exc.status_code, code, str(exc.detail))


@app.exception_handler(Exception)
async def _unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
    # The exception's own text may carry internals, so it stays in the log.
    logger.error("Unhandled error", exc_info=exc)
    return _error(500, "internal_error", "Internal error in the RAG API; see its log for details.")


@app.post("/v1/search", response_model=SearchResponse, responses=ERROR_RESPONSES)
def search(request: SearchRequest) -> dict:
    """
    Hybrid retrieval (vector + full-text, RRF-fused). Results are ranked
    candidates with the retriever's raw scores; no relevance threshold is
    applied.
    """
    return service.search(
        request.query,
        request.top_k,
        file_name=request.file_name,
        version_label=request.version_label,
        document_type=request.document_type,
    )


@app.post("/v1/chunks", response_model=ChunksResponse, responses=ERROR_RESPONSES)
def chunks(request: ChunksRequest) -> dict:
    """Chunks by id, in request order; unknown ids are listed under missing."""
    return service.get_chunks(request.chunk_ids)


@app.post("/v1/evidence", response_model=EvidenceResponse, responses=ERROR_RESPONSES)
def evidence(request: EvidenceRequest) -> dict:
    """
    Stored provenance for chunks: document, page range, section, structure,
    verbatim extracted text, and previous/next chunks with their own ids and
    pages. Unknown ids are listed under missing.
    """
    return service.trace_evidence(request.chunk_ids)


@app.get("/v1/documents", response_model=list[Document], responses=ERROR_RESPONSES)
def documents() -> list[dict]:
    """The indexed documents with parsed titles and chunk counts, largest first."""
    return service.list_documents()


@app.get("/v1/health", response_model=HealthResponse)
def health() -> dict:
    """Database reachability and Gemini key presence. Always 200 while the API is up."""
    return service.health()


def main() -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        service.RedactingFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)

    port = int(os.getenv("RAG_API_PORT", str(DEFAULT_PORT)))
    # log_config=None routes uvicorn's own loggers through the redacting
    # handler above instead of its default stdout/stderr handlers.
    uvicorn.run(app, host=HOST, port=port, log_config=None)


if __name__ == "__main__":
    main()
