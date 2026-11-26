"""
RAG API contract: request validation, response shapes, error mapping, health.

The retriever and the two database helpers are replaced, so these run with no
database and no Gemini key while still exercising the real routes, models,
and error handlers.
"""
from __future__ import annotations

import psycopg2
import pytest
import requests
from fastapi.testclient import TestClient

from rag_api import service
from rag_api.app import app
from rag_api.models import Chunk, Document, Evidence, NeighbourChunk, SearchResult

TEST_KEY = "test-gemini-key-0123456789"

RETRIEVED_ROW = {
    "id": "chunk-a",
    "content": "Table: S_ORG_EXT\nColumn: NAME",
    "chunk_text": "Table: S_ORG_EXT\nColumn: NAME",
    "semantic_text": "Document: Siebel Data Model Reference Guide\n\nTable: S_ORG_EXT",
    "raw_text": "Table: S_ORG_EXT Column: NAME",
    "record_id": None,
    "content_type": "table_row",
    "chunk_type": "knowledge_object",
    "section": "S_ORG_EXT",
    "page_number": 812,
    "metadata": {
        "file_name": "data-model-reference-guide.pdf",
        "document_title": "Siebel Data Model Reference Guide",
        "version_label": None,
        "section_path": "Siebel Data Model Reference Guide > S_ORG_EXT",
        "prev_chunk_id": "chunk-prev",
        "next_chunk_id": "chunk-next",
        "table_columns": ["Table", "Column"],
        "topic_summary": "repeated on every chunk; must not be passed through",
    },
    "metadata_json": {},
    "score": 0.0325,
    "vector_distance": 0.41,
    "vector_rank": 2,
    "keyword_rank": 1,
    "identifier_match": False,
    "is_boilerplate": False,
    "context_text": "Neighbouring text.",
}

DB_ROW = {
    key: RETRIEVED_ROW[key]
    for key in ("id", "content", "record_id", "content_type", "section", "page_number", "metadata")
}

DOCUMENTS = [
    {
        "file_name": "data-model-reference-guide.pdf",
        "document_type": "reference guide",
        "topic_summary": "Siebel physical data model",
        "version_label": None,
        "chunk_count": 2855,
    },
    {
        "file_name": "untitled.pdf",
        "document_type": None,
        "topic_summary": None,
        "version_label": None,
        "chunk_count": 12,
    },
]

EVIDENCE_ROW = {
    **DB_ROW,
    "document_id": "doc-1",
    "raw_text": "Table: S_ORG_EXT Column: NAME",
    "semantic_text": "Document: Siebel Data Model Reference Guide\n\nTable: S_ORG_EXT",
    "chunk_type": "knowledge_object",
    "metadata": {
        **RETRIEVED_ROW["metadata"],
        "source_path": "data/data-model-reference-guide.pdf",
        "page_start": 812,
        "page_end": 813,
        "heading_chain": ["Siebel Data Model Reference Guide", "S_ORG_EXT"],
        "ordinal": 41,
        "chunk_count": 2855,
        "table_row_index": 3,
        "is_boilerplate": False,
    },
}

NEIGHBOURS = {
    "chunk-prev": {"id": "chunk-prev", "page_number": 811, "section": "S_ORG_EXT", "content": "Previous row."},
    "chunk-next": {"id": "chunk-next", "page_number": 813, "section": "S_ORG_EXT", "content": "Next row."},
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(service.gemini_config, "api_key", TEST_KEY)
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def retrieve_calls(monkeypatch):
    calls = []

    def fake_retrieve(query, filters=None, top_k=5, expand_context=True):
        calls.append((query, filters, top_k, expand_context))
        return [dict(RETRIEVED_ROW)]

    monkeypatch.setattr(service.retriever, "retrieve", fake_retrieve)
    return calls


def _raise(exc):
    def fail(*_args, **_kwargs):
        raise exc

    return fail


def _assert_error(response, status, code):
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert body["error"]["message"]
    return body["error"]


# --- request validation -------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": ""},
        {"query": "x", "top_k": 0},
        {"query": "x", "top_k": 21},
        {"query": "x", "top_k": "five"},
        {"query": "x", "topk": 3},
    ],
    ids=["missing-query", "empty-query", "top_k-0", "top_k-21", "top_k-type", "unknown-field"],
)
def test_search_rejects_invalid_requests(client, retrieve_calls, payload):
    error = _assert_error(client.post("/v1/search", json=payload), 422, "validation_error")
    assert error["details"]
    assert retrieve_calls == []


@pytest.mark.parametrize(
    "payload",
    [{}, {"chunk_ids": []}, {"chunk_ids": [f"id-{n}" for n in range(21)]}, {"chunk_ids": "chunk-a"}],
    ids=["missing", "empty", "over-limit", "not-a-list"],
)
def test_chunks_rejects_invalid_requests(client, payload):
    _assert_error(client.post("/v1/chunks", json=payload), 422, "validation_error")


# --- response shapes ----------------------------------------------------------


def test_search_returns_compact_results_and_passes_filters_through(client, retrieve_calls):
    response = client.post(
        "/v1/search",
        json={"query": "S_ORG_EXT columns", "top_k": 3, "file_name": "data-model-reference-guide.pdf", "version_label": ""},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["query"] == "S_ORG_EXT columns"
    assert body["filters"] == {"file_name": "data-model-reference-guide.pdf"}
    # Context expansion is off: neighbouring text is reached by id instead.
    assert retrieve_calls == [("S_ORG_EXT columns", {"file_name": "data-model-reference-guide.pdf"}, 3, False)]

    (result,) = body["results"]
    assert set(result) == set(SearchResult.model_fields)
    assert result["chunk_id"] == "chunk-a"
    assert result["page"] == 812
    assert result["prev_chunk_id"] == "chunk-prev"
    assert result["table_columns"] == ["Table", "Column"]
    # Raw ranking signals are preserved as the retriever produced them.
    assert (result["score"], result["vector_distance"], result["vector_rank"], result["keyword_rank"]) == (
        0.0325, 0.41, 2, 1,
    )
    # No metadata blob, embedding-side text, or unattributed neighbour text.
    for leaked in ("metadata", "semantic_text", "raw_text", "topic_summary", "embedding",
                   "surrounding_context", "context_text"):
        assert leaked not in result
    assert "Neighbouring text." not in response.text


def test_search_without_filters_sends_none(client, retrieve_calls):
    assert client.post("/v1/search", json={"query": "x"}).status_code == 200
    assert retrieve_calls == [("x", None, 5, False)]


def test_chunks_preserve_order_dedupe_and_report_missing(client, monkeypatch):
    seen = []

    def fake_fetch(ids):
        seen.append(ids)
        return [dict(DB_ROW)]

    monkeypatch.setattr(service, "_fetch_chunk_rows", fake_fetch)
    response = client.post("/v1/chunks", json={"chunk_ids": ["unknown", "chunk-a", "unknown"]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert seen == [["unknown", "chunk-a"]]
    assert body["missing"] == ["unknown"]
    (chunk,) = body["chunks"]
    assert set(chunk) == set(Chunk.model_fields)
    assert chunk["chunk_id"] == "chunk-a"
    assert chunk["next_chunk_id"] == "chunk-next"


def test_documents_keep_the_catalog_and_add_parsed_titles(client, monkeypatch):
    monkeypatch.setattr(service.retriever, "list_documents", lambda: [dict(d) for d in DOCUMENTS])
    monkeypatch.setattr(
        service, "_fetch_document_titles",
        lambda: {"data-model-reference-guide.pdf": "Siebel Data Model Reference Guide"},
    )
    response = client.get("/v1/documents")

    assert response.status_code == 200, response.text
    body = response.json()
    assert [set(d) for d in body] == [set(Document.model_fields)] * 2
    # Existing fields pass through unchanged, in the retriever's order.
    assert [{k: v for k, v in d.items() if k != "document_title"} for d in body] == DOCUMENTS
    # A title is reported only where ingestion recorded one; none is invented.
    assert [d["document_title"] for d in body] == ["Siebel Data Model Reference Guide", None]


# --- evidence -----------------------------------------------------------------


@pytest.fixture
def evidence_calls(monkeypatch):
    calls = []
    other = {**EVIDENCE_ROW, "id": "chunk-b", "page_number": 900,
             "metadata": {**EVIDENCE_ROW["metadata"], "prev_chunk_id": "chunk-gone", "next_chunk_id": None}}
    rows = {"chunk-a": EVIDENCE_ROW, "chunk-b": other}

    def fake_fetch(ids):
        calls.append(ids)
        return [dict(rows[i]) for i in ids if i in rows], dict(NEIGHBOURS)

    monkeypatch.setattr(service, "_fetch_evidence_rows", fake_fetch)
    return calls


def test_evidence_returns_full_provenance(client, evidence_calls):
    response = client.post("/v1/evidence", json={"chunk_ids": ["chunk-a"]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["missing"] == []
    (item,) = body["evidence"]
    assert set(item) == set(Evidence.model_fields)
    assert item["chunk_id"] == "chunk-a"
    assert item["document_id"] == "doc-1"
    assert item["file_name"] == "data-model-reference-guide.pdf"
    assert item["document_title"] == "Siebel Data Model Reference Guide"
    assert item["source_path"] == "data/data-model-reference-guide.pdf"
    assert (item["page_number"], item["page_start"], item["page_end"]) == (812, 812, 813)
    assert item["section_path"] == "Siebel Data Model Reference Guide > S_ORG_EXT"
    assert item["heading_chain"] == ["Siebel Data Model Reference Guide", "S_ORG_EXT"]
    assert (item["chunk_type"], item["content_type"]) == ("knowledge_object", "table_row")
    assert (item["ordinal"], item["chunk_count"], item["table_row_index"]) == (41, 2855, 3)
    assert item["table_columns"] == ["Table", "Column"]
    assert item["raw_text"] == "Table: S_ORG_EXT Column: NAME"
    assert item["semantic_text"].startswith("Document: Siebel Data Model Reference Guide")
    assert item["metadata"]["topic_summary"]  # the stored metadata, unabridged
    assert "embedding" not in item and "embedding" not in item["metadata"]


def test_evidence_neighbours_carry_their_own_id_and_page(client, evidence_calls):
    item = client.post("/v1/evidence", json={"chunk_ids": ["chunk-a"]}).json()["evidence"][0]

    assert set(item["previous"]) == set(NeighbourChunk.model_fields)
    assert item["previous"] == {
        "chunk_id": "chunk-prev", "found": True, "page_number": 811, "section": "S_ORG_EXT", "content": "Previous row.",
    }
    assert item["next"] == {
        "chunk_id": "chunk-next", "found": True, "page_number": 813, "section": "S_ORG_EXT", "content": "Next row.",
    }


def test_evidence_for_several_ids_keeps_order_and_reports_missing(client, evidence_calls):
    body = client.post("/v1/evidence", json={"chunk_ids": ["chunk-b", "nope", "chunk-a", "chunk-b"]}).json()

    assert evidence_calls == [["chunk-b", "nope", "chunk-a"]]
    assert [item["chunk_id"] for item in body["evidence"]] == ["chunk-b", "chunk-a"]
    assert body["missing"] == ["nope"]
    chunk_b = body["evidence"][0]
    assert chunk_b["page_number"] == 900
    # A stored link to a row that no longer exists is reported, not dropped.
    assert chunk_b["previous"] == {
        "chunk_id": "chunk-gone", "found": False, "page_number": None, "section": None, "content": None,
    }
    # The last chunk of a document has no next chunk.
    assert chunk_b["next"] is None


def test_evidence_with_only_unknown_ids(client, evidence_calls):
    body = client.post("/v1/evidence", json={"chunk_ids": ["nope"]}).json()
    assert body == {"evidence": [], "missing": ["nope"]}


@pytest.mark.parametrize(
    "payload",
    [{}, {"chunk_ids": []}, {"chunk_ids": [f"id-{n}" for n in range(21)]}, {"chunk_ids": "chunk-a"},
     {"chunk_ids": ["a"], "extra": 1}],
    ids=["missing", "empty", "over-limit", "not-a-list", "unknown-field"],
)
def test_evidence_rejects_invalid_requests(client, evidence_calls, payload):
    _assert_error(client.post("/v1/evidence", json=payload), 422, "validation_error")
    assert evidence_calls == []


def test_evidence_database_errors_are_mapped(client, monkeypatch):
    monkeypatch.setattr(service, "_fetch_evidence_rows", _raise(psycopg2.OperationalError("timeout expired")))
    _assert_error(client.post("/v1/evidence", json={"chunk_ids": ["a"]}), 503, "db_unavailable")

    monkeypatch.setattr(service, "_fetch_evidence_rows", _raise(psycopg2.ProgrammingError("bad")))
    _assert_error(client.post("/v1/evidence", json={"chunk_ids": ["a"]}), 500, "db_error")


# --- error mapping ------------------------------------------------------------


def test_missing_gemini_key_is_config_missing(client, retrieve_calls, monkeypatch):
    monkeypatch.setattr(service.gemini_config, "api_key", "")
    error = _assert_error(client.post("/v1/search", json={"query": "x"}), 500, "config_missing")
    assert "GEMINI_API_KEY" in error["message"]
    assert retrieve_calls == []


def test_unreachable_database_is_db_unavailable(client, monkeypatch):
    monkeypatch.setattr(
        service.retriever,
        "list_documents",
        _raise(psycopg2.OperationalError('connection to server at "10.0.0.1", port 5432 failed: timeout expired')),
    )
    error = _assert_error(client.get("/v1/documents"), 503, "db_unavailable")
    assert "timeout expired" in error["message"]


def test_other_database_errors_are_db_error(client, monkeypatch):
    monkeypatch.setattr(service, "_fetch_chunk_rows", _raise(psycopg2.ProgrammingError("relation does not exist")))
    _assert_error(client.post("/v1/chunks", json={"chunk_ids": ["a"]}), 500, "db_error")


def test_gemini_failure_is_embedding_failed_and_redacted(client, monkeypatch):
    leaky = requests.ConnectionError(
        f"Max retries exceeded with url: /v1beta/models/m:batchEmbedContents?key={TEST_KEY}"
    )
    monkeypatch.setattr(service.retriever, "retrieve", _raise(leaky))
    response = client.post("/v1/search", json={"query": "x"})

    error = _assert_error(response, 502, "embedding_failed")
    assert "key=<redacted>" in error["message"]
    assert TEST_KEY not in response.text


def test_unexpected_errors_are_generic(client, monkeypatch):
    monkeypatch.setattr(service.retriever, "list_documents", _raise(KeyError("internal detail")))
    response = client.get("/v1/documents")

    _assert_error(response, 500, "internal_error")
    assert "internal detail" not in response.text


def test_unknown_route_is_structured(client):
    _assert_error(client.get("/v1/nope"), 404, "not_found")


# --- health -------------------------------------------------------------------


def test_health_ok(client, monkeypatch):
    monkeypatch.setattr(service, "_ping_database", lambda: None)
    response = client.get("/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "database": True,
        "database_error": None,
        "gemini_key_configured": True,
    }


def test_health_degraded_when_database_down(client, monkeypatch):
    monkeypatch.setattr(service, "_ping_database", _raise(psycopg2.OperationalError("timeout expired")))
    body = client.get("/v1/health").json()

    assert body["status"] == "degraded"
    assert body["database"] is False
    assert "timeout expired" in body["database_error"]


def test_health_degraded_without_key_never_reveals_it(client, monkeypatch):
    monkeypatch.setattr(service, "_ping_database", lambda: None)
    monkeypatch.setattr(service.gemini_config, "api_key", "")
    body = client.get("/v1/health").json()

    assert body["status"] == "degraded"
    assert body["gemini_key_configured"] is False
