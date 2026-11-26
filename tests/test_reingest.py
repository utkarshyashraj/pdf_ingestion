"""
Re-ingesting a document replaces its chunks, atomically.

The database is a stand-in that keeps psycopg2's transaction semantics as
ingest_pdf relies on them: writes are staged, ``with conn:`` commits them on
success and discards them on an exception. It understands only the statement
shapes the ingest issues. Parsing input is synthetic, and the embedder and
metadata model are stubbed, so nothing leaves the process.
"""
from __future__ import annotations

import re

import pytest

from pdf_ingestion import push_to_vectordb as ingest
from pdf_ingestion.db import CHUNKS_TABLE, DOCUMENTS_TABLE, SOURCES_TABLE

CHUNK_COLUMNS = [
    "id", "source_id", "document_id", "record_id", "content_type", "chunk_type", "content",
    "semantic_text", "raw_text", "page_number", "section", "timestamp", "metadata", "embedding",
]
COLUMNS = {
    SOURCES_TABLE: ["id", "name", "source_type", "description"],
    DOCUMENTS_TABLE: ["id", "source_id", "file_name", "source_path", "title", "doc_meta_json", "metadata"],
    CHUNKS_TABLE: CHUNK_COLUMNS,
}


class FakeDatabase:
    def __init__(self):
        self.chunks: dict[str, dict] = {}
        self.statements: list[tuple[str, object]] = []


class FakeCursor:
    def __init__(self, connection):
        self.connection = connection
        self.rowcount = -1
        self._result = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.connection.database.statements.append((sql, params))
        staged = self.connection.staged()
        text = " ".join(sql.split())
        if text.startswith("SELECT column_name"):
            self._result = [(name, "NEVER") for name in COLUMNS[params[0]]]
        elif text.startswith(f"INSERT INTO {CHUNKS_TABLE} "):
            columns = re.match(rf"INSERT INTO {CHUNKS_TABLE} \(([^)]*)\)", text).group(1).split(", ")
            row = dict(zip(columns, params))
            staged[row["id"]] = row
        elif text.startswith("INSERT INTO"):
            pass  # sources and documents: not under test
        elif text.startswith(f"DELETE FROM {CHUNKS_TABLE}"):
            keep = set(params["keep"])
            doomed = [i for i, r in staged.items() if r["document_id"] == params["document_id"] and i not in keep]
            for chunk_id in doomed:
                del staged[chunk_id]
            self.rowcount = len(doomed)
        else:
            raise AssertionError(f"unexpected statement: {text[:80]}")

    def fetchall(self):
        return self._result


class FakeConnection:
    """psycopg2-style: ``with conn`` commits on success, rolls back on error; it does not close."""

    def __init__(self, database: FakeDatabase):
        self.database = database
        self._pending: dict[str, dict] | None = None
        self.committed = self.rolled_back = 0

    def staged(self) -> dict[str, dict]:
        if self._pending is None:
            self._pending = {k: dict(v) for k, v in self.database.chunks.items()}
        return self._pending

    def cursor(self):
        return FakeCursor(self)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            if self._pending is not None:
                self.database.chunks = self._pending
            self.committed += 1
        else:
            self.rolled_back += 1
        self._pending = None
        return False

    def close(self):
        pass


class FakeEmbedder:
    calls = 0
    fail_on_call: int | None = None

    def __init__(self, *_args, **_kwargs):
        pass

    def embed_documents(self, texts):
        type(self).calls += 1
        if type(self).calls == type(self).fail_on_call:
            raise RuntimeError("embedding service failed")
        return [[0.0, 1.0] for _ in texts]


def _elements(sections: list[str]) -> list[dict]:
    """One heading plus one substantive paragraph per section."""
    elements = []
    for title in sections:
        hierarchy = {"h1": title, "section_path": title, "depth": 1}
        elements.append({"text": title, "element_type": "heading", "page_number": 1,
                         "heading_level": 1, "hierarchy": hierarchy})
        elements.append({"text": f"The {title} section explains its subject in enough words to be indexed.",
                         "element_type": "paragraph", "page_number": 1, "heading_level": None,
                         "hierarchy": hierarchy})
    return elements


@pytest.fixture
def database(monkeypatch):
    database = FakeDatabase()
    connections: list[FakeConnection] = []

    def connect(_config=None):
        connection = FakeConnection(database)
        connections.append(connection)
        return connection

    FakeEmbedder.calls = 0
    FakeEmbedder.fail_on_call = None
    monkeypatch.setattr(ingest, "connect", connect)
    monkeypatch.setattr(ingest, "GeminiEmbedder", FakeEmbedder)
    monkeypatch.setattr(ingest, "extract_document_metadata", lambda *a, **k: {})
    monkeypatch.setattr(ingest, "WRITE_BATCH_SIZE", 2)
    database.connections = connections
    return database


def _ingest(monkeypatch, sections, path="data/guide.pdf"):
    monkeypatch.setattr(
        ingest, "parse_document",
        lambda _path: {"elements": _elements(sections), "document": {"title": "Guide", "page_count": 1}},
    )
    return ingest.ingest_pdf(path)


def _document_chunks(database, document_id):
    return {i: r for i, r in database.chunks.items() if r["document_id"] == document_id}


def test_first_ingest_stores_every_chunk(database, monkeypatch):
    result = _ingest(monkeypatch, ["Alpha", "Beta", "Gamma", "Delta"])

    stored = _document_chunks(database, result["document_id"])
    assert len(stored) == result["chunks"] == 4
    assert result["removed"] == 0


def test_reingest_removes_chunks_the_new_parse_no_longer_produces(database, monkeypatch):
    first = _ingest(monkeypatch, ["Alpha", "Beta", "Gamma", "Delta"])
    old_ids = set(_document_chunks(database, first["document_id"]))

    second = _ingest(monkeypatch, ["Alpha", "Beta", "Epsilon"])
    stored = _document_chunks(database, second["document_id"])

    assert second["document_id"] == first["document_id"]
    assert len(stored) == second["chunks"] == 3
    assert second["removed"] == len(old_ids - set(stored))
    assert second["removed"] > 0
    assert not any("Gamma" in r["content"] or "Delta" in r["content"] for r in stored.values())
    assert any("Epsilon" in r["content"] for r in stored.values())


def test_unchanged_chunks_keep_their_ids(database, monkeypatch):
    first = _ingest(monkeypatch, ["Alpha", "Beta", "Gamma"])
    before = set(_document_chunks(database, first["document_id"]))

    second = _ingest(monkeypatch, ["Alpha", "Beta", "Gamma"])
    after = set(_document_chunks(database, second["document_id"]))

    assert after == before
    assert second["removed"] == 0


def test_other_documents_are_never_touched(database, monkeypatch):
    other = _ingest(monkeypatch, ["Other one", "Other two"], path="data/other.pdf")
    other_rows = dict(_document_chunks(database, other["document_id"]))
    already = len(database.statements)

    target = _ingest(monkeypatch, ["Alpha", "Beta", "Gamma"])
    _ingest(monkeypatch, ["Alpha"])

    assert other["document_id"] != target["document_id"]
    assert _document_chunks(database, other["document_id"]) == other_rows
    deletes = [p for s, p in database.statements[already:] if s.lstrip().startswith("DELETE")]
    assert len(deletes) == 2
    assert all(p["document_id"] == target["document_id"] for p in deletes)


def test_failure_part_way_rolls_back_and_keeps_the_stored_chunks(database, monkeypatch):
    first = _ingest(monkeypatch, ["Alpha", "Beta", "Gamma", "Delta"])
    before = {i: dict(r) for i, r in database.chunks.items()}

    # Batches are two chunks; the second batch's embedding call fails after the
    # first batch has already been written inside the transaction.
    FakeEmbedder.calls = 0
    FakeEmbedder.fail_on_call = 2
    with pytest.raises(RuntimeError, match="embedding service failed"):
        _ingest(monkeypatch, ["Alpha", "Epsilon", "Zeta", "Eta"])

    assert database.chunks == before
    assert set(_document_chunks(database, first["document_id"])) == set(before)
    assert database.connections[-1].rolled_back == 1
    assert database.connections[-1].committed == 0


def test_an_empty_parse_deletes_nothing(database, monkeypatch):
    first = _ingest(monkeypatch, ["Alpha", "Beta"])
    before = dict(database.chunks)

    # Elements exist but none is substantive, so no chunk is produced.
    monkeypatch.setattr(
        ingest, "parse_document",
        lambda _path: {"elements": [{"text": "x", "element_type": "paragraph", "page_number": 1,
                                      "heading_level": None, "hierarchy": {}}],
                       "document": {"title": "Guide"}},
    )
    result = ingest.ingest_pdf("data/guide.pdf")

    assert result["chunks"] == 0
    assert result["removed"] == 0
    assert database.chunks == before
    assert not [s for s, _ in database.statements[-3:] if s.lstrip().startswith("DELETE")]
    assert _document_chunks(database, first["document_id"]) == before


def test_obsolete_chunk_delete_is_scoped_to_the_document():
    sql = " ".join(ingest.OBSOLETE_CHUNKS_SQL.split())
    assert sql == (
        f"DELETE FROM {CHUNKS_TABLE} WHERE document_id = %(document_id)s AND NOT (id = ANY(%(keep)s));"
    )
