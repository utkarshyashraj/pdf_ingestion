"""
Embedding request contract, response validation, and fail-clear configuration.

The Gemini API is never called: requests.post / requests.get are replaced, so
the suite costs nothing. The request shapes asserted here follow Google's
documented contract for batchEmbedContents (see pdf_ingestion/embeddings.py).
"""
from __future__ import annotations

import math

import pytest
import requests

from pdf_agent import doctor
from pdf_ingestion import db, embeddings
from pdf_ingestion.config import ConfigurationError, GeminiConfig, VectorDBConfig
from pdf_ingestion.embeddings import (
    EXPECTED_DIMENSIONS,
    EmbeddingDimensionError,
    EmbeddingResponseError,
    GeminiEmbedder,
)

KEY = "test-key-0123456789"


class FakeResponse:
    def __init__(self, status=200, body=None):
        self.status_code = status
        self._body = body if body is not None else {}

    @property
    def ok(self):
        return 200 <= self.status_code < 300

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class Calls(list):
    queue: list


@pytest.fixture
def posts(monkeypatch):
    """Record every POST; reply with queued responses (default: valid vectors for each request)."""
    calls = Calls()
    queue: list = []

    def fake_post(url, headers=None, json=None, timeout=None, **kwargs):
        calls.append({"url": url, "headers": headers, "json": json, "kwargs": kwargs})
        if queue:
            reply = queue.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        return FakeResponse(body={"embeddings": [{"values": [0.5] * EXPECTED_DIMENSIONS} for _ in json["requests"]]})

    monkeypatch.setattr(embeddings.requests, "post", fake_post)
    monkeypatch.setattr(embeddings.time, "sleep", lambda _s: None)
    calls.queue = queue
    return calls


def _embedder(model="gemini-embedding-2", **overrides):
    return GeminiEmbedder(GeminiConfig(api_key=KEY, embedding_model=model, chat_model="gemini-3.8-flash", **overrides))


# --- request payloads -----------------------------------------------------------


def test_gemini_embedding_2_uses_documented_prefixes_and_no_task_type(posts):
    embedder = _embedder()
    embedder.embed_documents(["Siebel REST API"])
    embedder.embed_query("how to authenticate")

    document, query = posts[0]["json"]["requests"][0], posts[1]["json"]["requests"][0]
    assert posts[0]["url"].endswith("/models/gemini-embedding-2:batchEmbedContents")
    assert document == {
        "model": "models/gemini-embedding-2",
        "content": {"parts": [{"text": "title: none | text: Siebel REST API"}]},
        "embedContentConfig": {"outputDimensionality": 768},
    }
    assert query["content"]["parts"][0]["text"] == "task: search result | query: how to authenticate"
    assert "taskType" not in str(posts[0]["json"]) and "taskType" not in str(posts[1]["json"])


def test_gemini_embedding_001_puts_task_type_in_the_config(posts):
    _embedder("gemini-embedding-001").embed_query("how to authenticate")

    request = posts[0]["json"]["requests"][0]
    assert request["embedContentConfig"] == {"outputDimensionality": 768, "taskType": "RETRIEVAL_QUERY"}
    assert request["content"]["parts"][0]["text"] == "how to authenticate"


def test_documents_and_queries_use_the_same_model_and_size(posts):
    embedder = _embedder()
    embedder.embed_documents(["a", "b"])
    embedder.embed_query("c")
    sent = [r for call in posts for r in call["json"]["requests"]]
    assert {r["model"] for r in sent} == {"models/gemini-embedding-2"}
    assert {r["embedContentConfig"]["outputDimensionality"] for r in sent} == {768}


def test_batches_respect_batch_size(posts):
    embedder = GeminiEmbedder(GeminiConfig(api_key=KEY, embedding_model="gemini-embedding-2"), batch_size=2)
    vectors = embedder.embed_documents(["a", "b", "c"])
    assert len(vectors) == 3
    assert [len(call["json"]["requests"]) for call in posts] == [2, 1]


def test_api_key_travels_in_a_header_never_the_url(posts):
    _embedder().embed_query("x")
    assert posts[0]["headers"]["x-goog-api-key"] == KEY
    assert KEY not in posts[0]["url"]
    assert "params" not in posts[0]["kwargs"]


def test_probe_is_one_call_in_the_ingestion_and_query_forms(posts):
    dimensions = _embedder().probe()
    assert dimensions == {"document": 768, "query": 768}
    assert len(posts) == 1
    texts = [r["content"]["parts"][0]["text"] for r in posts[0]["json"]["requests"]]
    assert texts == ["title: none | text: ping", "task: search result | query: ping"]


# --- normalisation ----------------------------------------------------------------


def test_gemini_embedding_001_vectors_are_normalised(posts):
    posts.queue.append(FakeResponse(body={"embeddings": [{"values": [2.0] * EXPECTED_DIMENSIONS}]}))
    (vector,) = _embedder("gemini-embedding-001").embed_documents(["x"])
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0)


def test_gemini_embedding_2_vectors_are_returned_as_given(posts):
    raw = [2.0] * EXPECTED_DIMENSIONS
    posts.queue.append(FakeResponse(body={"embeddings": [{"values": raw}]}))
    (vector,) = _embedder().embed_documents(["x"])
    assert vector == raw


# --- validation without paid retries ------------------------------------------------


def test_wrong_dimension_fails_without_retrying(posts):
    posts.queue.append(FakeResponse(body={"embeddings": [{"values": [0.1] * 3072}]}))
    with pytest.raises(EmbeddingDimensionError, match="3072"):
        _embedder().embed_query("x")
    assert len(posts) == 1


@pytest.mark.parametrize(
    "body",
    [{}, {"embeddings": None}, {"embeddings": [{"vector": [1]}]}, {"embeddings": []}, ValueError("not json")],
    ids=["no-embeddings", "null", "no-values", "too-few", "not-json"],
)
def test_malformed_response_fails_without_retrying(posts, body):
    posts.queue.append(FakeResponse(body=body))
    with pytest.raises(EmbeddingResponseError):
        _embedder().embed_query("x")
    assert len(posts) == 1


def test_rejected_request_fails_once_with_the_api_message_and_no_key(posts):
    posts.queue.append(FakeResponse(400, {"error": {"message": "task_type is not supported"}}))
    with pytest.raises(EmbeddingResponseError) as raised:
        _embedder().embed_query("x")
    assert "HTTP 400" in str(raised.value) and "task_type is not supported" in str(raised.value)
    assert KEY not in str(raised.value)
    assert len(posts) == 1


def test_transient_failures_are_retried(posts):
    posts.queue.extend([FakeResponse(503), requests.ConnectionError("reset")])
    assert len(_embedder().embed_query("x")) == 768
    assert len(posts) == 3


def test_persistent_transient_failure_gives_up_after_three(posts):
    posts.queue.extend([FakeResponse(503)] * 3)
    with pytest.raises(EmbeddingResponseError, match="unavailable"):
        _embedder().embed_query("x")
    assert len(posts) == 3


# --- fail-clear configuration -----------------------------------------------------------


@pytest.mark.parametrize(
    "settings, missing",
    [
        ({"api_key": "", "embedding_model": "gemini-embedding-2"}, "GEMINI_API_KEY"),
        ({"api_key": "__FILL_ME__", "embedding_model": "gemini-embedding-2"}, "GEMINI_API_KEY"),
        ({"api_key": KEY, "embedding_model": ""}, "EMBEDDING_MODEL"),
    ],
    ids=["no-key", "placeholder-key", "no-model"],
)
def test_embedder_refuses_incomplete_configuration(settings, missing):
    with pytest.raises(ConfigurationError, match=missing) as raised:
        GeminiEmbedder(GeminiConfig(**settings))
    assert "__FILL_ME__" not in str(raised.value)


def test_undocumented_model_is_refused():
    with pytest.raises(ConfigurationError, match="text-embedding-004"):
        GeminiEmbedder(GeminiConfig(api_key=KEY, embedding_model="text-embedding-004"))


def test_no_remote_database_or_password_default(monkeypatch):
    for name in ("VECTORDB_HOST", "VECTORDB_NAME", "VECTORDB_USER", "VECTORDB_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    config = VectorDBConfig()
    assert (config.host, config.dbname, config.user, config.password) == ("", "", "", "")
    assert config.missing() == ["VECTORDB_HOST", "VECTORDB_NAME", "VECTORDB_USER"]


def test_no_model_defaults(monkeypatch):
    for name in ("EMBEDDING_MODEL", "CHAT_MODEL", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    config = GeminiConfig()
    assert (config.embedding_model, config.chat_model) == ("", "")
    assert config.missing_for_embedding() == ["GEMINI_API_KEY", "EMBEDDING_MODEL"]


def test_connect_refuses_before_reaching_the_network(monkeypatch):
    def never(**_kwargs):
        raise AssertionError("psycopg2.connect must not be called")

    monkeypatch.setattr(db.psycopg2, "connect", never)
    with pytest.raises(ConfigurationError, match="VECTORDB_PASSWORD"):
        db.connect(VectorDBConfig(host="localhost", dbname="ragdb", user="postgres", password="__FILL_ME__"))
    with pytest.raises(ConfigurationError, match="VECTORDB_HOST"):
        db.connect(VectorDBConfig(host="", dbname="ragdb", user="postgres", password=""))


# --- doctor --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "type_name, expected",
    [("vector(768)", 768), ("vector(3072)", 3072), ("vector", None), ("text", None), (None, None)],
)
def test_vector_dimension_parsing(type_name, expected):
    assert doctor.vector_dimension(type_name) == expected


def test_doctor_names_missing_settings_without_values():
    db_config = VectorDBConfig(host="localhost", dbname="ragdb", user="postgres", password="__FILL_ME__")
    llm = GeminiConfig(api_key="__FILL_ME__", embedding_model="gemini-embedding-2", chat_model="gemini-3.8-flash")
    (result,) = doctor.check_config(db_config, llm)
    assert not result.ok
    assert "GEMINI_API_KEY" in result.detail and "VECTORDB_PASSWORD" in result.detail
    assert "__FILL_ME__" not in result.detail


def test_doctor_makes_no_paid_call_when_configuration_is_incomplete(monkeypatch):
    monkeypatch.setattr(embeddings.requests, "post", lambda *a, **k: pytest.fail("no embedding call expected"))
    monkeypatch.setattr(doctor.requests, "get", lambda *a, **k: pytest.fail("no model lookup expected"))
    db_config = VectorDBConfig(host="localhost", dbname="ragdb", user="postgres", password="__FILL_ME__")
    llm = GeminiConfig(api_key="__FILL_ME__", embedding_model="gemini-embedding-2", chat_model="gemini-3.8-flash")
    results = doctor.run_diagnostics(db_config, llm)
    assert results[-1].name == "embedding probe" and not results[-1].ok
    assert "skipped" in results[-1].detail
