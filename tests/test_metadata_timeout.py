"""Metadata extraction is bounded and reports failure; no network calls."""
from __future__ import annotations

import pytest
import requests

from pdf_ingestion import gemini_client, metadata_extractor
from pdf_ingestion.config import GeminiConfig
from pdf_ingestion.prompts import DOCUMENT_METADATA_SCHEMA


def _config() -> GeminiConfig:
    return GeminiConfig(
        api_key="test-key",
        api_base="https://example.invalid/v1beta",
        embedding_model="gemini-embedding-2",
        chat_model="gemini-3.8-flash",
    )


class _Response:
    def __init__(self, status: int, body: dict):
        self.status_code = status
        self._body = body

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def _ok(text: str, finish: str = "STOP") -> _Response:
    return _Response(200, {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": finish}],
        "usageMetadata": {"promptTokenCount": 10, "thoughtsTokenCount": 5, "candidatesTokenCount": 3},
    })


@pytest.fixture
def posts(monkeypatch):
    """Record each POST and answer from a queue of responses or exceptions."""
    calls: list[dict] = []
    queue: list = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(gemini_client.requests, "post", fake_post)
    monkeypatch.setattr(gemini_client.time, "sleep", lambda _s: None)
    return calls, queue


def test_metadata_request_bounds_thinking_output_and_time(posts):
    calls, queue = posts
    queue.append(_ok('{"document_type": "playbook", "topic_summary": "sales"}'))

    report: dict = {}
    meta = metadata_extractor.extract_document_metadata("text", _config(), report=report)

    assert meta["document_type"] == "playbook"
    assert report == {"status": "ok"}
    generation = calls[0]["json"]["generationConfig"]
    assert generation["thinkingConfig"] == {"thinkingLevel": "low"}
    assert generation["maxOutputTokens"] == metadata_extractor.METADATA_MAX_OUTPUT_TOKENS
    assert generation["responseMimeType"] == "application/json"
    assert calls[0]["timeout"] == metadata_extractor.METADATA_TIMEOUT_SECONDS
    assert calls[0]["timeout"] < 180


def test_read_timeout_is_not_retried_and_is_reported(posts):
    calls, queue = posts
    queue.extend([requests.ReadTimeout("slow"), requests.ReadTimeout("slow")])

    report: dict = {}
    meta = metadata_extractor.extract_document_metadata("text", _config(), report=report)

    assert len(calls) == 1
    assert report["status"] == "failed"
    assert "slow" in report["error"]
    assert meta["document_type"] == "unknown"
    assert meta["topic_summary"] == "unknown"


def test_transient_server_error_is_retried_once(posts):
    calls, queue = posts
    queue.extend([_Response(503, {}), _ok('{"document_type": "guide", "topic_summary": "x"}')])

    report: dict = {}
    meta = metadata_extractor.extract_document_metadata("text", _config(), report=report)

    assert len(calls) == 2
    assert meta["document_type"] == "guide"
    assert report["status"] == "ok"


def test_rejected_request_fails_once_with_api_message(posts):
    calls, queue = posts
    queue.append(_Response(400, {"error": {"message": "Invalid JSON payload: unknown field"}}))

    report: dict = {}
    metadata_extractor.extract_document_metadata("text", _config(), report=report)

    assert len(calls) == 1
    assert report["status"] == "failed"
    assert "HTTP 400" in report["error"]
    assert "unknown field" in report["error"]
    assert "test-key" not in report["error"]


def test_max_tokens_finish_is_a_clear_failure_not_a_retry(posts):
    calls, queue = posts
    queue.append(_ok('{"document_type": "pla', finish="MAX_TOKENS"))

    report: dict = {}
    metadata_extractor.extract_document_metadata("text", _config(), report=report)

    assert len(calls) == 1
    assert report["status"] == "failed"
    assert "maxOutputTokens" in report["error"]


def test_non_object_json_is_a_failure(posts):
    _calls, queue = posts
    queue.append(_ok('["not", "an", "object"]'))

    report: dict = {}
    meta = metadata_extractor.extract_document_metadata("text", _config(), report=report)

    assert report["status"] == "failed"
    assert meta["document_type"] == "unknown"


def test_report_is_optional(posts):
    _calls, queue = posts
    queue.append(requests.ReadTimeout("slow"))
    assert metadata_extractor.extract_document_metadata("text", _config())["document_type"] == "unknown"


def test_default_chat_call_keeps_its_previous_payload(posts):
    """The agent's chat calls are unchanged: no thinking or output limit added."""
    calls, queue = posts
    queue.append(_ok("hello"))

    gemini_client.call_gemini_chat([{"role": "user", "content": "hi"}], _config(), json_mode=False)

    generation = calls[0]["json"]["generationConfig"]
    assert "thinkingConfig" not in generation
    assert "maxOutputTokens" not in generation
    assert calls[0]["timeout"] == 180


def test_schema_has_only_scalar_fields():
    """An unbounded array field was never read downstream; keep output small."""
    kinds = {spec["type"] for spec in DOCUMENT_METADATA_SCHEMA["properties"].values()}
    assert kinds == {"string"}
