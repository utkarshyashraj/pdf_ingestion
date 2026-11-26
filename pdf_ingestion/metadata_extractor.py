from __future__ import annotations

import json
import logging
import re

import requests

from pdf_ingestion.config import GeminiConfig, gemini_config
from pdf_ingestion.gemini_client import call_gemini_chat
from pdf_ingestion.prompts import DOCUMENT_METADATA_SCHEMA, build_metadata_extraction_messages

logger = logging.getLogger(__name__)


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text to approximately max_tokens (4 chars/token heuristic)."""
    char_limit = max_tokens * 4
    if len(text) <= char_limit:
        return text
    return text[:char_limit]


def _parse_json_from_llm(raw: str) -> dict:
    """Extract JSON from an LLM response that may contain markdown fences."""
    cleaned = raw.strip()
    match = re.search(r"```(?:json)?\s*\n?(.*?)```", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(1).strip()
    return json.loads(cleaned)


def _validate_metadata(meta: dict) -> dict:
    """Ensure required fields exist; null-fill optional ones."""
    required = DOCUMENT_METADATA_SCHEMA.get("required", [])
    for field in required:
        if field not in meta or meta[field] is None:
            meta[field] = "unknown"

    all_props = DOCUMENT_METADATA_SCHEMA.get("properties", {})
    for key in all_props:
        if key not in meta:
            meta[key] = None

    return meta


# A handful of short string fields: a few hundred output tokens, leaving the
# rest of the budget for low-level thinking, which counts against it.
METADATA_MAX_OUTPUT_TOKENS = 2048
METADATA_THINKING_LEVEL = "low"
# One attempt waits at most this long; a read timeout is not retried.
METADATA_TIMEOUT_SECONDS = 60
METADATA_RETRIES = 2


def extract_document_metadata(
    text: str,
    llm_config: GeminiConfig | None = None,
    max_tokens: int = 4000,
    report: dict | None = None,
) -> dict:
    """
    Use Gemini to extract document-level metadata.

    Truncates the input text to max_tokens, calls generateContent,
    and parses the JSON response against DOCUMENT_METADATA_SCHEMA.
    Failure degrades to "unknown" fields; when ``report`` is given it
    records ``status`` ("ok" or "failed") and, on failure, ``error``, so
    the caller can say so instead of storing the placeholders silently.
    """
    if llm_config is None:
        llm_config = gemini_config

    truncated = _truncate_to_tokens(text, max_tokens)
    messages = build_metadata_extraction_messages(truncated)

    try:
        content = call_gemini_chat(
            messages,
            llm_config,
            temperature=0.0,
            json_mode=True,
            retries=METADATA_RETRIES,
            timeout=METADATA_TIMEOUT_SECONDS,
            max_output_tokens=METADATA_MAX_OUTPUT_TOKENS,
            thinking_level=METADATA_THINKING_LEVEL,
            retry_on_timeout=False,
        )
        meta = _parse_json_from_llm(content)
        if not isinstance(meta, dict):
            raise ValueError(f"metadata response is a {type(meta).__name__}, not an object")
        meta = _validate_metadata(meta)
        logger.info("Extracted metadata: document_type=%s", meta.get("document_type"))
        if report is not None:
            report["status"] = "ok"
        return meta

    except (requests.RequestException, json.JSONDecodeError, ValueError, RuntimeError) as exc:
        logger.error("Metadata extraction failed: %s", exc)
        if report is not None:
            report["status"] = "failed"
            report["error"] = str(exc)
        return _validate_metadata({})
