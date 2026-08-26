from __future__ import annotations

import json
import logging
import re

import requests

from pdf_ingestion.config import OllamaConfig, ollama_config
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


def extract_document_metadata(
    text: str,
    llm_config: OllamaConfig | None = None,
    max_tokens: int = 4000,
) -> dict:
    """
    Use llama3.2 via Ollama to extract document-level metadata.

    Truncates the input text to max_tokens, calls the chat completion
    endpoint, and parses the JSON response against DOCUMENT_METADATA_SCHEMA.
    """
    if llm_config is None:
        llm_config = ollama_config

    truncated = _truncate_to_tokens(text, max_tokens)
    messages = build_metadata_extraction_messages(truncated)

    endpoint = f"{llm_config.base_url}/api/chat"
    payload = {
        "model": llm_config.chat_model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.0},
    }

    try:
        resp = requests.post(endpoint, json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()

        content = data.get("message", {}).get("content", "")
        meta = _parse_json_from_llm(content)
        meta = _validate_metadata(meta)
        logger.info("Extracted metadata: document_type=%s", meta.get("document_type"))
        return meta

    except (requests.RequestException, json.JSONDecodeError, ValueError) as exc:
        logger.error("Metadata extraction failed: %s", exc)
        return _validate_metadata({})
