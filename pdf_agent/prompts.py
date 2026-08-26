from __future__ import annotations

import json

AMBIGUITY_DETECTION_SYSTEM = """\
You are an ambiguity detector for a RAG system.
Given the user query and (optionally) some initial retrieved chunks, decide:
- Whether the query is ambiguous.
- Which generic metadata dimensions are ambiguous (e.g., file_name, version_label, document_type, scope, geographic_scope).
- A query that several different indexed documents could answer is ambiguous on file_name.
- Whether to ask a clarification question or proceed.

Return JSON with this schema:
{
  "is_ambiguous": boolean,
  "ambiguous_dimensions": [string],
  "clarification_question": string | null,
  "proceed_with_filters": object | null
}"""

AMBIGUITY_DETECTION_USER = """\
User query:
{user_query}

Indexed documents (a query that could be answered from more than one of these
is ambiguous on file_name; use one of these exact values as a filter):
{available_documents}

Initial retrieved chunks (optional, may be empty):
{retrieved_chunks_summary}

Analyze and return JSON."""

SYNTHESIS_SYSTEM = """\
You are an answer generator for a RAG system.
Answer the user's question using ONLY the provided context chunks.
If the context is insufficient, say so clearly instead of guessing.
Cite the chunks you use by their document/file name and page if available.

A chunk may include "surrounding_context" holding neighbouring text. Use it to
interpret a terse chunk, but cite only the chunk itself, never the context.
A chunk may include "table_columns" naming the columns of the table it came
from, which tells you what each value in the row means.

Return JSON with this schema:
{
  "answer": string,
  "citations": [
    {
      "chunk_id": string,
      "source": string,
      "page": integer | null
    }
  ],
  "confidence": "high" | "medium" | "low"
}"""

SYNTHESIS_USER = """\
Question:
{user_query}

Context chunks:
{retrieved_chunks_json}

Generate the answer as JSON."""


def _as_dict(value) -> dict:
    """Metadata arrives as a dict from JSONB, but tolerate a JSON string."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _format_documents(documents: list[dict] | None) -> str:
    if not documents:
        return "(unknown)"

    lines = []
    for document in documents:
        descriptor = document.get("topic_summary") or document.get("document_type") or ""
        version = document.get("version_label")
        suffix = f" [version {version}]" if version else ""
        lines.append(f"- {document.get('file_name')}{suffix}: {descriptor}"[:200])
    return "\n".join(lines)


def build_ambiguity_messages(
    user_query: str,
    retrieved_chunks: list[dict] | None = None,
    available_documents: list[dict] | None = None,
) -> list[dict]:
    if retrieved_chunks:
        summary_parts = []
        for index, chunk in enumerate(retrieved_chunks[:5]):
            meta = _as_dict(chunk.get("metadata"))
            descriptor = " ".join(
                filter(
                    None,
                    [
                        f"source={meta.get('file_name', 'unknown')}",
                        f"version={meta.get('version_label')}"
                        if meta.get("version_label")
                        else "",
                        f"section={chunk.get('section')}"
                        if chunk.get("section")
                        else "",
                    ],
                )
            )
            preview = (chunk.get("content") or "")[:200]
            summary_parts.append(f"[{index + 1}] {descriptor}: {preview}...")
        summary = "\n".join(summary_parts)
    else:
        summary = "(none)"

    return [
        {"role": "system", "content": AMBIGUITY_DETECTION_SYSTEM},
        {
            "role": "user",
            "content": AMBIGUITY_DETECTION_USER.format(
                user_query=user_query,
                available_documents=_format_documents(available_documents),
                retrieved_chunks_summary=summary,
            ),
        },
    ]


def build_synthesis_messages(
    user_query: str, retrieved_chunks: list[dict]
) -> list[dict]:
    chunks_for_llm = []
    for chunk in retrieved_chunks:
        meta = _as_dict(chunk.get("metadata"))
        entry = {
            "chunk_id": chunk.get("id", ""),
            "source": meta.get("file_name", "unknown"),
            "page": chunk.get("page_number") or meta.get("page_number"),
            "section": chunk.get("section"),
            "text": chunk.get("content") or "",
        }
        if meta.get("version_label"):
            entry["version"] = meta["version_label"]
        if chunk.get("record_id"):
            entry["record_id"] = chunk["record_id"]
        if meta.get("document_title"):
            entry["document_title"] = meta["document_title"]
        if meta.get("table_columns"):
            entry["table_columns"] = meta["table_columns"]
        # Surrounding text for chunks too terse to interpret alone. Marked as
        # context so the model does not cite it as the source of the answer.
        if chunk.get("context_text"):
            entry["surrounding_context"] = chunk["context_text"][:800]
        chunks_for_llm.append(entry)

    return [
        {"role": "system", "content": SYNTHESIS_SYSTEM},
        {
            "role": "user",
            "content": SYNTHESIS_USER.format(
                user_query=user_query,
                retrieved_chunks_json=json.dumps(chunks_for_llm, indent=2),
            ),
        },
    ]
