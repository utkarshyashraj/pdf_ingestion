"""
Builds the enriched string that gets embedded.

A chunk's body alone often lacks the context that makes it findable: a table
row does not repeat the document version, and a mid-section window does not
restate its heading. Prepending that context is what the ``semantic_text``
column exists to hold, keeping it separate from the verbatim body in
``raw_text``.
"""
from __future__ import annotations

from pdf_ingestion.identifiers import flatten_identifiers

# Context fields worth prepending, in the order they should appear.
DOC_CONTEXT_FIELDS = (
    "document_type",
    "version_label",
    "effective_date",
    "geographic_scope",
    "scope",
)

MAX_IDENTIFIERS_IN_CONTEXT = 8


def build_semantic_text(
    chunk: dict,
    doc_meta: dict | None = None,
    file_name: str | None = None,
) -> str:
    """
    Compose document context, section path, and identifiers ahead of the body.
    """
    lines: list[str] = []

    title = chunk.get("structural_meta", {}).get("title")
    if title:
        lines.append(f"Document: {title}")
    elif file_name:
        lines.append(f"Document: {file_name}")

    if doc_meta:
        context = [
            f"{field.replace('_', ' ').title()}: {doc_meta[field]}"
            for field in DOC_CONTEXT_FIELDS
            if doc_meta.get(field)
        ]
        if context:
            lines.append(" | ".join(context))

    stable_path = chunk.get("stable_path")
    if stable_path:
        lines.append(f"Section: {stable_path}")

    identifiers = flatten_identifiers(chunk.get("identifiers") or {})
    if identifiers:
        shown = identifiers[:MAX_IDENTIFIERS_IN_CONTEXT]
        lines.append(f"Identifiers: {', '.join(shown)}")

    body = chunk.get("content") or chunk.get("raw_text") or ""
    lines.append("")
    lines.append(body)

    return "\n".join(lines).strip()
