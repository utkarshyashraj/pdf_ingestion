from __future__ import annotations

import json

DOCUMENT_METADATA_SCHEMA = {
    "type": "object",
    "properties": {
        "document_type": {"type": "string"},
        "topic_summary": {"type": "string"},
        "scope": {"type": "string"},
        "geographic_scope": {"type": "string"},
        "version_label": {"type": "string"},
        "effective_date": {"type": "string"},
        "related_entities": {"type": "array", "items": {"type": "string"}},
        "sensitivity": {"type": "string"},
        "language": {"type": "string"},
    },
    "required": ["document_type", "topic_summary"],
}

DOCUMENT_METADATA_SCHEMA_JSON = json.dumps(DOCUMENT_METADATA_SCHEMA, indent=2)

METADATA_EXTRACTION_SYSTEM = """\
You are a generic metadata extractor for documents.
Infer high-level metadata fields from the document text.
Do not invent values. If a field cannot be confidently inferred, set it to null.
Return valid JSON matching the schema below.

SCHEMA:
{schema_json}"""

METADATA_EXTRACTION_USER = """\
Here is the document text (may be truncated):

<<<TEXT_START>>>
{document_text}
<<<TEXT_END>>>

Extract the metadata as JSON matching the schema. Use null for unknown fields."""


def build_metadata_extraction_messages(document_text: str) -> list[dict]:
    return [
        {
            "role": "system",
            "content": METADATA_EXTRACTION_SYSTEM.format(schema_json=DOCUMENT_METADATA_SCHEMA_JSON),
        },
        {
            "role": "user",
            "content": METADATA_EXTRACTION_USER.format(document_text=document_text),
        },
    ]
