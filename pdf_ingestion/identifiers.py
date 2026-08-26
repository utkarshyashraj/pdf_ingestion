"""
Generic identifier extraction.

Patterns describe shapes of identifiers, not vocabulary from any particular
domain, so this works unchanged across corpora. Extracted values land in
``metadata.identifiers`` and drive exact-match retrieval, which is where pure
vector search is weakest.
"""
from __future__ import annotations

import re

# Ordered by how specific each shape is. The first kind to match supplies
# record_id, so structured codes win over bare numbers.
IDENTIFIER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("error_code", re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]{2,}){1,3}\b")),
    ("dotted_version", re.compile(r"\b\d+(?:\.\d+){1,3}\b")),
    ("reference_number", re.compile(r"\b\d{6,12}\b")),
    ("url", re.compile(r"https?://[^\s<>\"')]+")),
]

# Ranked for record_id selection.
RECORD_ID_PRIORITY = ("error_code", "reference_number", "dotted_version")

MAX_IDENTIFIERS = 40


def extract_identifiers(*texts: str) -> dict[str, list[str]]:
    """
    Pull identifier-shaped tokens out of one or more texts.

    Returns a mapping of kind to ordered, de-duplicated values.
    """
    found: dict[str, list[str]] = {}
    combined = "\n".join(text for text in texts if text)
    if not combined:
        return found

    for kind, pattern in IDENTIFIER_PATTERNS:
        seen: list[str] = []
        for match in pattern.findall(combined):
            value = match.strip().rstrip(".,;:")
            if value and value not in seen:
                seen.append(value)
            if len(seen) >= MAX_IDENTIFIERS:
                break
        if seen:
            found[kind] = seen

    return found


def flatten_identifiers(identifiers: dict[str, list[str]]) -> list[str]:
    """Flatten to a single list for indexing and containment queries."""
    flat: list[str] = []
    for values in identifiers.values():
        for value in values:
            if value not in flat:
                flat.append(value)
    return flat


def select_record_id(identifiers: dict[str, list[str]]) -> str | None:
    """Choose the single most identifying value, if the chunk has one."""
    for kind in RECORD_ID_PRIORITY:
        values = identifiers.get(kind)
        if values:
            return values[0]
    return None


def identifiers_in_query(query: str) -> list[str]:
    """
    Extract identifier tokens from a user query.

    A query mentioning an exact code should retrieve by that code rather than
    relying on embedding similarity, which does not reliably encode digits.
    """
    return flatten_identifiers(extract_identifiers(query))
