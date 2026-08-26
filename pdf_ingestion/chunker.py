from __future__ import annotations

import logging
import re

from pdf_ingestion.config import IngestionConfig, ingestion_config
from pdf_ingestion.identifiers import extract_identifiers, select_record_id

logger = logging.getLogger(__name__)

# Object types recorded on each chunk, surfaced as content_type.
OBJECT_TYPE_TABLE_ROW = "table_row"
OBJECT_TYPE_TABLE = "table"
OBJECT_TYPE_SECTION = "section"
OBJECT_TYPE_PROSE_WINDOW = "prose_window"

CHUNK_TYPE_KNOWLEDGE_OBJECT = "knowledge_object"
CHUNK_TYPE_TEXT_WINDOW = "text_window"

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

# Lines this short inside a multi-line block are column-wrap debris, not words.
VERTICAL_FRAGMENT_MAX_CHARS = 2

# Below this much alphanumeric content a chunk cannot answer anything.
MIN_CONTENT_ALNUM_CHARS = 20


def estimate_tokens(text: str) -> int:
    """Rough token estimate at roughly four characters per token."""
    return max(1, len(text) // 4)


def _repair_vertical_wrapping(text: str) -> str:
    """
    Rejoin text that a narrow column broke apart character by character.

    Narrow table columns wrap mid-word, leaving runs of one- and two-character
    lines such as "Displa / y / Name". Those fragments are meaningless on their
    own and pollute both the embedding and the full-text index.
    """
    lines = text.split("\n")
    if len(lines) < 2:
        return text

    repaired: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            repaired.append("")
            continue

        joins_previous = (
            repaired
            and repaired[-1]
            and len(stripped) <= VERTICAL_FRAGMENT_MAX_CHARS
            and repaired[-1][-1].isalnum()
            and stripped[0].isalnum()
        )
        if joins_previous:
            repaired[-1] += stripped
        else:
            repaired.append(stripped)

    return "\n".join(repaired)


def _normalize(text: str) -> str:
    """Collapse whitespace and rejoin words broken across a line break."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = _repair_vertical_wrapping(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_substantive(text: str) -> bool:
    """
    Whether a chunk carries enough content to stand on its own.

    Stray header fragments and layout artefacts retrieve as noise and dilute
    ranking, so they are dropped rather than indexed.
    """
    return len(re.sub(r"[^A-Za-z0-9]", "", text)) >= MIN_CONTENT_ALNUM_CHARS


def _overlap_tail(text: str, overlap_tokens: int) -> str:
    """
    Take a trailing slice for the next window without splitting a word.

    Slicing on a raw character budget is what produced chunks beginning
    mid-word, so the cut is snapped forward to a sentence boundary where one
    exists and to a word boundary otherwise.
    """
    if overlap_tokens <= 0 or not text:
        return ""

    budget = overlap_tokens * 4
    if len(text) <= budget:
        return text

    tail = text[-budget:]

    sentences = _SENTENCE_END.split(tail)
    if len(sentences) > 1:
        candidate = " ".join(sentences[1:]).strip()
        if candidate:
            return candidate

    space = tail.find(" ")
    return tail[space + 1 :].strip() if space != -1 else ""


def _cut_at_boundary(text: str, budget: int) -> str:
    """
    Take the longest prefix of `text` that ends on a natural boundary.

    Sentence and line breaks are preferred, then word breaks. When the budget
    contains no boundary at all the prefix is extended past it rather than
    hard-sliced, so an unbreakable token such as a long URL survives whole
    instead of being shredded across two chunks.
    """
    if len(text) <= budget:
        return text

    piece = text[:budget]

    sentence = piece.rfind(". ")
    if sentence > budget // 2:
        return piece[: sentence + 2]

    newline = piece.rfind("\n")
    if newline > budget // 2:
        return piece[: newline + 1]

    space = piece.rfind(" ")
    if space > 0:
        return piece[: space + 1]

    overrun = re.search(r"\s", text[budget:])
    return text[: budget + overrun.start()] if overrun else text


def _row_to_text(header: list[str], row: list[str]) -> str:
    """Render a table row so it reads as a self-contained record."""
    parts = []
    for index, cell in enumerate(row):
        if not cell:
            continue
        label = header[index] if index < len(header) else ""
        parts.append(f"{label}: {cell}" if label else cell)
    return "\n".join(parts)


def _build_chunk(
    *,
    text: str,
    element: dict,
    object_type: str,
    chunk_type: str,
    ordinal: int,
    doc_title: str | None,
    extra_meta: dict | None = None,
) -> dict:
    hierarchy = element.get("hierarchy", {})
    heading_path = hierarchy.get("section_path") or ""

    # The document title is usually also the top heading; prepending it again
    # would repeat it in every path.
    parts = [part for part in (doc_title, heading_path) if part]
    if len(parts) == 2 and heading_path.startswith(doc_title):
        parts = [heading_path]
    stable_path = " > ".join(parts)

    heading_chain = [
        value
        for key, value in sorted(hierarchy.items())
        if key.startswith("h") and key[1:].isdigit() and value
    ]
    # The nearest enclosing heading describes the chunk far better than the
    # document-level one, so take the deepest available.
    section = heading_chain[-1] if heading_chain else None

    identifiers = extract_identifiers(text, heading_path)

    structural_meta = {
        "title": doc_title,
        "section_path": stable_path,
        "heading_chain": heading_chain,
        "heading_depth": hierarchy.get("depth", 0),
        "h1_header": hierarchy.get("h1"),
        "h2_header": hierarchy.get("h2"),
        "h3_header": hierarchy.get("h3"),
        "page_number": element.get("page_number"),
        "has_table": object_type in (OBJECT_TYPE_TABLE, OBJECT_TYPE_TABLE_ROW),
        "has_code": element.get("element_type") == "code",
        "has_figure": element.get("element_type") == "figure",
    }
    if extra_meta:
        structural_meta.update(extra_meta)

    return {
        "ordinal": ordinal,
        "raw_text": text,
        "content": _normalize(text),
        "object_type": object_type,
        "chunk_type": chunk_type,
        "stable_path": stable_path,
        "section": section,
        "page_number": element.get("page_number"),
        "identifiers": identifiers,
        "record_id": select_record_id(identifiers),
        "structural_meta": structural_meta,
    }


def _chunk_table(
    element: dict, ordinal: int, doc_title: str | None, max_tokens: int
) -> list[dict]:
    """
    Emit one knowledge object per row plus a summary of the whole table.

    Row-level objects keep a record's fields together so a lookup by its
    identifier returns the complete row rather than a fragment.
    """
    table = element.get("table") or {}
    header = table.get("header", [])
    rows = table.get("rows", [])
    chunks: list[dict] = []

    for position, row in enumerate(rows):
        text = _row_to_text(header, row)
        if not text.strip():
            continue
        chunks.append(
            _build_chunk(
                text=text,
                element=element,
                object_type=OBJECT_TYPE_TABLE_ROW,
                chunk_type=CHUNK_TYPE_KNOWLEDGE_OBJECT,
                ordinal=ordinal + len(chunks),
                doc_title=doc_title,
                extra_meta={"table_row_index": position, "table_columns": header},
            )
        )

    summary = element.get("text", "")
    if summary and estimate_tokens(summary) <= max_tokens:
        chunks.append(
            _build_chunk(
                text=summary,
                element=element,
                object_type=OBJECT_TYPE_TABLE,
                chunk_type=CHUNK_TYPE_KNOWLEDGE_OBJECT,
                ordinal=ordinal + len(chunks),
                doc_title=doc_title,
                extra_meta={"table_columns": header, "table_row_count": len(rows)},
            )
        )

    return chunks


def _window_text(
    text: str, element: dict, ordinal: int, doc_title: str | None, config: IngestionConfig
) -> list[dict]:
    """Split oversized prose into boundary-safe overlapping windows."""
    chunks: list[dict] = []
    max_chars = config.chunk_size_tokens * 4

    remaining = text
    carry = ""

    while remaining:
        budget = max(max_chars - len(carry), 1)
        piece = _cut_at_boundary(remaining, budget)

        window = (carry + " " + piece).strip() if carry else piece.strip()
        remaining = remaining[len(piece) :].lstrip()

        if window:
            chunks.append(
                _build_chunk(
                    text=window,
                    element=element,
                    object_type=OBJECT_TYPE_PROSE_WINDOW,
                    chunk_type=CHUNK_TYPE_TEXT_WINDOW,
                    ordinal=ordinal + len(chunks),
                    doc_title=doc_title,
                )
            )

        carry = _overlap_tail(window, config.chunk_overlap_tokens) if remaining else ""

    return chunks


def _flush_section(
    buffer: list[dict],
    anchor: dict | None,
    ordinal: int,
    doc_title: str | None,
    config: IngestionConfig,
) -> list[dict]:
    """
    Turn accumulated prose into a section object, or windows if oversized.

    A section that fits the budget stays whole, which keeps a heading with the
    text it introduces.
    """
    if not buffer:
        return []

    text = "\n\n".join(item["text"] for item in buffer if item["text"].strip()).strip()
    if not text:
        return []

    element = anchor or buffer[0]

    if estimate_tokens(text) <= config.chunk_size_tokens:
        return [
            _build_chunk(
                text=text,
                element=element,
                object_type=OBJECT_TYPE_SECTION,
                chunk_type=CHUNK_TYPE_KNOWLEDGE_OBJECT,
                ordinal=ordinal,
                doc_title=doc_title,
            )
        ]

    return _window_text(text, element, ordinal, doc_title, config)


def chunk_elements(
    elements: list[dict],
    doc_id: str | None = None,
    config: IngestionConfig | None = None,
) -> list[dict]:
    """
    Convert parsed elements into knowledge objects.

    Structured content becomes one object per logical record; free-form prose
    is grouped by heading and falls back to overlapping windows only when a
    section exceeds the token budget.
    """
    config = config or ingestion_config

    doc_title = next(
        (
            element["text"]
            for element in elements
            if element.get("heading_level") == 1
        ),
        None,
    )

    chunks: list[dict] = []
    buffer: list[dict] = []
    anchor: dict | None = None

    for element in elements:
        element_type = element.get("element_type")

        if element_type == "table":
            chunks.extend(
                _flush_section(buffer, anchor, len(chunks), doc_title, config)
            )
            buffer, anchor = [], None
            chunks.extend(
                _chunk_table(element, len(chunks), doc_title, config.chunk_size_tokens)
            )
            continue

        if element_type == "figure":
            continue

        if element.get("heading_level"):
            chunks.extend(
                _flush_section(buffer, anchor, len(chunks), doc_title, config)
            )
            buffer, anchor = [element], element
            continue

        if anchor is None:
            anchor = element
        buffer.append(element)

    chunks.extend(_flush_section(buffer, anchor, len(chunks), doc_title, config))

    kept = [chunk for chunk in chunks if is_substantive(chunk["content"])]
    dropped = len(chunks) - len(kept)

    for position, chunk in enumerate(kept):
        chunk["ordinal"] = position
        chunk["doc_id"] = doc_id

    logger.info(
        "Built %d knowledge objects (doc_id=%s, dropped %d insubstantial)",
        len(kept),
        doc_id,
        dropped,
    )
    return kept
