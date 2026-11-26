from __future__ import annotations

import logging
import re

from pdf_ingestion.config import IngestionConfig, ingestion_config
from pdf_ingestion.identifiers import extract_identifiers, select_record_id
from pdf_ingestion.parser import is_boilerplate

logger = logging.getLogger(__name__)

# Object types recorded on each chunk, surfaced as content_type.
OBJECT_TYPE_TABLE_ROW = "table_row"
OBJECT_TYPE_TABLE = "table"
OBJECT_TYPE_SECTION = "section"
OBJECT_TYPE_PROSE_WINDOW = "prose_window"

CHUNK_TYPE_KNOWLEDGE_OBJECT = "knowledge_object"
CHUNK_TYPE_TEXT_WINDOW = "text_window"

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

_URL = re.compile(r"https?://|\bwww\.")
_NUMERIC = re.compile(r"\d")
# Punctuation density typical of code and payloads rather than prose.
_CODE_MARKER = re.compile(r"[{}\[\]]|</|/>|\b(?:GET|POST|PUT|PATCH|DELETE)\b|::|=>")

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


def _pages_for_span(
    page_map: list[tuple[int, int, int]], start: int, end: int
) -> tuple[int | None, int | None]:
    """
    Pages covered by a character span of a section's joined text.

    A section can run over many pages, so a window cut from the middle of one
    belongs to whichever pages its own text came from, not to wherever the
    section happened to start.
    """
    pages = [
        page
        for begin, finish, page in page_map
        if begin < end and finish > start
    ]
    return (min(pages), max(pages)) if pages else (None, None)


def _content_flags(text: str) -> dict:
    """
    Shape of a chunk's content, independent of what the document is about.

    These let a retriever or an answering prompt tell a code sample from a
    prose explanation without re-reading the body, and let a caller filter to
    the kind of evidence a question needs.
    """
    return {
        "has_url": bool(_URL.search(text)),
        "has_numeric": bool(_NUMERIC.search(text)),
        "has_code": bool(_CODE_MARKER.search(text)),
    }


def _build_chunk(
    *,
    text: str,
    element: dict,
    object_type: str,
    chunk_type: str,
    ordinal: int,
    doc_context: dict,
    extra_meta: dict | None = None,
    pages: tuple[int | None, int | None] | None = None,
) -> dict:
    hierarchy = element.get("hierarchy", {})
    heading_path = hierarchy.get("section_path") or ""
    doc_title = doc_context.get("title")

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
    content = _normalize(text)

    page_start, page_end = pages or (None, None)
    if page_start is None:
        page_start = page_end = element.get("page_number")

    structural_meta = {
        "title": doc_title,
        "document_title": doc_title,
        "cover_date": doc_context.get("cover_date"),
        "page_count": doc_context.get("page_count"),
        "section_path": stable_path,
        "section": section,
        "heading_chain": heading_chain,
        "heading_depth": hierarchy.get("depth", 0),
        "h1_header": hierarchy.get("h1"),
        "h2_header": hierarchy.get("h2"),
        "h3_header": hierarchy.get("h3"),
        "page_number": page_start,
        "page_start": page_start,
        "page_end": page_end,
        "has_table": object_type in (OBJECT_TYPE_TABLE, OBJECT_TYPE_TABLE_ROW),
        "has_figure": element.get("element_type") == "figure",
        # Judged on the chunk's own text, not the anchor element's: a section
        # is anchored by its heading, so an inherited flag would always be
        # false for the legal notices that end up inside one.
        "is_boilerplate": bool(element.get("is_boilerplate")) or is_boilerplate(content),
        "is_running_text": bool(element.get("is_running_text")),
        "identifier_kinds": sorted(k for k, v in identifiers.items() if v),
        "char_count": len(content),
        "word_count": len(content.split()),
        "token_estimate": estimate_tokens(content),
        **_content_flags(content),
    }
    if extra_meta:
        structural_meta.update(extra_meta)

    return {
        "ordinal": ordinal,
        "raw_text": text,
        "content": content,
        "object_type": object_type,
        "chunk_type": chunk_type,
        "stable_path": stable_path,
        "section": section,
        "page_number": page_start,
        "identifiers": identifiers,
        "record_id": select_record_id(identifiers),
        "structural_meta": structural_meta,
    }


def _chunk_table(
    element: dict, ordinal: int, doc_context: dict, max_tokens: int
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
                doc_context=doc_context,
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
                doc_context=doc_context,
                extra_meta={"table_columns": header, "table_row_count": len(rows)},
            )
        )

    return chunks


def _window_text(
    text: str,
    element: dict,
    ordinal: int,
    doc_context: dict,
    config: IngestionConfig,
    page_map: list[tuple[int, int, int]] | None = None,
) -> list[dict]:
    """Split oversized prose into boundary-safe overlapping windows."""
    chunks: list[dict] = []
    max_chars = config.chunk_size_tokens * 4

    remaining = text
    carry = ""
    consumed = 0

    while remaining:
        budget = max(max_chars - len(carry), 1)
        piece = _cut_at_boundary(remaining, budget)

        window = (carry + " " + piece).strip() if carry else piece.strip()
        pages = (
            _pages_for_span(page_map, consumed, consumed + len(piece))
            if page_map
            else None
        )

        consumed += len(piece)
        trimmed = remaining[len(piece) :]
        consumed += len(trimmed) - len(trimmed.lstrip())
        remaining = trimmed.lstrip()

        if window:
            chunks.append(
                _build_chunk(
                    text=window,
                    element=element,
                    object_type=OBJECT_TYPE_PROSE_WINDOW,
                    chunk_type=CHUNK_TYPE_TEXT_WINDOW,
                    ordinal=ordinal + len(chunks),
                    doc_context=doc_context,
                    pages=pages,
                )
            )

        carry = _overlap_tail(window, config.chunk_overlap_tokens) if remaining else ""

    return chunks


def _flush_section(
    buffer: list[dict],
    anchor: dict | None,
    ordinal: int,
    doc_context: dict,
    config: IngestionConfig,
) -> list[dict]:
    """
    Turn accumulated prose into a section object, or windows if oversized.

    A section that fits the budget stays whole, which keeps a heading with the
    text it introduces.
    """
    if not buffer:
        return []

    # Offsets of each source element inside the joined text, so a window can be
    # traced back to the page it actually came from.
    separator = "\n\n"
    page_map: list[tuple[int, int, int]] = []
    pieces: list[str] = []
    offset = 0
    for item in buffer:
        piece = item["text"]
        if not piece.strip():
            continue
        if pieces:
            offset += len(separator)
        pieces.append(piece)
        page_map.append((offset, offset + len(piece), item.get("page_number")))
        offset += len(piece)

    text = separator.join(pieces).strip()
    if not text:
        return []

    page_map = [entry for entry in page_map if entry[2] is not None]
    element = anchor or buffer[0]

    if estimate_tokens(text) <= config.chunk_size_tokens:
        return [
            _build_chunk(
                text=text,
                element=element,
                object_type=OBJECT_TYPE_SECTION,
                chunk_type=CHUNK_TYPE_KNOWLEDGE_OBJECT,
                ordinal=ordinal,
                doc_context=doc_context,
                pages=_pages_for_span(page_map, 0, len(text)) if page_map else None,
            )
        ]

    return _window_text(text, element, ordinal, doc_context, config, page_map)


def chunk_elements(
    elements: list[dict],
    doc_id: str | None = None,
    config: IngestionConfig | None = None,
    document: dict | None = None,
) -> list[dict]:
    """
    Convert parsed elements into knowledge objects.

    Structured content becomes one object per logical record; free-form prose
    is grouped by heading and falls back to overlapping windows only when a
    section exceeds the token budget.

    ``document`` carries the file-level profile from the parser. Without it the
    title falls back to the first top-level heading, which on a cover page is
    often just a brand line.
    """
    config = config or ingestion_config

    doc_context = dict(document or {})
    if not doc_context.get("title"):
        doc_context["title"] = next(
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
                _flush_section(buffer, anchor, len(chunks), doc_context, config)
            )
            buffer, anchor = [], None
            chunks.extend(
                _chunk_table(element, len(chunks), doc_context, config.chunk_size_tokens)
            )
            continue

        if element_type == "figure":
            continue

        if element.get("heading_level"):
            # Headings with no body between them (a section title, then its
            # first subsection; a title repeated at the top of the next page)
            # carry forward into the section that follows. Flushed alone they
            # make chunks of nothing but headings, which match broad queries
            # on their wording and answer none of them. Their text stays in
            # the following chunk, and the deepest heading anchors its path.
            if buffer and all(item.get("heading_level") for item in buffer):
                buffer.append(element)
                anchor = element
                continue
            chunks.extend(
                _flush_section(buffer, anchor, len(chunks), doc_context, config)
            )
            buffer, anchor = [element], element
            continue

        if anchor is None:
            anchor = element
        buffer.append(element)

    chunks.extend(_flush_section(buffer, anchor, len(chunks), doc_context, config))

    kept = [chunk for chunk in chunks if is_substantive(chunk["content"])]
    dropped = len(chunks) - len(kept)

    total = len(kept)
    for position, chunk in enumerate(kept):
        chunk["ordinal"] = position
        chunk["doc_id"] = doc_id
        # Position lets a caller widen a hit into its surroundings, which is
        # what makes a twelve-token table row answerable in isolation.
        chunk["structural_meta"].update(
            {
                "ordinal": position,
                "chunk_count": total,
                "prev_ordinal": position - 1 if position else None,
                "next_ordinal": position + 1 if position + 1 < total else None,
            }
        )

    logger.info(
        "Built %d knowledge objects (doc_id=%s, dropped %d insubstantial)",
        len(kept),
        doc_id,
        dropped,
    )
    return kept
