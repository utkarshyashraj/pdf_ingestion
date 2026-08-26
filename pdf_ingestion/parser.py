from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

# A span must exceed body size by this ratio to count as a heading. Kept tight
# because subsection titles often sit only a point above body text, while bold
# body text stays at body size and is therefore excluded by size alone.
HEADING_SIZE_RATIO = 1.05

# Headings are short by nature; anything longer is a paragraph that merely
# happens to be typeset large.
MAX_HEADING_CHARS = 160

# Deep enough that prevalent mid-range heading sizes are not crowded out by
# rare cover-page sizes, which is what collapsed section structure in the
# larger reference guides.
MAX_HEADING_LEVELS = 6

# A size carrying less text than this across the sample is a rendering
# artefact rather than a heading level worth spending a slot on.
MIN_HEADING_SIZE_CHARS = 3

# A wrapped header fragment is short; longer single-cell rows are data.
HEADER_FRAGMENT_MAX_CHARS = 20

# Single-column "tables" are layout artefacts, not real tables.
MIN_TABLE_COLUMNS = 2

# A sparse grid is prose that column detection misread as a table.
MIN_TABLE_FILL_RATIO = 0.5

# Cover-page title bounds: long enough to be more than a brand line, short
# enough to exclude body paragraphs typeset large.
TITLE_MIN_CHARS = 20
TITLE_MAX_CHARS = 140

# Repetition thresholds for running header/footer detection.
RUNNING_TEXT_FRACTION = 0.25
RUNNING_TEXT_MIN_PAGES = 4

# A run of dot leaders before a page number is a contents entry.
_TOC_LEADER = re.compile(r"\.{4,}\s*\d+|\u2026{2,}\s*\d+")

BOILERPLATE_MARKERS = (
    "all rights reserved",
    "copyright ©",
    "© copyright",
    "trademarks of their respective",
    "registered trademark",
    "documentation accessibility",
    "oracle customer support",
    "no part of this publication may be reproduced",
)

_COVER_DATE = re.compile(
    r"(?:January|February|March|April|May|June|July|August|September|October"
    r"|November|December)\s+\d{4}|\b(?:19|20)\d{2}\b\s*$",
    re.IGNORECASE,
)

# Two detections covering this much of the same area are the same table.
TABLE_DUPLICATE_OVERLAP = 0.7


def _round_size(size: float) -> float:
    return round(size, 1)


def profile_font_sizes(doc: fitz.Document, sample_pages: int = 40) -> dict:
    """
    Build a document-wide font profile.

    Body size is the size carrying the most characters, which is far more
    stable than an absolute threshold. Heading levels are then assigned by
    descending rank of the distinct sizes above the body size.
    """
    volume: Counter[float] = Counter()
    page_count = min(len(doc), sample_pages)

    for page_index in range(page_count):
        for block in doc[page_index].get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "")
                    if text.strip():
                        volume[_round_size(span.get("size", 0.0))] += len(text.strip())

    if not volume:
        return {"body_size": 0.0, "level_by_size": {}}

    body_size = volume.most_common(1)[0][0]
    heading_sizes = sorted(
        (
            size
            for size, chars in volume.items()
            if size > body_size
            and size >= body_size * HEADING_SIZE_RATIO
            and chars >= MIN_HEADING_SIZE_CHARS
        ),
        reverse=True,
    )

    level_by_size = {
        size: index + 1
        for index, size in enumerate(heading_sizes[:MAX_HEADING_LEVELS])
    }

    logger.info(
        "Font profile: body=%.1fpt, heading levels=%s", body_size, level_by_size
    )
    return {"body_size": body_size, "level_by_size": level_by_size}


def _bbox_inside(inner: list[float], outer: list[float], tolerance: float = 2.0) -> bool:
    return (
        inner[0] >= outer[0] - tolerance
        and inner[1] >= outer[1] - tolerance
        and inner[2] <= outer[2] + tolerance
        and inner[3] <= outer[3] + tolerance
    )


def _collapse_split_columns(grid: list[list[str]]) -> list[list[str]]:
    """
    Merge adjacent columns that never hold competing values.

    These documents have no ruled lines, so column detection splits a single
    logical column into several phantom ones. Two adjacent columns that never
    both carry different non-empty values in the same row are one column.
    """
    if not grid:
        return grid

    width = len(grid[0])
    merged = [[row[0]] for row in grid]
    kept_source = 0

    for column in range(1, width):
        conflict = any(
            row[kept_source] and row[column] and row[kept_source] != row[column]
            for row in grid
        )
        if conflict:
            for index, row in enumerate(grid):
                merged[index].append(row[column])
            kept_source = column
        else:
            for index, row in enumerate(grid):
                if row[column] and not merged[index][-1]:
                    merged[index][-1] = row[column]

    return merged


def _is_header_continuation(header: list[str], row: list[str]) -> bool:
    """
    Decide whether a row is the tail of a header that wrapped onto two lines.

    Every populated cell must be short, and the row must either contribute a
    single fragment or repeat one of the header labels verbatim. That repeat
    is the artefact of a spanning header cell and never occurs in data.
    """
    filled = [cell for cell in row if cell]
    if not filled or any(len(cell) > HEADER_FRAGMENT_MAX_CHARS for cell in filled):
        return False

    if len(filled) == 1:
        return True

    return any(
        cell and cell == header[index] for index, cell in enumerate(row)
    )


def _normalize_table(raw_rows: list[list]) -> tuple[list[str], list[list[str]]]:
    """
    Turn a PyMuPDF table extraction into a clean header plus data rows.

    Merged cells arrive as None and column detection fragments, so empty
    columns are dropped, phantom splits collapsed, and a header that wrapped
    across physical rows is reassembled into one.
    """
    grid = [
        [(cell or "").strip().replace("\n", " ") for cell in row] for row in raw_rows
    ]
    grid = [row for row in grid if any(row)]
    if not grid:
        return [], []

    width = max(len(row) for row in grid)
    grid = [row + [""] * (width - len(row)) for row in grid]

    keep = [c for c in range(width) if any(row[c] for row in grid)]
    if not keep:
        return [], []
    grid = [[row[c] for c in keep] for row in grid]

    grid = _collapse_split_columns(grid)
    grid = [row for row in grid if any(row)]
    if not grid:
        return [], []

    header_parts = [grid[0]]
    body_start = 1
    for row in grid[1:]:
        if not _is_header_continuation(header_parts[0], row):
            break
        header_parts.append(row)
        body_start += 1

    header = []
    for column in range(len(grid[0])):
        pieces = []
        for part in header_parts:
            # A spanning cell repeats across its rows; joining it verbatim
            # would yield labels like "Required? Required?".
            if part[column] and part[column] not in pieces:
                pieces.append(part[column])
        header.append(" ".join(pieces).strip())

    data_rows = _merge_wrapped_rows([row for row in grid[body_start:] if any(row)])

    return header, data_rows


def _merge_wrapped_rows(rows: list[list[str]]) -> list[list[str]]:
    """
    Fold continuation rows back into the record they belong to.

    When a cell wraps, the overflow lands on its own row with the identifying
    columns left blank. Left as separate rows, a single record would be split
    into fragments that each retrieve without their key.
    """
    if not rows:
        return rows

    merged = [list(rows[0])]

    for row in rows[1:]:
        leads_with_key = bool(row[0].strip())
        if leads_with_key:
            merged.append(list(row))
            continue

        target = merged[-1]
        for column, cell in enumerate(row):
            if not cell:
                continue
            target[column] = f"{target[column]} {cell}".strip() if target[column] else cell

    return merged


def _table_is_usable(header: list[str], rows: list[list[str]]) -> bool:
    """Reject prose that column detection mistook for a table."""
    if len(header) < MIN_TABLE_COLUMNS or not rows:
        return False

    named = {name for name in header if name}
    if len(named) < MIN_TABLE_COLUMNS:
        return False

    cells = sum(len(row) for row in rows)
    filled = sum(1 for row in rows for cell in row if cell)
    return bool(cells) and filled / cells >= MIN_TABLE_FILL_RATIO


def _table_to_text(header: list[str], rows: list[list[str]]) -> str:
    lines = []
    if any(header):
        lines.append(" | ".join(header))
    for row in rows:
        lines.append(" | ".join(row))
    return "\n".join(lines)


def _bbox_overlap_ratio(a: list[float], b: list[float]) -> float:
    """Intersection area over the smaller of the two boxes."""
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    if right <= left or bottom <= top:
        return 0.0

    intersection = (right - left) * (bottom - top)
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    return intersection / min(area_a, area_b)


def _extract_cells(page: fitz.Page, table, words: list[tuple]) -> list[list[str]]:
    """
    Rebuild a table's cells from the page's word list.

    The built-in extractor loses glyphs drawn off the text baseline: schema
    names like S_ORG_EXT come back as "S ORG EXT" with the underscores dumped
    onto a trailing line. Those names are exactly what users search for, so
    cells are recomposed from words instead, assigning each word to the cell
    containing its centre. The page's words are gathered once by the caller;
    clipping per cell instead re-parses the page thousands of times per
    document and is far too slow on a large corpus.
    """
    fallback = table.extract()
    grid: list[list[str]] = []

    for index, row in enumerate(table.rows):
        extracted_row = fallback[index] if index < len(fallback) else []
        cells = []

        for position, bbox in enumerate(row.cells):
            text = ""
            if bbox:
                left, top, right, bottom = bbox
                inside = [
                    word
                    for word in words
                    if left <= (word[0] + word[2]) / 2 <= right
                    and top <= (word[1] + word[3]) / 2 <= bottom
                ]
                # Reading order: by line, then left to right within the line.
                inside.sort(key=lambda w: (w[5], w[6]))
                text = " ".join(word[4] for word in inside).strip()

            if not text and position < len(extracted_row):
                text = (extracted_row[position] or "").strip()
            cells.append(text)

        grid.append(cells)

    return grid or fallback


def _extract_tables(page: fitz.Page, page_number: int) -> list[dict]:
    elements = []
    accepted_bboxes: list[list[float]] = []

    try:
        found = page.find_tables()
    except Exception as exc:
        logger.debug("Table detection failed on page %d: %s", page_number, exc)
        return elements

    if not found.tables:
        return elements

    words = page.get_text("words")

    for table in found.tables:
        try:
            header, rows = _normalize_table(_extract_cells(page, table, words))
        except Exception as exc:
            logger.debug("Table extraction failed on page %d: %s", page_number, exc)
            continue

        if not _table_is_usable(header, rows):
            continue

        bbox = list(table.bbox)
        # The same region is often detected more than once at slightly
        # different bounds, which would index the rows twice.
        if any(
            _bbox_overlap_ratio(bbox, existing) >= TABLE_DUPLICATE_OVERLAP
            for existing in accepted_bboxes
        ):
            continue
        accepted_bboxes.append(bbox)

        table_text = _table_to_text(header, rows)
        elements.append(
            {
                "text": table_text,
                "element_type": "table",
                "page_number": page_number,
                "bbox": bbox,
                "heading_level": None,
                "table": {"header": header, "rows": rows},
                "is_boilerplate": is_boilerplate(table_text),
                "is_running_text": False,
            }
        )

    return elements


def _extract_text_blocks(
    page: fitz.Page,
    page_number: int,
    profile: dict,
    table_bboxes: list[list[float]],
    running_text: set[str],
) -> list[dict]:
    elements = []
    level_by_size = profile["level_by_size"]

    for block in page.get_text("dict")["blocks"]:
        bbox = list(block.get("bbox", []))

        if block.get("type") == 1:
            elements.append(
                {
                    "text": f"[Figure on page {page_number}]",
                    "element_type": "figure",
                    "page_number": page_number,
                    "bbox": bbox,
                    "heading_level": None,
                    "table": None,
                }
            )
            continue

        if block.get("type") != 0:
            continue

        # Text that a table already captured would otherwise be indexed twice.
        if any(_bbox_inside(bbox, table_bbox) for table_bbox in table_bboxes):
            continue

        lines = []
        dominant: Counter[float] = Counter()
        for line in block.get("lines", []):
            parts = []
            for span in line.get("spans", []):
                span_text = span.get("text", "")
                if span_text.strip():
                    parts.append(span_text)
                    dominant[_round_size(span.get("size", 0.0))] += len(
                        span_text.strip()
                    )
            joined = "".join(parts).strip()
            if joined:
                lines.append(joined)

        text = "\n".join(lines).strip()
        if not text or not dominant:
            continue

        block_size = dominant.most_common(1)[0][0]
        heading_level = level_by_size.get(block_size)

        if heading_level is not None and len(text) > MAX_HEADING_CHARS:
            heading_level = None

        boilerplate = is_boilerplate(text)
        running = text in running_text

        # A repeated header or a legal notice must not open a section, or the
        # whole document collapses underneath it.
        if heading_level is not None and (boilerplate or running):
            heading_level = None

        element_type = "heading" if heading_level else "paragraph"

        elements.append(
            {
                "text": normalize_heading(text) if heading_level else text,
                "element_type": element_type,
                "page_number": page_number,
                "bbox": bbox,
                "heading_level": heading_level,
                "table": None,
                "is_boilerplate": boilerplate,
                "is_running_text": running,
            }
        )

    return elements


def _attach_hierarchy(elements: list[dict]) -> None:
    """Walk the document in order, maintaining the active heading chain."""
    chain: dict[int, str] = {}

    for element in elements:
        level = element.get("heading_level")
        if level:
            chain[level] = element["text"]
            # A new heading invalidates everything nested beneath it.
            for deeper in [k for k in chain if k > level]:
                del chain[deeper]

        levels = sorted(chain)
        hierarchy = {
            f"h{level}": chain.get(level)
            for level in range(1, MAX_HEADING_LEVELS + 1)
        }
        hierarchy["section_path"] = " > ".join(chain[level] for level in levels)
        hierarchy["depth"] = levels[-1] if levels else 0
        element["hierarchy"] = hierarchy


def find_running_text(doc: fitz.Document, sample_pages: int = 60) -> set[str]:
    """
    Text that repeats across pages, i.e. running headers and footers.

    A brand line printed at the top of every page is typeset large and would
    otherwise be promoted to a top-level heading, swallowing the real section
    structure beneath it. Repetition identifies it without needing to know
    anything about the document, which page-position heuristics do not, since
    headers sit at different offsets in different templates.
    """
    page_count = min(len(doc), sample_pages)
    if page_count < RUNNING_TEXT_MIN_PAGES:
        return set()

    seen: Counter[str] = Counter()
    for page_index in range(page_count):
        on_page = set()
        for block in doc[page_index].get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                text = "".join(
                    span.get("text", "") for span in line.get("spans", [])
                ).strip()
                if text and len(text) <= MAX_HEADING_CHARS:
                    on_page.add(text)
        seen.update(on_page)

    threshold = max(RUNNING_TEXT_MIN_PAGES, int(page_count * RUNNING_TEXT_FRACTION))
    running = {text for text, count in seen.items() if count >= threshold}

    if running:
        logger.info(
            "Running header/footer text on %d+ of %d pages: %s",
            threshold,
            page_count,
            sorted(running)[:6],
        )
    return running


def normalize_heading(text: str) -> str:
    """
    Tidy a heading so it reads as a clean section label.

    Contents pages set the chapter number, title and page number as one block,
    which arrives as "1What's New in This Release\\n1". Left alone that string
    becomes the section label on every chunk beneath it and pollutes the
    embedded context, so the number is separated from the title and the
    trailing page reference dropped.
    """
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r"^(\d+(?:\.\d+)*)(?=[A-Z\u2018\u2019\"'])", r"\1 ", cleaned)

    # A bare number at the end is a contents page reference, but only when the
    # heading carries other words, so "Appendix 3" survives intact.
    trailing = re.match(r"^(.*[A-Za-z].*?)\s+\d{1,4}$", cleaned)
    if trailing:
        cleaned = trailing.group(1).strip()

    return cleaned


def is_boilerplate(text: str) -> bool:
    """
    Whether a block is legal notice or contents-listing rather than content.

    These blocks answer nothing but are typeset like real text, so they are
    flagged rather than deleted: retrieval can rank them last while a direct
    question about licensing can still reach them.
    """
    if _TOC_LEADER.search(text):
        return True

    lowered = text.lower()
    return any(marker in lowered for marker in BOILERPLATE_MARKERS)


def _cover_lines(page: fitz.Page) -> dict[float, list[tuple[float, str]]]:
    lines: dict[float, list[tuple[float, str]]] = {}
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line.get("spans", [])).strip()
            if not text or len(text) > TITLE_MAX_CHARS:
                continue
            size = _round_size(max(span["size"] for span in line["spans"]))
            lines.setdefault(size, []).append((round(line["bbox"][1], 1), text))
    return lines


def infer_document_title(doc: fitz.Document, file_path: Path) -> tuple[str, str | None]:
    """
    Infer a document's title and the date printed alongside it.

    The embedded /Title is preferred but is empty in most real PDFs, so the
    fallback reads the cover page: title lines are the largest type on it.
    Sizes are merged from largest down until the result is substantive, which
    is what stitches a brand line such as "Siebel" onto the actual title
    beneath it instead of stopping at the brand alone.
    """
    embedded = ((doc.metadata or {}).get("title") or "").strip()

    parts: list[str] = []
    if len(doc):
        lines = _cover_lines(doc[0])
        for size in sorted(lines, reverse=True):
            for _, text in sorted(lines[size]):
                if text not in parts:
                    parts.append(text)
            if len(" ".join(parts)) >= TITLE_MIN_CHARS:
                break

    cover = " ".join(parts)[:TITLE_MAX_CHARS].strip()

    # Cover pages usually print a publication date in the same type as the
    # title. It is real information, so it is lifted out rather than dropped.
    cover_date = None
    match = _COVER_DATE.search(cover)
    if match:
        cover_date = match.group(0).strip()
        cover = cover[: match.start()].strip(" -–—,")

    if len(embedded) >= TITLE_MIN_CHARS:
        title = embedded
    elif len(cover) >= TITLE_MIN_CHARS:
        title = cover
    else:
        title = embedded or cover or file_path.stem.replace("_", " ").replace("-", " ")

    return title.strip(), cover_date


def parse_document(file_path: str | Path) -> dict:
    """
    Parse a PDF into structured elements plus a document-level profile.

    The profile carries what only the whole file can tell us — inferred title,
    cover date, page count — which the chunker needs in order to give every
    knowledge object correct document context.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    doc = fitz.open(str(file_path))
    try:
        title, cover_date = infer_document_title(doc, file_path)
        document = {
            "title": title,
            "cover_date": cover_date,
            "page_count": len(doc),
            "file_name": file_path.name,
        }
    finally:
        doc.close()

    return {"elements": parse_pdf(file_path), "document": document}


def parse_pdf(file_path: str | Path) -> list[dict]:
    """
    Parse a PDF into structured elements.

    Heading levels come from a document-wide font profile rather than absolute
    point sizes, and tables are extracted as structured rows instead of being
    flattened into prose.

    Each element contains:
        text, element_type, page_number, bbox, heading_level, table, hierarchy
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    logger.info("Parsing PDF: %s", file_path)
    doc = fitz.open(str(file_path))

    try:
        profile = profile_font_sizes(doc)
        running_text = find_running_text(doc)
        elements: list[dict] = []

        for page_index in range(len(doc)):
            page = doc[page_index]
            page_number = page_index + 1

            table_elements = _extract_tables(page, page_number)
            table_bboxes = [element["bbox"] for element in table_elements]

            text_elements = _extract_text_blocks(
                page, page_number, profile, table_bboxes, running_text
            )

            page_elements = text_elements + table_elements
            page_elements.sort(key=lambda element: (element["bbox"][1], element["bbox"][0]))
            elements.extend(page_elements)

        _attach_hierarchy(elements)
    finally:
        doc.close()

    table_count = sum(1 for e in elements if e["element_type"] == "table")
    heading_count = sum(1 for e in elements if e["element_type"] == "heading")
    logger.info(
        "Parsed %d elements from %s (%d headings, %d tables)",
        len(elements),
        file_path.name,
        heading_count,
        table_count,
    )
    return elements
