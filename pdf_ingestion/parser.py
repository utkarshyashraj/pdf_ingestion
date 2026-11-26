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

# A table cut by a page break is detected as two page-level tables. Documents
# that do not repeat the header row leave the second half headerless, so its
# first data row would otherwise become the header. Positions are fractions
# of page height; the tolerance is in points.
CONTINUATION_PREVIOUS_BOTTOM = 0.75
CONTINUATION_CANDIDATE_TOP = 0.20
CONTINUATION_ALIGN_TOLERANCE = 3.0

# Share of a table's records that must fill a column for it to mark where a
# record starts on the continuation page.
RECORD_COLUMN_SHARE = 0.8

# A header cell that is entirely a record value: one or more reference
# numbers, or an error code with at least three parts (SBL-DAT-00144).
_HEADER_REFERENCE_CELL = re.compile(r"\d{6,12}(?:\s+\d{6,12})*")

# Folding sparse rows needs enough records for "typical" to mean something.
SPARSE_FOLD_MIN_RECORDS = 3

# Values of an identifying column (a reference number, a short code) are at
# most this long; descriptions and names run longer or repeat.
IDENTIFYING_VALUE_MAX_CHARS = 24
_HEADER_ERROR_CODE_CELL = re.compile(r"[A-Z]{2,}(?:-[A-Z0-9]{2,}){2,3}")

# Running headers and footers sit in these bands and do not separate tables.
PAGE_HEADER_BAND = 0.08
PAGE_FOOTER_BAND = 0.90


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


def _collapse_split_columns(
    grid: list[list[str]],
) -> tuple[list[list[str]], list[list[int]]]:
    """
    Merge adjacent columns that never hold competing values.

    These documents have no ruled lines, so column detection splits a single
    logical column into several phantom ones. Two adjacent columns that never
    both carry different non-empty values in the same row are one column.

    Also returns, for each output column, the input columns it absorbed, so a
    caller can recover where on the page each logical column lies.
    """
    if not grid:
        return grid, []

    width = len(grid[0])
    merged = [[row[0]] for row in grid]
    groups = [[0]]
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
            groups.append([column])
        else:
            for index, row in enumerate(grid):
                if row[column] and not merged[index][-1]:
                    merged[index][-1] = row[column]
            groups[-1].append(column)

    return merged, groups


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
    header, rows, _columns = _normalize_table_columns(raw_rows)
    return header, rows


def _normalize_table_columns(
    raw_rows: list[list],
) -> tuple[list[str], list[list[str]], list[list[int]]]:
    """
    _normalize_table, also reporting the raw columns behind each output column.

    The raw column indices let a continuation on the next page be lined up
    with this table by position rather than by column count, which differs
    between pages as phantom splits come and go.
    """
    grid = [
        [(cell or "").strip().replace("\n", " ") for cell in row] for row in raw_rows
    ]
    grid = [row for row in grid if any(row)]
    if not grid:
        return [], [], []

    width = max(len(row) for row in grid)
    grid = [row + [""] * (width - len(row)) for row in grid]

    keep = [c for c in range(width) if any(row[c] for row in grid)]
    if not keep:
        return [], [], []
    grid = [[row[c] for c in keep] for row in grid]

    grid, groups = _collapse_split_columns(grid)
    columns = [[keep[c] for c in group] for group in groups]
    grid = [row for row in grid if any(row)]
    if not grid:
        return [], [], []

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

    return header, data_rows, columns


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


def _raw_column_extents(table) -> list[tuple[float, float] | None]:
    """Horizontal extent of each raw detected column, as the union of its cells."""
    extents: list[tuple[float, float] | None] = []
    for column in range(table.col_count):
        boxes = [
            row.cells[column]
            for row in table.rows
            if column < len(row.cells) and row.cells[column]
        ]
        extents.append(
            (min(box[0] for box in boxes), max(box[2] for box in boxes)) if boxes else None
        )
    return extents


def _raw_column_positions(table) -> list[tuple[float, float] | None]:
    """
    Where each raw column's cells typically sit, for placing its text.

    A cell spanning several columns is reported under the first of them, so
    the union of a column's cells can stretch across the whole table; the
    position most of its cells share does not.
    """
    positions: list[tuple[float, float] | None] = []
    for column in range(table.col_count):
        seen = Counter(
            (round(row.cells[column][0], 1), round(row.cells[column][2], 1))
            for row in table.rows
            if column < len(row.cells) and row.cells[column]
        )
        positions.append(seen.most_common(1)[0][0] if seen else None)
    return positions


def _outer_extents(
    extents: list[tuple[float, float] | None],
) -> list[tuple[float, float]]:
    """
    Raw column extents not nested inside another.

    Column detection reports full-width cells plus sub-columns inside them
    wherever text sits; the sub-columns depend on each page's text, but the
    outer cells tile the table the same way on every page.
    """
    present = sorted({extent for extent in extents if extent})
    return [
        extent
        for extent in present
        if not any(
            other != extent and other[0] - 0.5 <= extent[0] and extent[1] <= other[1] + 0.5
            for other in present
        )
    ]


def _column_spans(
    header: list[str],
    columns: list[list[int]],
    extents: list[tuple[float, float] | None],
    table_right: float,
) -> list[tuple[float, float] | None]:
    """
    Horizontal extent of each named header column, partitioning the table.

    Each named column starts at the outer cell holding the body of its
    content (its widest raw column, since slivers of neighbouring cells are
    often folded into a column) and runs to where the next named column
    starts. Unnamed columns are phantom splits and get no span.
    """
    outer = _outer_extents(extents)
    bodies: dict[int, tuple[float, float]] = {}
    lefts: dict[int, float] = {}
    for index, (label, group) in enumerate(zip(header, columns)):
        boxes = [extents[c] for c in group if c < len(extents) and extents[c]]
        if not label or not boxes:
            continue
        body = max(boxes, key=lambda box: box[1] - box[0])
        bodies[index] = body
        centre = (body[0] + body[1]) / 2
        holder = next((cell for cell in outer if cell[0] <= centre <= cell[1]), None)
        lefts[index] = holder[0] if holder else body[0]

    # Two named columns inside one outer cell cannot be told apart by it.
    if len(set(lefts.values())) != len(lefts):
        lefts = {index: body[0] for index, body in bodies.items()}

    ordered = sorted(lefts, key=lefts.get)
    spans: list[tuple[float, float] | None] = [None] * len(header)
    for position, index in enumerate(ordered):
        right = lefts[ordered[position + 1]] if position + 1 < len(ordered) else table_right
        spans[index] = (lefts[index], right)
    return spans


def _has_body_text(
    page: fitz.Page, top: float, bottom: float, running_text: set[str]
) -> bool:
    """
    Whether real content lies wholly between two heights on a page.

    Page header and footer bands, running text, and bare page numbers are not
    content: they sit on every page and do not separate one table from its
    continuation. A figure is content.
    """
    height = page.rect.height
    for block in page.get_text("dict")["blocks"]:
        y0, y1 = block["bbox"][1], block["bbox"][3]
        if y0 < top - 1 or y1 > bottom + 1:
            continue
        if y0 < PAGE_HEADER_BAND * height or y1 > PAGE_FOOTER_BAND * height:
            continue
        if block.get("type") == 1:
            return True
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            text = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
            if text and text not in running_text and not text.isdigit():
                return True
    return False


def _is_table_continuation(previous: dict | None, candidate: dict) -> bool:
    """
    Whether a table is the next-page half of the previous page's last table.

    ``previous`` describes the previous page's lowest accepted table: bbox,
    page_height, header, spans (per header column) and text_after.
    ``candidate`` describes a table on this page: bbox, page_height,
    is_first_on_page, boundaries (raw column edges), own_header (the header
    normal parsing would give it), first_row (its first physical row, in the
    previous header's columns) and text_before.

    Every condition must hold. A table that repeats the previous header is
    not treated as a continuation: normal parsing already reads it correctly.
    """
    if previous is None or not candidate["is_first_on_page"]:
        return False
    # A header holding a reference number or error code is itself a data row
    # taken for a header; carrying it would spread the error to the next page.
    if _header_looks_like_data(previous["header"]):
        return False
    if previous["bbox"][3] < CONTINUATION_PREVIOUS_BOTTOM * previous["page_height"]:
        return False
    if candidate["bbox"][1] > CONTINUATION_CANDIDATE_TOP * candidate["page_height"]:
        return False
    if previous["text_after"] or candidate["text_before"]:
        return False

    tolerance = CONTINUATION_ALIGN_TOLERANCE
    if (
        abs(previous["bbox"][0] - candidate["bbox"][0]) > tolerance
        or abs(previous["bbox"][2] - candidate["bbox"][2]) > tolerance
    ):
        return False

    # Unnamed columns are phantom splits that vary from page to page, so only
    # the named columns' edges must reappear.
    edges = sorted(
        {
            edge
            for label, span in zip(previous["header"], previous["spans"])
            if label and span
            for edge in span
        }
    )
    if not edges or not all(
        any(abs(edge - boundary) <= tolerance for boundary in candidate["boundaries"])
        for edge in edges
    ):
        return False

    def labels(header: list[str]) -> list[str]:
        return [label for label in header if label]

    if labels(candidate["own_header"]) == labels(previous["header"]):
        return False
    return not _repeats_header(candidate["first_row"], previous["header"])


def _header_looks_like_data(header: list[str]) -> bool:
    """
    Whether a header holds record values rather than labels.

    A cell counts only when the whole cell is a value: one or more reference
    numbers, or a multi-part error code such as SBL-DAT-00144. A label that
    merely contains a number ("Max 1000000 rows") or a short standard name
    ("ISO-8601", "UTF-16") is still a label.
    """
    return any(
        _HEADER_REFERENCE_CELL.fullmatch(cell.strip()) or _HEADER_ERROR_CODE_CELL.fullmatch(cell.strip())
        for cell in header
        if cell
    )


def _repeats_header(first_row: list[str], header: list[str]) -> bool:
    """
    Whether a table's first row is the previous header printed again.

    Header text wraps differently from page to page ("Limit Label" against
    "Limit Label Analytics"), so a repeat is recognised when every value in
    the row sits inside its column's label and most labels are matched.
    """
    named = [index for index, label in enumerate(header) if label]
    if not first_row or not named:
        return False
    matched = 0
    for index, cell in enumerate(first_row):
        if not cell:
            continue
        label = header[index] if index < len(header) else ""
        if not label or cell.lower() not in label.lower():
            return False
        matched += 1
    return matched * 2 > len(named)


def _carried_column(
    centre: float, header: list[str], spans: list[tuple[float, float] | None]
) -> int:
    """The carried header column a raw column belongs to, preferring named ones."""
    placed = [index for index, span in enumerate(spans) if span]
    named = [index for index in placed if header[index]] or placed
    containing = [index for index in named if spans[index][0] <= centre <= spans[index][1]]
    if containing:
        return max(containing, key=lambda index: spans[index][1] - spans[index][0])

    def distance(index: int) -> float:
        left, right = spans[index]
        return min(abs(centre - left), abs(centre - right))

    return min(named, key=distance)


def _map_to_carried_columns(
    raw_rows: list[list],
    positions: list[tuple[float, float] | None],
    header: list[str],
    spans: list[tuple[float, float] | None],
) -> tuple[list[list[str]], list[set[int]]]:
    """
    Re-express a continuation's raw cell grid in the carried header's columns.

    Raw columns are assigned by the centre of their typical cell, so phantom
    splits that differ between pages fold into the logical column they sit
    inside.

    Also returns, per row, the columns where two raw cells overlapped, one
    containing the other: an outer cell spanning several lines alongside a
    phantom sub-column holding one of those lines. Only there can a wrapped
    row below repeat text already in the record.
    """
    targets = [
        _carried_column((position[0] + position[1]) / 2, header, spans) if position else None
        for position in positions
    ]
    mapped: list[list[str]] = []
    spanned: list[set[int]] = []
    for raw_row in raw_rows:
        row = [""] * len(header)
        overlapped: set[int] = set()
        for position, cell in enumerate(raw_row):
            value = (cell or "").strip().replace("\n", " ")
            target = targets[position] if position < len(targets) else None
            if not value or target is None:
                continue
            current = row[target]
            # A phantom split often repeats its neighbour's text verbatim.
            if not current:
                row[target] = value
            elif current in value:
                row[target] = value
                overlapped.add(target)
            elif value in current:
                overlapped.add(target)
            else:
                row[target] = f"{current} {value}"
        if any(row):
            mapped.append(row)
            spanned.append(overlapped)
    return mapped, spanned


def _record_columns(
    header: list[str], records: list[list[str]], rows: list[list[str]]
) -> list[int]:
    """
    Named columns that mark the start of a record.

    A row that fills them all starts a record; one that does not is wrapped
    overflow. Candidates are the columns (nearly) every existing record
    fills, which needs no knowledge of which column is the key; "nearly"
    tolerates the odd record already damaged by within-page wrapping. With
    only a record or two to go on, an optional column (one filled in only
    some records) can pass that test, so a column the continuation fills far
    less often than the other candidates is dropped: it cannot mark every
    record.
    """
    named = [index for index, label in enumerate(header) if label]
    candidates = [
        index
        for index in named
        if records
        and sum(1 for record in records if index < len(record) and record[index])
        >= RECORD_COLUMN_SHARE * len(records)
    ]
    if len(candidates) > 1 and rows:
        counts = {index: sum(1 for row in rows if row[index]) for index in candidates}
        # The lower median: columns that wrap (a long description, a product
        # name over several lines) are filled on more rows than there are
        # records, and an upper median would land on one of them and make a
        # key column such as Reference look sparse.
        typical = sorted(counts.values())[(len(counts) - 1) // 2]
        candidates = [index for index in candidates if counts[index] * 2 >= typical]
    return candidates or named[:1]


def _find_words(text: str, phrase: str, start: int) -> int:
    """Position of ``phrase`` as whole words in ``text`` at or after ``start``, or -1."""
    match = re.compile(rf"(?<!\S){re.escape(phrase)}(?!\S)").search(text, start)
    return match.start() if match else -1


# Per-column folding state: UNSET until the column first holds text, NO_REPEATS
# when that text came from a single cell, or [start, end, cursor] spanning text
# that an outer multi-line cell reported whole.
UNSET = None
NO_REPEATS = False


def _fold_state(record: list[str], overlapped: set[int]) -> list:
    """Folding state for a record, given which of its first row's cells overlapped."""
    return [
        ([0, len(cell), 0] if column in overlapped else NO_REPEATS) if cell else UNSET
        for column, cell in enumerate(record)
    ]


def _append_cells(target: list[str], row: list[str], state: list, overlapped: set[int]) -> None:
    """
    Fold a wrapped row into the record above it, cell by cell.

    An outer cell spanning several lines is reported whole on its first row
    while a phantom sub-column repeats it line by line in the rows below.
    Only in a column whose text came from such an outer cell (seen as two
    overlapping raw cells) is a wrapped line dropped, and only when its words
    occur, in order, within that whole text. Every other line is appended,
    even one repeating earlier wording, so no line of the source is lost.
    """
    for column, cell in enumerate(row):
        if not cell:
            continue
        current = target[column]
        span = state[column]
        if span is UNSET:
            joined = f"{current} {cell}" if current else cell
            target[column] = joined
            start = len(joined) - len(cell)
            state[column] = [start, len(joined), start] if column in overlapped else NO_REPEATS
            continue
        if span is not NO_REPEATS:
            start, end, cursor = span
            found = _find_words(current, cell, max(cursor, start))
            if found >= 0 and found + len(cell) <= end:
                span[2] = found + len(cell)
                continue
        target[column] = f"{current} {cell}" if current else cell


def _fold_sparse_records(
    rows: list[list[str]], groups: list[list[int]], leading: list[int]
) -> list[list[int]]:
    """
    Fold "records" that are really wrapped lines into the record above.

    When the source table left a key column such as Reference out of the
    record columns, every wrapped line of a long product name ("Customer",
    "Order Management") starts a record of its own. Those rows fill far fewer
    cells than a real record and never fill a key column, meaning one that
    real record starts fill and these sparse rows essentially never do. A
    sparse row that does fill a key column, or an identifying column (short
    values, distinct in every real record, like a reference number), is a
    genuine record and is kept, however many such rows there are. Without a
    recognisable key column nothing is folded.

    ``groups`` hold row indices, each starting with the row that opened a
    record; ``leading`` (the tail of the previous page) may be extended.
    """
    if len(groups) < SPARSE_FOLD_MIN_RECORDS:
        return groups

    def filled(index: int) -> int:
        return sum(1 for cell in rows[index] if cell)

    counts = sorted(filled(group[0]) for group in groups)
    typical = counts[len(counts) // 2]
    dense = [rows[group[0]] for group in groups if filled(group[0]) >= typical - 1]
    sparse = [rows[group[0]] for group in groups if filled(group[0]) < typical - 1]
    if not sparse:
        return groups

    width = len(rows[0])
    keys = [
        column
        for column in range(width)
        if sum(1 for row in dense if row[column]) >= RECORD_COLUMN_SHARE * len(dense)
        and sum(1 for row in sparse if row[column]) <= (1 - RECORD_COLUMN_SHARE) * len(sparse)
    ]
    if not keys:
        return groups

    def identifying(column: int) -> bool:
        values = [row[column] for row in dense if row[column]]
        return (
            len(values) >= RECORD_COLUMN_SHARE * len(dense)
            and len(set(values)) == len(values)
            and sorted(len(value) for value in values)[len(values) // 2] <= IDENTIFYING_VALUE_MAX_CHARS
        )

    protected = set(keys) | {column for column in range(width) if identifying(column)}

    kept: list[list[int]] = []
    for group in groups:
        start = rows[group[0]]
        if filled(group[0]) < typical - 1 and not any(start[column] for column in protected):
            (kept[-1] if kept else leading).extend(group)
        else:
            kept.append(group)
    return kept


def _continuation_records(
    rows: list[list[str]],
    record_columns: list[int],
    overlaps: list[set[int]] | None = None,
) -> tuple[list[list[str]], list[set[int]], list[list[str]]]:
    """
    Split mapped continuation rows into leading fragments and whole records.

    Fragments before the first whole record are the tail of the previous
    page's last record, cut by the page break. Returns the fragments, their
    overlap evidence (see _map_to_carried_columns), and the records.
    """
    overlaps = overlaps if overlaps is not None else [set() for _ in rows]
    leading: list[int] = []
    groups: list[list[int]] = []
    for index, row in enumerate(rows):
        if all(row[column] for column in record_columns):
            groups.append([index])
        elif groups:
            groups[-1].append(index)
        else:
            leading.append(index)

    records: list[list[str]] = []
    for group in _fold_sparse_records(rows, groups, leading):
        record = list(rows[group[0]])
        state = _fold_state(record, overlaps[group[0]])
        for index in group[1:]:
            _append_cells(record, rows[index], state, overlaps[index])
        records.append(record)
    return [rows[index] for index in leading], [overlaps[index] for index in leading], records


def _table_element(page_number: int, bbox: list[float], header: list[str], rows: list[list[str]]) -> dict:
    table_text = _table_to_text(header, rows)
    return {
        "text": table_text,
        "element_type": "table",
        "page_number": page_number,
        "bbox": bbox,
        "heading_level": None,
        "table": {"header": header, "rows": rows},
        "is_boilerplate": is_boilerplate(table_text),
        "is_running_text": False,
    }


def _continue_table(
    page: fitz.Page,
    page_number: int,
    table,
    raw_rows: list[list],
    own_header: list[str],
    previous: dict,
    running_text: set[str],
) -> tuple[dict | None, dict] | None:
    """
    Parse ``table`` as the continuation of ``previous``, or return None.

    On success returns the new table element (None when the page held only
    the tail of the previous record) and a description of the table for the
    next page's continuation check. A tail is appended to the previous
    page's last record, which keeps the record on the page where it starts.
    """
    extents = _raw_column_extents(table)
    header, spans = previous["header"], previous["spans"]
    mapped, overlaps = _map_to_carried_columns(
        raw_rows, _raw_column_positions(table), header, spans
    )
    # Scanning the page for text is the costly check, so it only runs for a
    # table positioned to continue; otherwise the positional checks fail anyway.
    positioned = table.bbox[1] <= CONTINUATION_CANDIDATE_TOP * page.rect.height
    candidate = {
        "bbox": list(table.bbox),
        "page_height": page.rect.height,
        "is_first_on_page": True,
        "boundaries": sorted({edge for extent in extents if extent for edge in extent}),
        "own_header": own_header,
        "first_row": mapped[0] if mapped else [],
        "text_before": _has_body_text(page, 0, table.bbox[1], running_text) if positioned else True,
    }
    if not _is_table_continuation(previous, candidate):
        return None

    target = previous["element"]
    fragments, fragment_overlaps, records = _continuation_records(
        mapped, _record_columns(header, target["table"]["rows"], mapped), overlaps
    )
    if not fragments and not records:
        return None
    # Text is never mapped into the carried header's unnamed phantom columns,
    # so they would count as empty cells; usability is judged on named ones.
    named = [index for index, label in enumerate(header) if label]
    if records and not _table_is_usable(
        [header[index] for index in named], [[row[index] for index in named] for row in records]
    ):
        return None

    if fragments:
        last_record = target["table"]["rows"][-1]
        # The previous page's text is never a phantom repeat of this page's
        # cells, so every column starts unset: the tail's own first cell in
        # each column decides whether later lines can repeat it.
        state: list = [UNSET] * len(last_record)
        for fragment, overlapped in zip(fragments, fragment_overlaps):
            _append_cells(last_record, fragment, state, overlapped)
        target["text"] = _table_to_text(header, target["table"]["rows"])
        target["is_boilerplate"] = is_boilerplate(target["text"])
        target["table"].setdefault("absorbed_fragments", []).append(
            {"page_number": page_number, "bbox": list(table.bbox)}
        )

    element = None
    if records:
        element = _table_element(page_number, list(table.bbox), list(header), records)
        element["table"]["continued_from_page"] = previous["page_number"]

    described = {
        "element": element or target,
        "header": header,
        "spans": spans,
        "bbox": list(table.bbox),
        "page_height": page.rect.height,
        "page_number": page_number,
    }
    return element, described


def _extract_tables(
    page: fitz.Page,
    page_number: int,
    previous: dict | None = None,
    running_text: set[str] | None = None,
) -> tuple[list[dict], list[list[float]], dict | None]:
    """
    Extract a page's tables.

    ``previous`` describes the previous page's lowest table; when this page's
    first table continues it, the carried header is reused. Returns the table
    elements, every table region consumed (including one whose rows were all
    appended to the previous page), and a description of this page's lowest
    table for the next page.
    """
    elements: list[dict] = []
    consumed: list[list[float]] = []
    accepted_bboxes: list[list[float]] = []
    lowest: dict | None = None
    running_text = running_text or set()

    try:
        found = page.find_tables()
    except Exception as exc:
        logger.debug("Table detection failed on page %d: %s", page_number, exc)
        return elements, consumed, lowest

    if not found.tables:
        return elements, consumed, lowest

    words = page.get_text("words")
    tables = list(found.tables)
    first = min(range(len(tables)), key=lambda index: tables[index].bbox[1])
    continued_index = None

    def note_lowest(description: dict) -> None:
        nonlocal lowest
        if lowest is None or description["bbox"][3] > lowest["bbox"][3]:
            lowest = description

    # The candidate continuation is tried first so that a duplicate detection
    # of the same region cannot be accepted under a data-row header.
    if previous is not None:
        table = tables[first]
        try:
            raw_rows = _extract_cells(page, table, words)
            own_header, _rows, _columns = _normalize_table_columns(raw_rows)
            continued = _continue_table(
                page, page_number, table, raw_rows, own_header, previous, running_text
            )
        except Exception as exc:
            logger.debug("Continuation check failed on page %d: %s", page_number, exc)
            continued = None
        if continued is not None:
            element, described = continued
            continued_index = first
            accepted_bboxes.append(list(table.bbox))
            consumed.append(list(table.bbox))
            if element is not None:
                elements.append(element)
            note_lowest(described)

    for index, table in enumerate(tables):
        if index == continued_index:
            continue
        try:
            header, rows, columns = _normalize_table_columns(_extract_cells(page, table, words))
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
        consumed.append(bbox)

        element = _table_element(page_number, bbox, header, rows)
        elements.append(element)
        note_lowest(
            {
                "element": element,
                "header": header,
                "spans": _column_spans(header, columns, _raw_column_extents(table), bbox[2]),
                "bbox": bbox,
                "page_height": page.rect.height,
                "page_number": page_number,
            }
        )

    if lowest is not None:
        # Only a table ending low on the page can continue, so only then is
        # the page scanned for text beneath it.
        ends_low = lowest["bbox"][3] >= CONTINUATION_PREVIOUS_BOTTOM * page.rect.height
        lowest["text_after"] = (
            _has_body_text(page, lowest["bbox"][3], page.rect.height, running_text)
            if ends_low
            else True
        )
    return elements, consumed, lowest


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
        # The previous page's lowest table, carried so a table cut by the page
        # break keeps its header on the next page.
        previous_table: dict | None = None

        for page_index in range(len(doc)):
            page = doc[page_index]
            page_number = page_index + 1

            table_elements, table_bboxes, previous_table = _extract_tables(
                page, page_number, previous_table, running_text
            )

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
