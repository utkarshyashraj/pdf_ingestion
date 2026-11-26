"""
Offline quality gate.

Parses and chunks every PDF in data/ and asserts the conditions that make a
corpus answerable: real section structure, boundary-safe chunks, indexed
identifiers, and table coverage. Writes no database rows and needs no network.

    python dry_run_ingest.py
    python dry_run_ingest.py --dump   # also write knowledge_chunks_output.json
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import fitz

from pdf_ingestion.chunker import chunk_elements, estimate_tokens
from pdf_ingestion.config import ingestion_config, gemini_config
from pdf_ingestion.identifiers import extract_identifiers, flatten_identifiers
from pdf_ingestion.parser import parse_document, profile_font_sizes
from pdf_ingestion.push_to_vectordb import (
    DEFAULT_SOURCE,
    build_chunk_rows,
    document_keys,
    merge_document_metadata,
    parse_timestamp,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

PDF_DIR = Path("data")
OUTPUT_PATH = Path("knowledge_chunks_output.json")

# A document reduced to a single section has lost its structure, which is the
# failure the heading rewrite exists to prevent.
MIN_DISTINCT_SECTIONS = 2
MIN_HEADING_LEVELS = 2
MAX_MIDWORD_RATIO = 0.05
MIN_IDENTIFIER_COVERAGE = 0.95

# A title shorter than this is a brand line, not a document name.
MIN_TITLE_CHARS = 10

# Sampled chunks that must trace back to the page they cite.
MIN_PAGE_FIDELITY = 0.95

# A table header holding a reference number or error code is a data row taken
# for a header, and lends that identifier to every row beneath it. Tables
# continued across a page break must never have one. Some remain where the
# parser deliberately does not join a page break (columns misaligned beyond
# tolerance, text between, or a source table already damaged by within-page
# row wrapping); these ceilings, measured when continuation handling landed,
# stop that residue growing. Documents not listed must have none.
ID_SHAPED_HEADER_CEILING = {"26.5_UPDATE.pdf": 8, "26.6_UPDATE.pdf": 7}
HEADER_ONLY_ID_ROW_CEILING = {"26.5_UPDATE.pdf": 50, "26.6_UPDATE.pdf": 42}

# A continued-table record with no value in its key column (Reference, or the
# first named column) is a fragment of another record that the continuation
# logic failed to fold back. Two per update guide remain, both wrapped lines
# whose Category also wraps (26.6 p102 and p119; 26.5 p91 and p108).
EMPTY_KEY_RECORD_CEILING = {"26.5_UPDATE.pdf": 2, "26.6_UPDATE.pdf": 2}

# Only documents whose tables lose their header at a page break are continued;
# anywhere else a continued table means the logic fired where it should not.
CONTINUED_DOCUMENTS = {"26.5_UPDATE.pdf", "26.6_UPDATE.pdf"}

# A continuation's text may have been appended to a record a few pages back.
CONTINUATION_LOOKBACK_PAGES = 5

# Every column of rag_knowledge_chunks the ingest is responsible for filling.
# build_insert drops keys the table does not have, so a row builder that stops
# emitting a column fails silently at write time; this makes it fail here.
# created_at and tsv are absent on purpose: the database generates both.
CHUNK_ROW_FIELDS = (
    "id",
    "source_id",
    "document_id",
    "record_id",
    "content_type",
    "chunk_type",
    "content",
    "semantic_text",
    "raw_text",
    "page_number",
    "section",
    "timestamp",
    "metadata",
    "embedding",
)


def underscore_identifier_recall(pdf: Path, chunks: list[dict]) -> tuple[int, float]:
    """
    Share of underscore-style identifiers in the PDF that survive into chunks.

    PyMuPDF's table extractor silently drops glyphs drawn off the baseline,
    which turned S_ORG_EXT into "S ORG EXT". Names like that are precisely what
    users search for, so their survival is checked against the raw page text.
    """
    pattern = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+){1,}\b")

    doc = fitz.open(str(pdf))
    expected = set()
    for page in doc:
        expected.update(pattern.findall(page.get_text()))
    doc.close()

    if not expected:
        return 0, 1.0

    blob = "\n".join(c["content"] for c in chunks)
    found = sum(1 for name in expected if name in blob)
    return len(expected), found / len(expected)


def inherited_headers(elements: list[dict]) -> dict[int, tuple[list[str], int]]:
    """
    For each page holding a continued table: the header it carries and the page that header is printed on.

    A continued table has no header on its own page; the parser carries the
    previous page's header across the break, possibly through a chain of
    several pages, so the labels are printed where the chain began.
    """
    tables = [e for e in elements if e["element_type"] == "table"]
    printed_on: dict[int, int] = {}
    inherited: dict[int, tuple[list[str], int]] = {}
    for index, element in enumerate(tables):
        header = element["table"]["header"]
        continued_from = element["table"].get("continued_from_page")
        if not continued_from:
            printed_on[id(element)] = element["page_number"]
            continue
        # The element it continues: the latest earlier table with the same header.
        source = next(
            (
                t for t in reversed(tables[:index])
                if t["page_number"] <= continued_from and t["table"]["header"] == header
            ),
            None,
        )
        origin = printed_on.get(id(source), continued_from) if source else continued_from
        printed_on[id(element)] = origin
        inherited[element["page_number"]] = (header, origin)
    return inherited


def chunk_traces_to_page(
    chunk: dict,
    text_of,
    inherited: tuple[list[str], int] | None = None,
) -> bool | None:
    """
    Whether a chunk's distinctive words are printed where it says they are, or None if it cannot be judged.

    The chunk's first six long words must be found on its page or the pages
    either side (tables and sections straddle page breaks). One narrow
    allowance: in a continued table, a word of the header labels the parser
    carried across the break may instead be found on the page that header is
    printed on, because by design it is not printed on the continuation page.
    The allowance applies only to chunks whose columns are exactly that
    carried header, only to its label words, and only where those words
    really appear on the header's page; content words get no such allowance.

    ``text_of(page)`` returns a page's text, or "" outside the document.
    """
    page = chunk.get("page_number")
    if not page:
        return None
    words = [w.strip(".,:;()[]{}|\"'") for w in chunk["content"].split()]
    distinctive = [w for w in words if len(w) >= 6 and w.isalnum()][:6]
    if len(distinctive) < 2:
        return None

    haystack = "".join(text_of(number) for number in (page - 1, page, page + 1))

    label_words: set[str] = set()
    header_page_text = ""
    columns = (chunk.get("structural_meta") or {}).get("table_columns")
    if inherited and columns == inherited[0]:
        label_words = set(" ".join(inherited[0]).split())
        header_page_text = text_of(inherited[1])

    found = sum(
        1
        for word in distinctive
        if word in haystack or (word in label_words and word in header_page_text)
    )
    return found / len(distinctive) >= 0.8


def page_fidelity(
    pdf: Path,
    chunks: list[dict],
    sample: int = 120,
    elements: list[dict] | None = None,
) -> float:
    """
    Share of sampled chunks whose text really is on the page they cite.

    Chunk text is normalised and table rows are relabelled, so a verbatim
    comparison is impossible; instead the chunk's distinctive long words must
    appear in the recorded page's raw text. This is what catches a chunk
    attributed to the wrong page or carrying text the PDF never contained.
    ``elements`` lets continued tables' carried header labels be checked
    against the page the header is printed on (see chunk_traces_to_page).
    """
    if not chunks:
        return 1.0

    step = max(1, len(chunks) // sample)
    picked = chunks[::step][:sample]
    inherited = inherited_headers(elements) if elements else {}

    doc = fitz.open(str(pdf))
    page_text: dict[int, str] = {}

    def text_of(number: int) -> str:
        if not 1 <= number <= len(doc):
            return ""
        if number not in page_text:
            page_text[number] = doc[number - 1].get_text()
        return page_text[number]

    checked = passed = 0
    try:
        for chunk in picked:
            page = chunk.get("page_number")
            if not page or page > len(doc):
                continue
            verdict = chunk_traces_to_page(chunk, text_of, inherited.get(page))
            if verdict is None:
                continue
            checked += 1
            passed += verdict
    finally:
        doc.close()

    return passed / checked if checked else 1.0


def table_header_quality(elements: list[dict]) -> dict:
    """
    Tables whose header looks like data, and rows that inherit an identifier from it.

    A row's identifier that appears in its header but in none of its own cells
    came from the header, which is exactly the false match a mis-read header
    produces at query time.
    """
    id_headers = continued_id_headers = header_only_rows = continued = 0
    absorbed = empty_key_records = multi_reference_records = 0
    for element in elements:
        if element["element_type"] != "table":
            continue
        table = element["table"]
        continued += bool(table.get("continued_from_page"))
        absorbed += len(table.get("absorbed_fragments", []))
        if table.get("continued_from_page"):
            key = _key_column(table["header"])
            if key is not None:
                empty_key_records += sum(1 for row in table["rows"] if not row[key])
                if table["header"][key].replace(" ", "").lower() == "reference":
                    multi_reference_records += sum(
                        1 for row in table["rows"] if len(REFERENCE.findall(row[key])) > 1
                    )
        found = extract_identifiers(" ".join(table["header"]))
        if found.get("reference_number") or found.get("error_code"):
            id_headers += 1
            continued_id_headers += bool(table.get("continued_from_page"))
        header_ids = set(flatten_identifiers(found))
        if header_ids:
            header_only_rows += sum(
                1
                for row in table["rows"]
                if header_ids - set(flatten_identifiers(extract_identifiers(*row)))
            )
    return {
        "continued_tables": continued,
        "absorbed_fragments": absorbed,
        "id_shaped_headers": id_headers,
        "continued_id_shaped_headers": continued_id_headers,
        "header_only_id_rows": header_only_rows,
        "empty_key_records": empty_key_records,
        "multi_reference_records": multi_reference_records,
    }


REFERENCE = re.compile(r"\b\d{6,12}\b")


def _key_column(header: list[str]) -> int | None:
    """The column identifying a record: Reference where the table has one, else the first named column."""
    for index, label in enumerate(header):
        if label.replace(" ", "").lower() == "reference":
            return index
    return next((index for index, label in enumerate(header) if label), None)


def continuation_coverage(pdf: Path, elements: list[dict]) -> tuple[int, int]:
    """
    Words inside every continued table region, and how many the output lost.

    A region is a table parsed as a continuation, or the tail of a record that
    was appended to the previous page's table. Each word must survive in the
    text of a table on that page or the few before it.
    """
    tables = [e for e in elements if e["element_type"] == "table"]
    regions = []
    for element in tables:
        if element["table"].get("continued_from_page"):
            regions.append((element["page_number"], element["bbox"]))
        for fragment in element["table"].get("absorbed_fragments", []):
            regions.append((fragment["page_number"], fragment["bbox"]))

    doc = fitz.open(str(pdf))
    total = lost = 0
    try:
        for page_number, bbox in regions:
            tokens = set(
                " ".join(
                    t["text"]
                    for t in tables
                    if page_number - CONTINUATION_LOOKBACK_PAGES <= t["page_number"] <= page_number
                ).split()
            )
            for word in doc[page_number - 1].get_text("words"):
                cx, cy = (word[0] + word[2]) / 2, (word[1] + word[3]) / 2
                if bbox[0] <= cx <= bbox[2] and bbox[1] <= cy <= bbox[3]:
                    total += 1
                    lost += word[4] not in tokens
    finally:
        doc.close()
    return total, lost


def analyse(pdf: Path) -> tuple[dict, list[dict], list[dict], list[str]]:
    doc = fitz.open(str(pdf))
    profile = profile_font_sizes(doc)
    doc.close()

    parsed = parse_document(pdf)
    elements = parsed["elements"]
    source_id, document_id = document_keys(pdf, DEFAULT_SOURCE)
    chunks = chunk_elements(
        elements,
        doc_id=document_id,
        config=ingestion_config,
        document=parsed["document"],
    )

    # The dump shows the rows a real ingest would write, so what is reviewed
    # here is what lands in the table. Only the embedding is missing, since
    # this run never contacts the embedding host.
    doc_meta = merge_document_metadata(parsed["document"])
    rows = build_chunk_rows(
        chunks,
        source_id=source_id,
        document_id=document_id,
        doc_meta=doc_meta,
        file_path=pdf,
        embedding_model=gemini_config.embedding_model,
        doc_timestamp=parse_timestamp(doc_meta.get("effective_date")),
    )
    for row in rows:
        row["metadata"] = json.loads(row["metadata"])

    # A chunk that starts lowercase is not necessarily broken: API docs are
    # full of camelCase identifiers like sObject and allOrNone. A genuine
    # mid-word cut leaves a fragment that never occurs as a word of its own
    # anywhere in the document, so score against the document's vocabulary.
    vocabulary = {
        word.strip(".,:;()[]{}\"'").lower()
        for element in elements
        for word in element["text"].split()
    }
    vocabulary.discard("")

    def starts_with_fragment(text: str) -> bool:
        words = text.split()
        if not words:
            return False
        first = words[0].strip(".,:;()[]{}\"'").lower()
        return bool(first) and first.isalpha() and first not in vocabulary

    body = [c for c in chunks if c["ordinal"] > 0]
    fragments = [c for c in body if starts_with_fragment(c["content"])]
    midword_ratio = len(fragments) / max(len(body), 1)

    sections = {c["section"] for c in chunks if c["section"]}
    depths = {c["structural_meta"]["heading_depth"] for c in chunks}
    depths.discard(0)

    tables = sum(1 for c in chunks if c["object_type"] in ("table_row", "table"))
    with_ids = sum(1 for c in chunks if flatten_identifiers(c["identifiers"]))

    tokens = sorted(estimate_tokens(c["content"]) for c in chunks)
    id_total, id_recall = underscore_identifier_recall(pdf, chunks)

    document = parsed["document"]
    titled = sum(
        1 for c in chunks if c["structural_meta"].get("document_title")
    )
    boiler = sum(1 for c in chunks if c["structural_meta"].get("is_boilerplate"))
    linked = sum(
        1
        for c in chunks
        if c["structural_meta"].get("prev_ordinal") is not None
        or c["structural_meta"].get("next_ordinal") is not None
    )

    stats = {
        "title": document["title"],
        "cover_date": document.get("cover_date"),
        "titled_share": titled / max(len(chunks), 1),
        "boilerplate": boiler,
        "linked_share": linked / max(len(chunks), 1),
        "page_fidelity": page_fidelity(pdf, chunks, elements=elements),
        "file": pdf.name,
        "pages": len(fitz.open(str(pdf))),
        "elements": len(elements),
        "chunks": len(chunks),
        "heading_levels": len(profile["level_by_size"]),
        "distinct_sections": len(sections),
        "heading_depths_used": sorted(depths),
        "midword_ratio": midword_ratio,
        "table_objects": tables,
        "with_identifiers": with_ids,
        "median_tokens": tokens[len(tokens) // 2] if tokens else 0,
        "underscore_names": id_total,
        "identifier_recall": id_recall,
        **table_header_quality(elements),
    }
    stats["continuation_words"], stats["continuation_words_lost"] = continuation_coverage(
        pdf, elements
    )

    problems = []
    if len(sections) < MIN_DISTINCT_SECTIONS:
        problems.append(
            f"only {len(sections)} distinct section(s) - structure collapsed"
        )
    if len(depths) < MIN_HEADING_LEVELS:
        problems.append(f"headings used at only {len(depths)} level(s)")
    if midword_ratio > MAX_MIDWORD_RATIO:
        problems.append(f"{midword_ratio:.1%} of chunks start with a word fragment")
    if id_total and id_recall < MIN_IDENTIFIER_COVERAGE:
        problems.append(
            f"only {id_recall:.1%} of {id_total} underscore identifiers survived"
        )
    if titled != len(chunks):
        problems.append(f"{len(chunks) - titled} chunks carry no document title")
    if len(document["title"]) < MIN_TITLE_CHARS:
        problems.append(f"inferred title too thin: {document['title']!r}")
    if stats["page_fidelity"] < MIN_PAGE_FIDELITY:
        problems.append(
            f"only {stats['page_fidelity']:.1%} of sampled chunks trace to their page"
        )
    if not chunks:
        problems.append("no chunks produced")
    if stats["continued_id_shaped_headers"]:
        problems.append(
            f"{stats['continued_id_shaped_headers']} continued table(s) inherited a header that is a data row"
        )
    if stats["continuation_words_lost"]:
        problems.append(
            f"{stats['continuation_words_lost']} of {stats['continuation_words']} words "
            "in continued tables are missing from the output"
        )
    id_header_ceiling = ID_SHAPED_HEADER_CEILING.get(pdf.name, 0)
    if stats["id_shaped_headers"] > id_header_ceiling:
        problems.append(
            f"{stats['id_shaped_headers']} table headers hold identifiers (ceiling {id_header_ceiling})"
        )
    row_ceiling = HEADER_ONLY_ID_ROW_CEILING.get(pdf.name, 0)
    if stats["header_only_id_rows"] > row_ceiling:
        problems.append(
            f"{stats['header_only_id_rows']} rows inherit an identifier from their header (ceiling {row_ceiling})"
        )
    empty_key_ceiling = EMPTY_KEY_RECORD_CEILING.get(pdf.name, 0)
    if stats["empty_key_records"] > empty_key_ceiling:
        problems.append(
            f"{stats['empty_key_records']} continued-table records have an empty key column "
            f"(ceiling {empty_key_ceiling})"
        )
    if pdf.name not in CONTINUED_DOCUMENTS and (stats["continued_tables"] or stats["absorbed_fragments"]):
        problems.append(
            f"continuation logic fired ({stats['continued_tables']} tables, "
            f"{stats['absorbed_fragments']} tails) in a document that repeats its headers"
        )

    absent = sorted(
        field for field in CHUNK_ROW_FIELDS for row in rows if field not in row
    )
    if absent:
        problems.append(f"rows omit column(s): {', '.join(sorted(set(absent)))}")

    return stats, chunks, rows, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", action="store_true", help="Write the chunk JSON")
    args = parser.parse_args()

    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs in {PDF_DIR}/", file=sys.stderr)
        return 1

    all_stats, failures, dump = [], {}, {}

    for pdf in pdfs:
        stats, chunks, rows, problems = analyse(pdf)
        all_stats.append(stats)
        if problems:
            failures[pdf.name] = problems

        print(
            f"{stats['file'][:38]:38} "
            f"{stats['pages']:5}p  "
            f"{stats['chunks']:6} chunks  "
            f"{stats['heading_levels']} lvls  "
            f"{stats['distinct_sections']:5} sections  "
            f"{stats['midword_ratio']:6.1%} midword  "
            f"{stats['table_objects']:6} tables  "
            f"{stats['median_tokens']:4} tok  "
            f"id-recall {stats['identifier_recall']:6.1%}  "
            f"boiler {stats['boilerplate']:4}  "
            f"page-fidelity {stats['page_fidelity']:6.1%}"
        )
        print(f"{'':38} title: {stats['title']!r} date={stats['cover_date']!r}")
        print(
            f"{'':38} continued tables {stats['continued_tables']} (+{stats['absorbed_fragments']} tails), "
            f"id-shaped headers {stats['id_shaped_headers']}, "
            f"header-only-id rows {stats['header_only_id_rows']}, "
            f"empty-key records {stats['empty_key_records']}, "
            f"multi-reference records {stats['multi_reference_records']}, "
            f"continuation words lost {stats['continuation_words_lost']}/{stats['continuation_words']}"
        )

        if args.dump:
            dump[pdf.name] = rows

    total = sum(s["chunks"] for s in all_stats)
    pages = sum(s["pages"] for s in all_stats)
    print(f"\n{len(all_stats)} documents, {pages} pages, {total} knowledge objects")

    if args.dump:
        OUTPUT_PATH.write_text(json.dumps(dump, indent=2, default=str))
        print(f"Wrote {OUTPUT_PATH}")

    if failures:
        print("\nQuality gate failures:")
        for name, problems in failures.items():
            for problem in problems:
                print(f"  {name}: {problem}")
        return 1

    print("Quality gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
