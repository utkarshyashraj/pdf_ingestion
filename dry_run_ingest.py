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
from pdf_ingestion.identifiers import flatten_identifiers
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


def page_fidelity(pdf: Path, chunks: list[dict], sample: int = 120) -> float:
    """
    Share of sampled chunks whose text really is on the page they cite.

    Chunk text is normalised and table rows are relabelled, so a verbatim
    comparison is impossible; instead the chunk's distinctive long words must
    appear in the recorded page's raw text. This is what catches a chunk
    attributed to the wrong page or carrying text the PDF never contained.
    """
    if not chunks:
        return 1.0

    step = max(1, len(chunks) // sample)
    picked = chunks[::step][:sample]

    doc = fitz.open(str(pdf))
    page_text: dict[int, str] = {}
    checked = passed = 0

    try:
        for chunk in picked:
            page = chunk.get("page_number")
            if not page or page > len(doc):
                continue

            words = [w.strip(".,:;()[]{}|\"'") for w in chunk["content"].split()]
            distinctive = [w for w in words if len(w) >= 6 and w.isalnum()][:6]
            if len(distinctive) < 2:
                continue

            # Tables and sections can straddle a page break, so the preceding
            # and following pages count as the same location.
            haystack = ""
            for number in (page - 1, page, page + 1):
                if 1 <= number <= len(doc):
                    if number not in page_text:
                        page_text[number] = doc[number - 1].get_text()
                    haystack += page_text[number]

            found = sum(1 for word in distinctive if word in haystack)
            checked += 1
            if found / len(distinctive) >= 0.8:
                passed += 1
    finally:
        doc.close()

    return passed / checked if checked else 1.0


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
        "page_fidelity": page_fidelity(pdf, chunks),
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
    }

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
