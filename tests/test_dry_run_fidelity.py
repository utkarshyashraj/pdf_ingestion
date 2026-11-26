"""
The dry run's page-fidelity check, and its allowance for carried table headers.

A continued table carries the header labels printed where the table began,
possibly several pages back. Those label words are checked against that page;
nothing else is relaxed, and genuinely missing text still fails.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dry_run_ingest import chunk_traces_to_page, inherited_headers, page_fidelity  # noqa: E402
from pdf_ingestion.chunker import chunk_elements  # noqa: E402
from pdf_ingestion.parser import parse_document  # noqa: E402

HEADER = ["Product Name", "", "Reference", "Category", "Description", "Configuration Instructions"]

PAGES = {
    43: "Product Name Reference Category Description Configuration Instructions "
        "Siebel CRM Integration 38249096 REST When a Workflow Process is invoked",
    44: "Siebel CRM Deployment 39376294 Monthly Update Issues Addresses an issue",
    45: "Siebel CRM Integration 36453718 Event Pub/Sub Siebel CRM Event Publishing",
    46: "New Features in Siebel CRM 25.12",
}


def text_of(page: int) -> str:
    return PAGES.get(page, "")


def _row(content: str, page: int = 45, columns=HEADER) -> dict:
    return {"content": content, "page_number": page, "structural_meta": {"table_columns": columns}}


CONTINUATION_ROW = "Product Name: Siebel CRM Integration\nReference: 36453718\nCategory: Event Pub/Sub"


def test_carried_labels_are_found_on_the_page_the_header_is_printed_on():
    # "Product", "Reference", "Category" are not printed on pages 44-46.
    assert not chunk_traces_to_page(_row(CONTINUATION_ROW), text_of)
    assert chunk_traces_to_page(_row(CONTINUATION_ROW), text_of, inherited=(HEADER, 43))


def test_carried_labels_missing_from_the_header_page_still_fail():
    pages = {**PAGES, 43: "Siebel CRM Integration 38249096 REST"}
    assert not chunk_traces_to_page(
        _row(CONTINUATION_ROW), lambda n: pages.get(n, ""), inherited=(HEADER, 43)
    )


def test_genuinely_missing_content_still_fails_in_a_continued_table():
    # Labels resolve on page 43, but the record's own words are on no page.
    fabricated = "Product Name: Imaginary Subsystem\nReference: 99999999\nCategory: Nonexistent Category"
    assert not chunk_traces_to_page(_row(fabricated), text_of, inherited=(HEADER, 43))


def test_no_allowance_outside_a_continued_table():
    # A table that is not continued must have its labels on or near its own page.
    assert not chunk_traces_to_page(_row(CONTINUATION_ROW), text_of, inherited=None)


def test_no_allowance_for_a_different_header():
    other = ["Feature Name", "Description", "Documentation", "Repository Update Required?"]
    assert not chunk_traces_to_page(_row(CONTINUATION_ROW, columns=other), text_of, inherited=(HEADER, 43))


def test_ordinary_chunks_are_judged_as_before():
    assert chunk_traces_to_page(_row("Siebel CRM Deployment 39376294 Monthly Update Issues", page=44), text_of)
    assert chunk_traces_to_page(_row("one two", page=44), text_of) is None


def test_inherited_headers_follow_a_chain_back_to_the_printed_header():
    def table(page, continued_from=None, header=HEADER):
        t = {"header": header, "rows": []}
        if continued_from:
            t["continued_from_page"] = continued_from
        return {"element_type": "table", "page_number": page, "table": t}

    elements = [
        table(10),
        {"element_type": "paragraph", "page_number": 10, "text": "x"},
        table(11, continued_from=10),
        # Page 12 held only the tail of a record, appended to page 11's table.
        table(13, continued_from=12),
        table(20, header=["Feature Name", "Description"]),
    ]
    assert inherited_headers(elements) == {11: (HEADER, 10), 13: (HEADER, 10)}


# --- the reported case, on the real guide ------------------------------------------

PDF = ROOT / "data" / "26.6_UPDATE.pdf"


@pytest.fixture(scope="module")
def guide():
    if not PDF.exists():
        pytest.skip(f"{PDF.name} not available")
    parsed = parse_document(PDF)
    chunks = chunk_elements(parsed["elements"], document=parsed["document"])
    return parsed["elements"], chunks


def test_update_guide_meets_the_threshold_with_carried_labels_resolved(guide):
    # The sample is every n-th chunk, so which chunks it lands on (and the
    # raw score) moves whenever the chunk count does; the allowance must still
    # be what lifts the sampled continuation chunks, and the gate must pass.
    elements, chunks = guide
    assert page_fidelity(PDF, chunks) < page_fidelity(PDF, chunks, elements=elements)
    assert page_fidelity(PDF, chunks, elements=elements) >= 0.95


def test_every_resolved_sample_differed_only_by_carried_label_words(guide):
    import fitz

    elements, chunks = guide
    inherited = inherited_headers(elements)
    doc = fitz.open(str(PDF))
    text = lambda n: doc[n - 1].get_text() if 1 <= n <= len(doc) else ""  # noqa: E731

    step = max(1, len(chunks) // 120)
    resolved = 0
    for chunk in chunks[::step][:120]:
        before = chunk_traces_to_page(chunk, text)
        after = chunk_traces_to_page(chunk, text, inherited.get(chunk["page_number"]))
        assert not (before and not after), "the allowance must never turn a pass into a fail"
        if before is False and after:
            resolved += 1
            header, printed_on = inherited[chunk["page_number"]]
            labels = set(" ".join(header).split())
            words = [w.strip(".,:;()[]{}|\"'") for w in chunk["content"].split()]
            distinctive = [w for w in words if len(w) >= 6 and w.isalnum()][:6]
            nearby = "".join(text(n) for n in range(chunk["page_number"] - 1, chunk["page_number"] + 2))
            missing = [w for w in distinctive if w not in nearby]
            assert missing and all(w in labels and w in text(printed_on) for w in missing)
    assert resolved >= 1, "no sampled continuation chunk exercised the allowance"
