"""
Headings with no body of their own carry forward instead of becoming chunks.

A chunk made only of headings matches broad queries on its wording and
answers none of them, so it should not exist; its text and the page it sits
on must still reach the index through the section that follows.
"""
from __future__ import annotations

from pdf_ingestion.chunker import chunk_elements
from pdf_ingestion.config import IngestionConfig


def _heading(text: str, level: int, page: int, path: str) -> dict:
    return {
        "text": text,
        "element_type": "heading",
        "page_number": page,
        "heading_level": level,
        "hierarchy": {"h1": "Guide", "section_path": path, "depth": level},
    }


def _paragraph(text: str, page: int, path: str) -> dict:
    return {
        "text": text,
        "element_type": "paragraph",
        "page_number": page,
        "heading_level": None,
        "hierarchy": {"h1": "Guide", "section_path": path, "depth": 2},
    }


def _table(page: int, path: str) -> dict:
    return {
        "text": "Name | Value\nalpha | one\nbeta | two",
        "element_type": "table",
        "page_number": page,
        "heading_level": None,
        "table": {"header": ["Name", "Value"], "rows": [["alpha", "one"], ["beta", "two"]]},
        "hierarchy": {"h1": "Guide", "section_path": path, "depth": 2},
    }


BODY = "This paragraph explains the procedure in enough words to stand alone as content."


def _chunks(elements):
    return chunk_elements(elements, doc_id="doc", document={"title": "Guide"}, config=IngestionConfig())


def _heading_only(chunk, headings: set[str]) -> bool:
    parts = [p.strip() for p in chunk["raw_text"].split("\n\n") if p.strip()]
    return all(part in headings for part in parts)


def test_consecutive_headings_join_the_following_section():
    elements = [
        _heading("Section Three Part Overview", 1, 7, "Section Three Part Overview"),
        _heading("Working With Accounts", 2, 7, "Section Three Part Overview > Working With Accounts"),
        _paragraph(BODY, 7, "Section Three Part Overview > Working With Accounts"),
    ]
    chunks = _chunks(elements)

    assert len(chunks) == 1
    assert "Section Three Part Overview" in chunks[0]["content"]
    assert BODY in chunks[0]["content"]
    # The deepest heading anchors the chunk, so its path stays specific.
    assert chunks[0]["stable_path"].endswith("Working With Accounts")
    assert chunks[0]["page_number"] == 7


def test_heading_repeated_on_each_page_does_not_become_its_own_chunk():
    running = "Mastering The Customer Review Call"
    elements = [
        _heading(running, 1, 10, running),
        _heading("Step One Preparing", 2, 10, f"{running} > Step One Preparing"),
        _paragraph(BODY, 10, f"{running} > Step One Preparing"),
        _heading(running, 1, 11, running),
        _heading("Step Two Following Up", 2, 11, f"{running} > Step Two Following Up"),
        _paragraph(BODY.replace("procedure", "follow up"), 11, f"{running} > Step Two Following Up"),
    ]
    chunks = _chunks(elements)
    headings = {e["text"] for e in elements if e["heading_level"]}

    assert not any(_heading_only(c, headings) for c in chunks)
    assert [c["page_number"] for c in chunks] == [10, 11]
    assert [c["content"].count(running) for c in chunks] == [1, 1]
    assert len({c["content"] for c in chunks}) == len(chunks)


def test_heading_with_its_own_body_is_unchanged():
    elements = [
        _heading("Overview Of Accounts", 1, 1, "Overview Of Accounts"),
        _paragraph(BODY, 1, "Overview Of Accounts"),
        _heading("Account Settings Detail", 2, 2, "Overview Of Accounts > Account Settings Detail"),
        _paragraph(BODY.replace("procedure", "settings"), 2, "Overview Of Accounts > Account Settings Detail"),
    ]
    chunks = _chunks(elements)

    assert len(chunks) == 2
    assert chunks[0]["content"].startswith("Overview Of Accounts")
    assert chunks[1]["content"].startswith("Account Settings Detail")
    assert [c["page_number"] for c in chunks] == [1, 2]


def test_carried_headings_span_pages_in_the_page_range():
    elements = [
        _heading("Chapter Nine Integration Notes", 1, 4, "Chapter Nine Integration Notes"),
        _heading("Configuring The Connector", 2, 5, "Chapter Nine Integration Notes > Configuring The Connector"),
        _paragraph(BODY, 5, "Chapter Nine Integration Notes > Configuring The Connector"),
    ]
    chunk = _chunks(elements)[0]

    assert chunk["structural_meta"]["page_start"] == 4
    assert chunk["structural_meta"]["page_end"] == 5


def test_table_structure_is_untouched_by_heading_carry():
    path = "Reference Tables Section > Supported Values List"
    elements = [
        _heading("Reference Tables Section", 1, 3, "Reference Tables Section"),
        _heading("Supported Values List", 2, 3, path),
        _table(3, path),
        _heading("Closing Notes Section", 1, 4, "Closing Notes Section"),
        _paragraph(BODY, 4, "Closing Notes Section"),
    ]
    chunks = _chunks(elements)
    table_chunks = [c for c in chunks if c["object_type"] != "section"]

    assert table_chunks, "table produced no chunks"
    assert all(c["page_number"] == 3 for c in table_chunks)
    assert any("alpha" in c["content"] for c in table_chunks)
    assert chunks[-1]["content"].startswith("Closing Notes Section")
