"""
Boundary safety for the text-window chunker.

Statistics over the real corpus can hide a rare mid-word cut, so the invariant
is asserted directly: every window must begin and end on a word boundary of
the source text.
"""
from __future__ import annotations

import re

from pdf_ingestion.chunker import _cut_at_boundary, _overlap_tail, chunk_elements
from pdf_ingestion.config import IngestionConfig


def _element(text: str) -> dict:
    return {
        "text": text,
        "element_type": "paragraph",
        "page_number": 1,
        "heading_level": None,
        "hierarchy": {"h1": "Doc", "section_path": "Doc", "depth": 1},
    }


def _words(text: str) -> set[str]:
    return {w for w in re.split(r"\s+", text) if w}


def test_cut_at_boundary_never_splits_a_word():
    text = "alpha beta gamma delta epsilon zeta"
    for budget in range(1, len(text) + 5):
        cut = _cut_at_boundary(text, budget)
        assert text.startswith(cut)
        assert _words(cut) <= _words(text), f"fragment at budget {budget}"


def test_cut_at_boundary_keeps_an_unbreakable_token_whole():
    url = "https://example.com/" + "segment" * 40
    text = f"See {url} for details."

    pieces, remaining = [], text
    while remaining:
        piece = _cut_at_boundary(remaining, 20)
        pieces.append(piece)
        remaining = remaining[len(piece) :]

    assert "".join(pieces) == text
    assert any(url in piece for piece in pieces), "oversized token was split"


def test_overlap_tail_starts_on_a_word():
    text = "The quick brown fox jumps over the lazy dog. Then it rests quietly."
    for budget in range(5, 60, 5):
        tail = _overlap_tail(text, budget)
        assert tail == "" or text.endswith(tail)
        assert _words(tail) <= _words(text)


def test_no_chunk_begins_or_ends_with_a_fragment():
    body = (
        "Configuration parameters govern retention behaviour across the platform. "
        "Administrators define thresholds that determine when records expire. "
        "Downstream consumers observe the resulting lifecycle transitions. "
    ) * 12

    config = IngestionConfig(chunk_size_tokens=48, chunk_overlap_tokens=12)
    chunks = chunk_elements([_element(body)], doc_id="t", config=config)

    assert len(chunks) > 3, "expected the body to split into several windows"

    vocabulary = _words(body)
    for chunk in chunks:
        for word in _words(chunk["content"]):
            assert word in vocabulary, f"fragment {word!r} produced by chunking"


def test_windows_overlap_so_context_is_not_lost():
    body = " ".join(f"sentence{i} carries distinct payload text." for i in range(120))
    config = IngestionConfig(chunk_size_tokens=48, chunk_overlap_tokens=16)
    chunks = chunk_elements([_element(body)], doc_id="t", config=config)

    overlaps = [
        bool(_words(a["content"]) & _words(b["content"]))
        for a, b in zip(chunks, chunks[1:])
    ]
    assert all(overlaps), "consecutive windows must share context"
