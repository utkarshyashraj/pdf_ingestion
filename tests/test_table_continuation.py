"""
Tables continued across a page break.

The update guides do not repeat a table's header after a page break, so the
second half used to take its first data row as the header. These cases run
against the real 26.6_UPDATE.pdf; the helper's rules are also checked on
synthetic inputs.
"""
from __future__ import annotations

import re
from pathlib import Path

import fitz
import pytest

from pdf_ingestion.chunker import chunk_elements
from pdf_ingestion.identifiers import extract_identifiers, flatten_identifiers
from pdf_ingestion.parser import (
    UNSET,
    _append_cells,
    _continuation_records,
    _fold_state,
    _header_looks_like_data,
    _is_table_continuation,
    _record_columns,
    parse_document,
)

DATA = Path(__file__).resolve().parent.parent / "data"
PDF = DATA / "26.6_UPDATE.pdf"
PDF_26_5 = DATA / "26.5_UPDATE.pdf"

PRODUCT_HEADER = ["Product Name", "Reference", "Category", "Description", "Configuration Instructions"]


@pytest.fixture(scope="module")
def parsed():
    if not PDF.exists():
        pytest.skip(f"{PDF.name} not available")
    return parse_document(PDF)


@pytest.fixture(scope="module")
def tables(parsed):
    return [e for e in parsed["elements"] if e["element_type"] == "table"]


@pytest.fixture(scope="module")
def chunks(parsed):
    return chunk_elements(parsed["elements"], document=parsed["document"])


def _tables_on(tables, page):
    return [t for t in tables if t["page_number"] == page]


def _product_table(tables, page):
    (table,) = [t for t in _tables_on(tables, page) if "Product Name" in t["table"]["header"]]
    return table


def _column(table, label):
    return table["table"]["header"].index(label)


def _named(header):
    return [label for label in header if label]


# --- A. page 36 -> 37: the reported case ---------------------------------------


def test_page_37_inherits_the_page_36_header(tables):
    page_36 = _product_table(tables, 36)
    page_37 = _product_table(tables, 37)

    assert _named(page_36["table"]["header"]) == PRODUCT_HEADER
    assert page_37["table"]["header"] == page_36["table"]["header"]
    assert page_37["table"]["continued_from_page"] == 36


def test_page_37_rows_carry_their_own_reference(chunks):
    rows = [c for c in chunks if c["page_number"] == 37 and c["object_type"] == "table_row"]
    assert rows

    for row in rows:
        assert _named(row["structural_meta"]["table_columns"]) == PRODUCT_HEADER
        reference = re.search(r"^Reference: (\S+)", row["raw_text"], re.MULTILINE).group(1)
        assert row["record_id"] == reference

    carrying = [r for r in rows if "38955753" in flatten_identifiers(r["identifiers"])]
    assert len(carrying) == 1
    (record,) = carrying
    assert record["record_id"] == "38955753"
    assert "equivalent to Segment from 25.11 onward" in record["raw_text"]


def test_39006748_is_its_own_record(chunks):
    rows = [c for c in chunks if c["page_number"] == 37 and c["object_type"] == "table_row"]
    (segmentation,) = [r for r in rows if r["record_id"] == "39006748"]

    assert "Category: Segmentation" in segmentation["raw_text"]
    assert "Steps to pass the column detail" in segmentation["raw_text"]
    assert "38955753" not in segmentation["raw_text"]


def test_no_page_37_row_gets_an_identifier_from_its_header(tables):
    page_37 = _product_table(tables, 37)
    header_ids = set(flatten_identifiers(extract_identifiers(" ".join(page_37["table"]["header"]))))
    assert header_ids == set()


# --- B. page 8 -> 9: a record split by the page break ---------------------------


def test_page_9_tail_is_appended_to_page_8s_last_record(tables):
    page_8 = _product_table(tables, 8)
    page_9 = _product_table(tables, 9)
    last = page_8["table"]["rows"][-1]

    assert page_9["table"]["continued_from_page"] == 8
    assert 9 in [f["page_number"] for f in page_8["table"]["absorbed_fragments"]]
    # The product name and description wrapped onto page 9.
    assert last[_column(page_8, "Product Name")] == "Siebel Apps - Customer Order Management"
    assert last[_column(page_8, "Reference")] == "39147200"
    assert "A new integration component" in last[_column(page_8, "Description")]


def test_page_9_has_no_keyless_record(tables):
    page_9 = _product_table(tables, 9)
    reference = _column(page_9, "Reference")

    assert page_9["table"]["rows"]
    assert all(row[reference] for row in page_9["table"]["rows"])
    assert not any("A new integration component" in " ".join(row) for row in page_9["table"]["rows"])


# --- C. pages 9 -> 10 -> 11: a chain --------------------------------------------


def test_header_carries_through_a_multi_page_chain(tables):
    header = _product_table(tables, 8)["table"]["header"]
    for page in (9, 10, 11):
        table = _product_table(tables, page)
        assert table["table"]["header"] == header
        assert table["table"]["continued_from_page"] == page - 1
        reference = _column(table, "Reference")
        assert all(re.fullmatch(r"\d{6,12}", row[reference]) for row in table["table"]["rows"])


# --- D. a header the PDF repeats is left alone ----------------------------------


def test_repeated_header_is_parsed_as_before(tables):
    (page_70,) = [t for t in _tables_on(tables, 70) if t["bbox"][1] < 100]

    assert _named(page_70["table"]["header"])[:5] == ["Name", "Column", "Text Length", "Type", "No Copy"]
    assert "continued_from_page" not in page_70["table"]
    assert all(row[0] != "Name" for row in page_70["table"]["rows"])


# --- E. text between the two tables keeps them apart -----------------------------


def test_tables_separated_by_headings_stay_separate(parsed, tables):
    headings_below = [
        e for e in parsed["elements"]
        if e["page_number"] == 37 and e["element_type"] != "table" and "Siebel CRM 25.12" in e["text"]
    ]
    assert headings_below, "fixture: page 37 has section headings below its table"

    first_on_38 = min(_tables_on(tables, 38), key=lambda t: t["bbox"][1])
    assert "continued_from_page" not in first_on_38["table"]
    assert first_on_38["table"]["header"] != _product_table(tables, 37)["table"]["header"]


# --- F. the continuation rules ---------------------------------------------------

HEADER = ["Product Name", "", "Reference", "Category", "Description"]
SPANS = [(36.0, 124.0), None, (124.0, 188.0), (188.0, 273.0), (273.0, 576.0)]


def _previous(**overrides):
    previous = {
        "bbox": [36.0, 522.0, 576.0, 716.0],
        "page_height": 792.0,
        "header": HEADER,
        "spans": SPANS,
        "text_after": False,
    }
    previous.update(overrides)
    return previous


def _candidate(**overrides):
    candidate = {
        "bbox": [36.0, 51.0, 576.0, 642.0],
        "page_height": 792.0,
        "is_first_on_page": True,
        "boundaries": [36.0, 42.0, 119.0, 124.0, 188.0, 273.0, 278.0, 576.0],
        "own_header": ["Siebel Apps - Marketing", "", "38955753", "Campaign Management", "Information"],
        "first_row": ["Siebel Apps - Marketing", "", "38955753", "Campaign Management", "Information"],
        "text_before": False,
    }
    candidate.update(overrides)
    return candidate


def test_aligned_with_no_text_between_is_a_continuation():
    assert _is_table_continuation(_previous(), _candidate())


@pytest.mark.parametrize(
    "previous, candidate",
    [
        (_previous(text_after=True), _candidate()),
        (_previous(), _candidate(text_before=True)),
    ],
    ids=["text-below-previous", "text-above-candidate"],
)
def test_text_between_is_not_a_continuation(previous, candidate):
    assert not _is_table_continuation(previous, candidate)


def test_misaligned_columns_are_not_a_continuation():
    shifted = _candidate(boundaries=[36.0, 42.0, 119.0, 131.0, 195.0, 280.0, 576.0])
    assert not _is_table_continuation(_previous(), shifted)

    narrower = _candidate(bbox=[50.0, 51.0, 576.0, 642.0])
    assert not _is_table_continuation(_previous(), narrower)


def test_repeated_header_is_not_a_continuation():
    exact = _candidate(own_header=HEADER, first_row=HEADER)
    assert not _is_table_continuation(_previous(), exact)

    # The repeat wraps differently from the original ("Product" for "Product Name").
    rewrapped = _candidate(first_row=["Product", "", "Reference", "Category", "Description"])
    assert not _is_table_continuation(_previous(), rewrapped)


def test_previous_ending_mid_page_is_not_a_continuation():
    assert not _is_table_continuation(_previous(bbox=[36.0, 200.0, 576.0, 400.0]), _candidate())


@pytest.mark.parametrize(
    "candidate",
    [_candidate(bbox=[36.0, 300.0, 576.0, 642.0]), _candidate(is_first_on_page=False)],
    ids=["starts-low", "not-first-table"],
)
def test_candidate_must_open_the_page(candidate):
    assert not _is_table_continuation(_previous(), candidate)


def test_a_header_that_is_itself_data_is_never_carried():
    data_header = ["Siebel CRM Deployment", "", "31589382", "Database Upgrade", "Fixes"]
    assert not _is_table_continuation(_previous(header=data_header), _candidate())


def test_nothing_to_continue_from():
    assert not _is_table_continuation(None, _candidate())


# --- G. a record whose product name wraps stays one record (26.6 p27, 26.5 p16) ----

SPLIT_CASES = [(PDF, 27), (PDF_26_5, 16)]


@pytest.fixture(scope="module")
def parsed_26_5():
    if not PDF_26_5.exists():
        pytest.skip(f"{PDF_26_5.name} not available")
    return parse_document(PDF_26_5)


def _continued_product_table(elements, page):
    (table,) = [
        e for e in elements
        if e["element_type"] == "table" and e["page_number"] == page
        and e["table"].get("continued_from_page") and "Reference" in e["table"]["header"]
    ]
    return table


@pytest.mark.parametrize("pdf, page", SPLIT_CASES, ids=["26.6-p27", "26.5-p16"])
def test_wrapped_product_lines_stay_in_their_record(parsed, parsed_26_5, pdf, page):
    elements = (parsed if pdf == PDF else parsed_26_5)["elements"]
    table = _continued_product_table(elements, page)
    header = table["table"]["header"]
    product, reference, description = (header.index(label) for label in ("Product Name", "Reference", "Description"))
    rows = table["table"]["rows"]

    (record,) = [row for row in rows if row[reference] == "38105978"]
    assert record[product] == "Siebel Apps - Clinical Trials Management System"
    assert "Enhances security and governance by restricting" in record[description]

    assert all(row[reference] for row in rows), "no record may lack its Reference"
    assert not [row for row in rows if row[product] in {"Clinical Trials", "Management", "System"}]


@pytest.mark.parametrize("pdf, page", SPLIT_CASES, ids=["26.6-p27", "26.5-p16"])
def test_wrapped_record_loses_no_words(parsed, parsed_26_5, pdf, page):
    """Every word printed in record 38105978's rows on the page is in that record."""
    elements = (parsed if pdf == PDF else parsed_26_5)["elements"]
    table = _continued_product_table(elements, page)
    reference = table["table"]["header"].index("Reference")
    rows = table["table"]["rows"]
    record = next(row for row in rows if row[reference] == "38105978")
    following = rows[rows.index(record) + 1][reference]

    words = fitz.open(str(pdf))[page - 1].get_text("words")
    top = next(w[1] for w in words if w[4] == "38105978")
    bottom = next(w[1] for w in words if w[4] == following)
    inside = [w[4] for w in words if top - 1 <= w[1] < bottom - 1]
    assert inside
    tokens = set(" ".join(record).split())
    assert [w for w in inside if w not in tokens] == []


# --- H. record-start columns ----------------------------------------------------

RECORD_HEADER = ["Product Name", "Reference", "Category", "Description", "Configuration Instructions"]


def _start(reference, config=""):
    return ["Siebel CRM Deployment", reference, "Database Upgrade", "Addresses an issue", config]


WRAP = ["Deployment", "", "", "where the upgrade failed", ""]
DESCRIPTION_ONLY = ["", "", "", "and continues here", ""]


def test_record_columns_for_an_ordinary_table():
    records = [_start(str(100000 + n)) for n in range(5)]
    rows = [_start(str(200000 + n)) for n in range(5)] + [DESCRIPTION_ONLY] * 5
    assert _record_columns(RECORD_HEADER, records, rows) == [0, 1, 2, 3]


def test_optional_configuration_column_is_not_a_record_column():
    # One source record happens to fill every column, Configuration included.
    records = [_start("39147200", config="Instructions for 39147200")]
    rows = [_start(str(300000 + n), config="Instructions" if n == 0 else "") for n in range(6)]
    rows += [DESCRIPTION_ONLY] * 10
    columns = _record_columns(RECORD_HEADER, records, rows)
    assert 4 not in columns
    assert 1 in columns


def test_wrapping_columns_do_not_make_reference_look_sparse():
    # Product and Description are filled on every wrapped line (12 rows); the
    # key columns only where a record starts (4 rows). The upper median of
    # [4, 4, 12, 12] is 12, which would drop Reference; the lower median keeps it.
    records = [_start("39147200")]
    rows = []
    for n in range(4):
        rows += [_start(str(400000 + n)), WRAP, WRAP]
    assert _record_columns(RECORD_HEADER, records, rows) == [0, 1, 2, 3]


# --- I. column alignment at the tolerance boundary --------------------------------

EDGES = [36.0, 124.0, 188.0, 273.0, 576.0]


@pytest.mark.parametrize("offset, accepted", [(2.9, True), (3.1, False)], ids=["2.9pt", "3.1pt"])
def test_column_boundary_tolerance(offset, accepted):
    candidate = _candidate(boundaries=[edge + offset for edge in EDGES])
    assert _is_table_continuation(_previous(), candidate) is accepted


# --- J. the data-row-header guard -------------------------------------------------


@pytest.mark.parametrize(
    "header",
    [["Max 1000000 rows", "Limit"], ["Name", "ISO-8601"], ["Encoding", "UTF-16"], ["Product Name", "Reference"]],
    ids=["number-in-label", "ISO-8601", "UTF-16", "plain-labels"],
)
def test_labels_are_not_mistaken_for_data(header):
    assert not _header_looks_like_data(header)


@pytest.mark.parametrize(
    "header",
    [["Siebel CRM", "38955753"], ["Siebel CRM", "38956301 38682388"], ["Error", "SBL-DAT-00144"]],
    ids=["reference", "two-references", "error-code"],
)
def test_record_values_are_recognised_as_data(header):
    assert _header_looks_like_data(header)


# --- K. folding wrapped rows: no line is lost, no record is swallowed -------------


def test_a_genuine_wrapped_line_is_appended_even_if_it_repeats_earlier_words():
    record = ["Siebel CRM", "Fixes the issue"]
    state = _fold_state(record, set())
    _append_cells(record, ["", "issue"], state, set())
    assert record[1] == "Fixes the issue issue"


def test_a_phantom_repeat_of_an_outer_cell_is_not_duplicated():
    # The outer cell reports the whole name on the first row (overlapping a
    # phantom sub-column), which then repeats it line by line.
    record = ["Siebel CRM Cloud Applications", "This fix improves"]
    state = _fold_state(record, {0})
    for line in (["Cloud", "pod restart"], ["Applications", "performance."]):
        _append_cells(record, line, state, set())
    assert record == ["Siebel CRM Cloud Applications", "This fix improves pod restart performance."]


def test_a_tail_starts_unset_and_appends():
    record = ["Siebel Apps - Customer", "39147200", "The API"]
    state = [UNSET] * 3
    _append_cells(record, ["Order Management", "", "supports queries"], state, set())
    assert record == ["Siebel Apps - Customer Order Management", "39147200", "The API supports queries"]


# Descriptions are full first lines of the column, as in the PDFs: long
# enough not to read as identifiers the way reference numbers do.
FOLD_ROWS = [
    ["Siebel Apps - Clinical", "38105978", "Site Management", "Enhances security and governance by"],
    ["Clinical Trials", "", "", "restricting Change SVT Version at Site"],
    ["Siebel CRM Deployment", "39376294", "Monthly Update Issues", "Addresses an issue with the Monthly Update"],
    ["Siebel CRM Deployment", "39334269", "Repository Utilities", "Addresses an issue in the LongDataTypeMigration"],
]


def test_sparse_rows_are_folded_into_the_record_above():
    # Reference was left out of the record columns, so the wrapped product
    # line "Clinical Trials" would otherwise open a record of its own.
    leading, _overlaps, records = _continuation_records([list(r) for r in FOLD_ROWS], [0, 3])
    assert leading == []
    assert [r[1] for r in records] == ["38105978", "39376294", "39334269"]
    assert records[0][0] == "Siebel Apps - Clinical Clinical Trials"
    assert records[0][3] == "Enhances security and governance by restricting Change SVT Version at Site"


def test_a_sparse_row_carrying_its_own_reference_is_never_folded():
    rows = [list(r) for r in FOLD_ROWS] + [["", "39999999", "", "Short note"], ["", "39888888", "", "Another"]]
    _leading, _overlaps, records = _continuation_records(rows, [3])
    references = [r[1] for r in records]
    assert "39999999" in references
    assert "39888888" in references
    assert all(len(re.findall(r"\d{8}", r[1])) <= 1 for r in records)
