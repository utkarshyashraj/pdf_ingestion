"""
Validates the database layer against a local scratch PostgreSQL.

pgvector is unavailable here, so the scratch table omits the embedding column.
That is deliberate: it also proves schema introspection degrades to writing the
columns that exist instead of failing. The keyword, JSONB identifier, and
fusion halves of hybrid retrieval are exercised for real.

    createdb rag_validation_scratch
    python validate_sql.py
"""
from __future__ import annotations

import json
import sys

import psycopg2
import psycopg2.extras

from pdf_ingestion.db import build_insert, stable_id, writable_columns
from pdf_ingestion.retrieve import (
    BOILERPLATE_PENALTY,
    HYBRID_SQL,
    IDENTIFIER_BOOST,
)

DSN = "dbname=rag_validation_scratch"

SCRATCH_SCHEMA = """
DROP TABLE IF EXISTS scratch_chunks;
CREATE TABLE scratch_chunks (
    id            text PRIMARY KEY,
    source_id     text,
    document_id   text,
    record_id     text,
    content_type  text,
    chunk_type    text,
    content       text,
    semantic_text text,
    raw_text      text,
    page_number   int,
    section       text,
    metadata      jsonb DEFAULT '{}'::jsonb,
    created_at    timestamptz DEFAULT now(),
    tsv           tsvector GENERATED ALWAYS AS (
                      to_tsvector('english', coalesce(semantic_text, content, ''))
                  ) STORED
);
"""

# The retrieval query with the vector CTE removed, so the keyword ranking,
# identifier boost, and RRF fusion can be checked without pgvector.
KEYWORD_RRF_SQL = """
WITH keyword_hits AS (
    SELECT
        id,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('english', %(query_text)s)) DESC
        ) AS rank
    FROM scratch_chunks
    WHERE tsv @@ websearch_to_tsquery('english', %(query_text)s)
      {filter_clauses}
    LIMIT %(candidates)s
)
SELECT
    c.id,
    c.content,
    c.record_id,
    COALESCE(1.0 / (%(rrf_k)s + k.rank), 0.0) AS rrf_score,
    CASE
        WHEN %(has_identifiers)s AND c.metadata->'identifiers' ?| %(identifiers)s
        THEN %(identifier_boost)s ELSE 0.0
    END AS identifier_boost
FROM keyword_hits k
JOIN scratch_chunks c ON c.id = k.id
ORDER BY (COALESCE(1.0 / (%(rrf_k)s + k.rank), 0.0) + CASE
        WHEN %(has_identifiers)s AND c.metadata->'identifiers' ?| %(identifiers)s
        THEN %(identifier_boost)s ELSE 0.0
    END) DESC
LIMIT %(top_k)s;
"""

# pgvector is unavailable locally, so `vector` and `<=>` are stubbed with a
# deterministic stand-in. That is enough to execute the real retrieval query
# verbatim and check its fusion, boost, and penalty arithmetic; only the
# quality of vector ranking itself goes untested.
VECTOR_STUB_SCHEMA = """
DROP TABLE IF EXISTS scratch_hybrid;
DROP OPERATOR IF EXISTS <=> (text, text);
DROP FUNCTION IF EXISTS scratch_vec_distance(text, text);
DROP DOMAIN IF EXISTS vector;

CREATE DOMAIN vector AS text;

CREATE FUNCTION scratch_vec_distance(a text, b text) RETURNS float8
    AS $$ SELECT (abs(length(a) - length(b)))::float8 / 1000 $$
    LANGUAGE sql IMMUTABLE;

CREATE OPERATOR <=> (
    LEFTARG = text, RIGHTARG = text, FUNCTION = scratch_vec_distance
);

CREATE TABLE scratch_hybrid (
    id            text PRIMARY KEY,
    source_id     text,
    document_id   text,
    record_id     text,
    content_type  text,
    chunk_type    text,
    content       text,
    semantic_text text,
    raw_text      text,
    page_number   int,
    section       text,
    metadata      jsonb DEFAULT '{}'::jsonb,
    embedding     vector,
    created_at    timestamptz DEFAULT now(),
    tsv           tsvector GENERATED ALWAYS AS (
                      to_tsvector('english', coalesce(semantic_text, content, ''))
                  ) STORED
);
"""

HYBRID_ROWS = [
    {
        "id": "h-content",
        "content": "Workflow policies are configured in the Business Process Framework.",
        "metadata": {"identifiers": [], "is_boilerplate": False},
    },
    {
        "id": "h-boilerplate",
        "content": "Copyright © Oracle. Workflow policies. All rights reserved.",
        "metadata": {"identifiers": [], "is_boilerplate": True},
    },
]

ROWS = [
    {
        "record_id": "39147200",
        "content": "Reference: 39147200. The API GetObjStructure supports product constraint queries.",
        "identifiers": ["39147200"],
        "version_label": "26.6",
    },
    {
        "record_id": "38751347",
        "content": "Reference: 38751347. Mobile Web Client home page does not load and navigation fails.",
        "identifiers": ["38751347", "SBL-DAT-00569"],
        "version_label": "26.5",
    },
    {
        "record_id": None,
        "content": "Workflow configuration is described in the Business Process Framework guide.",
        "identifiers": [],
        "version_label": "26.6",
    },
]

failures: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {label}{f': {detail}' if detail else ''}")
    if not ok:
        failures.append(label)


def check_hybrid_ranking(conn) -> None:
    """Run the production retrieval query against the stubbed vector type."""
    with conn.cursor() as cur:
        cur.execute(VECTOR_STUB_SCHEMA)

        columns = writable_columns(cur, "scratch_hybrid")
        for row in HYBRID_ROWS:
            payload = {
                "id": row["id"],
                "content": row["content"],
                "semantic_text": row["content"],
                "raw_text": row["content"],
                "record_id": None,
                "content_type": "section",
                "chunk_type": "knowledge_object",
                "page_number": 1,
                "section": "Workflow",
                "metadata": json.dumps(row["metadata"]),
                "embedding": "[0.1, 0.2]",
            }
            sql, values = build_insert(
                "scratch_hybrid",
                payload,
                columns,
                casts={"embedding": "vector", "metadata": "jsonb"},
                update_on_conflict=True,
            )
            cur.execute(sql, values)

    sql = HYBRID_SQL.format(table="scratch_hybrid", filter_clauses="")
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as dcur:
        dcur.execute(
            sql,
            {
                "query_vector": "[0.1, 0.2]",
                "query_text": "workflow policies",
                "candidates": 50,
                "top_k": 5,
                "rrf_k": 60,
                "identifiers": [""],
                "has_identifiers": False,
                "identifier_boost": IDENTIFIER_BOOST,
                "boilerplate_penalty": BOILERPLATE_PENALTY,
            },
        )
        hits = dcur.fetchall()

    check("production hybrid query executes", len(hits) == 2, f"{len(hits)} rows")
    if len(hits) == 2:
        check(
            "boilerplate ranked below real content",
            hits[0]["id"] == "h-content" and hits[-1]["id"] == "h-boilerplate",
            f"{hits[0]['id']} then {hits[-1]['id']}",
        )
        check(
            "penalty subtracted from score",
            float(hits[-1]["boilerplate_penalty"]) == BOILERPLATE_PENALTY
            and float(hits[-1]["score"]) < float(hits[0]["score"]),
        )


def main() -> int:
    try:
        conn = psycopg2.connect(DSN)
    except psycopg2.Error as exc:
        print(f"Cannot reach scratch database: {exc}", file=sys.stderr)
        return 2

    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(SCRATCH_SCHEMA)

            available = writable_columns(cur, "scratch_chunks")
            check(
                "introspection skips generated columns",
                "tsv" not in available and "content" in available,
                f"{len(available)} writable",
            )

            # embedding is absent here; the insert must simply drop it.
            for index, row in enumerate(ROWS):
                payload = {
                    "id": stable_id("src", "doc", index),
                    "source_id": "src",
                    "document_id": "doc",
                    "record_id": row["record_id"],
                    "content_type": "table_row",
                    "chunk_type": "knowledge_object",
                    "content": row["content"],
                    "semantic_text": row["content"],
                    "raw_text": row["content"],
                    "page_number": index + 1,
                    "section": "Known Issues",
                    "metadata": json.dumps(
                        {
                            "identifiers": row["identifiers"],
                            "version_label": row["version_label"],
                            "file_name": "26.x_UPDATE.pdf",
                        }
                    ),
                    "embedding": "[0.1, 0.2]",
                }
                sql, values = build_insert(
                    "scratch_chunks",
                    payload,
                    available,
                    casts={"embedding": "vector", "metadata": "jsonb"},
                    update_on_conflict=True,
                )
                check(
                    f"insert row {index} omits missing embedding column",
                    "embedding" not in sql,
                ) if index == 0 else None
                cur.execute(sql, values)

            cur.execute("SELECT COUNT(*) FROM scratch_chunks;")
            check("rows written", cur.fetchone()[0] == 3)

            # Re-running the same ids must update rather than duplicate.
            for index, row in enumerate(ROWS):
                payload = {
                    "id": stable_id("src", "doc", index),
                    "content": row["content"] + " [revised]",
                    "semantic_text": row["content"] + " [revised]",
                    "metadata": json.dumps({"identifiers": row["identifiers"]}),
                }
                sql, values = build_insert(
                    "scratch_chunks",
                    payload,
                    available,
                    casts={"metadata": "jsonb"},
                    update_on_conflict=True,
                )
                cur.execute(sql, values)

            cur.execute("SELECT COUNT(*) FROM scratch_chunks;")
            check("re-ingest is idempotent", cur.fetchone()[0] == 3)

            cur.execute(
                "SELECT COUNT(*) FROM scratch_chunks WHERE content LIKE '%[revised]';"
            )
            check("re-ingest refreshes content", cur.fetchone()[0] == 3)

            cur.execute("SELECT COUNT(*) FROM scratch_chunks WHERE tsv IS NOT NULL;")
            check("generated tsvector populated", cur.fetchone()[0] == 3)

            base = {
                "candidates": 50,
                "top_k": 5,
                "rrf_k": 60,
                "identifier_boost": 1.0,
            }

            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as dcur:
                # Exact identifier lookup must win on the boost.
                dcur.execute(
                    KEYWORD_RRF_SQL.format(filter_clauses=""),
                    {
                        **base,
                        "query_text": "38751347",
                        "identifiers": ["38751347"],
                        "has_identifiers": True,
                    },
                )
                hits = dcur.fetchall()
                check(
                    "identifier query returns its record first",
                    bool(hits) and hits[0]["record_id"] == "38751347",
                    hits[0]["record_id"] if hits else "no rows",
                )
                check(
                    "identifier boost applied",
                    bool(hits) and float(hits[0]["identifier_boost"]) == 1.0,
                )

                # Conceptual query with no identifier present.
                dcur.execute(
                    KEYWORD_RRF_SQL.format(filter_clauses=""),
                    {
                        **base,
                        "query_text": "workflow configuration",
                        "identifiers": [""],
                        "has_identifiers": False,
                    },
                )
                hits = dcur.fetchall()
                check(
                    "conceptual query matches on keywords",
                    bool(hits) and "Workflow" in hits[0]["content"],
                    hits[0]["content"][:40] if hits else "no rows",
                )

                # Metadata filter, tolerating chunks that lack the field.
                dcur.execute(
                    KEYWORD_RRF_SQL.format(
                        filter_clauses=(
                            "AND (metadata->>%(key_0)s IS NULL "
                            "OR metadata->>%(key_0)s = %(filter_0)s)"
                        )
                    ),
                    {
                        **base,
                        "query_text": "Reference",
                        "identifiers": [""],
                        "has_identifiers": False,
                        "key_0": "version_label",
                        "filter_0": "26.6",
                    },
                )
                check("metadata filter executes", True, f"{dcur.rowcount} rows")

            check_hybrid_ranking(conn)

        print()
        if failures:
            print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
            return 1
        print("All database-layer checks passed.")
        print("Not covered locally: pgvector <=> ranking (needs the real host).")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
