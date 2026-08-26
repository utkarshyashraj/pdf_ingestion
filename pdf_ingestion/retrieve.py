from __future__ import annotations

import logging
from typing import Any

import psycopg2.extras

from pdf_ingestion.config import VectorDBConfig, vectordb_config
from pdf_ingestion.db import CHUNKS_TABLE, connect
from pdf_ingestion.embeddings import NomicEmbedder
from pdf_ingestion.identifiers import identifiers_in_query

logger = logging.getLogger(__name__)

# Standard Reciprocal Rank Fusion damping constant.
RRF_K = 60

# Applied to chunks whose indexed identifiers contain a token from the query.
# Large enough to outrank fused similarity, since an exact code match is a
# far stronger signal than semantic proximity.
IDENTIFIER_BOOST = 1.0

CANDIDATE_MULTIPLIER = 10
MIN_CANDIDATES = 50

HYBRID_SQL = """
WITH vector_hits AS (
    SELECT
        id,
        ROW_NUMBER() OVER (ORDER BY embedding <=> %(query_vector)s::vector) AS rank,
        embedding <=> %(query_vector)s::vector AS distance
    FROM {table}
    WHERE embedding IS NOT NULL
      {filter_clauses}
    ORDER BY embedding <=> %(query_vector)s::vector
    LIMIT %(candidates)s
),
keyword_hits AS (
    SELECT
        id,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('english', %(query_text)s)) DESC
        ) AS rank
    FROM {table}
    WHERE tsv @@ websearch_to_tsquery('english', %(query_text)s)
      {filter_clauses}
    LIMIT %(candidates)s
),
fused AS (
    SELECT
        COALESCE(v.id, k.id) AS id,
        COALESCE(1.0 / (%(rrf_k)s + v.rank), 0.0)
            + COALESCE(1.0 / (%(rrf_k)s + k.rank), 0.0) AS rrf_score,
        v.distance AS vector_distance,
        v.rank AS vector_rank,
        k.rank AS keyword_rank
    FROM vector_hits v
    FULL OUTER JOIN keyword_hits k ON v.id = k.id
)
SELECT
    c.id,
    c.content,
    c.semantic_text,
    c.raw_text,
    c.record_id,
    c.content_type,
    c.chunk_type,
    c.section,
    c.page_number,
    c.metadata,
    f.rrf_score,
    f.vector_distance,
    f.vector_rank,
    f.keyword_rank,
    CASE
        WHEN %(has_identifiers)s
             AND c.metadata->'identifiers' ?| %(identifiers)s
        THEN %(identifier_boost)s
        ELSE 0.0
    END AS identifier_boost
FROM fused f
JOIN {table} c ON c.id = f.id
ORDER BY (f.rrf_score + CASE
        WHEN %(has_identifiers)s
             AND c.metadata->'identifiers' ?| %(identifiers)s
        THEN %(identifier_boost)s
        ELSE 0.0
    END) DESC
LIMIT %(top_k)s;
"""


class KnowledgeRetriever:
    """
    Hybrid retriever over pgvector and the generated tsvector column.

    Vector search alone misses exact tokens such as reference numbers and
    error codes, so results are fused with full-text ranking and chunks whose
    indexed identifiers match the query are promoted.
    """

    def __init__(
        self,
        db_config: VectorDBConfig | None = None,
        embedder: NomicEmbedder | None = None,
    ):
        self.db_config = db_config or vectordb_config
        self.embedder = embedder or NomicEmbedder()

    def list_documents(self) -> list[dict]:
        """
        Enumerate the indexed documents.

        The agent needs this to offer real choices when a question spans more
        than one document, rather than inventing a filter value that matches
        nothing.
        """
        sql = f"""
        SELECT
            metadata->>'file_name'      AS file_name,
            MAX(metadata->>'document_type')  AS document_type,
            MAX(metadata->>'topic_summary')  AS topic_summary,
            MAX(metadata->>'version_label')  AS version_label,
            COUNT(*)                     AS chunk_count
        FROM {CHUNKS_TABLE}
        WHERE metadata->>'file_name' IS NOT NULL
        GROUP BY metadata->>'file_name'
        ORDER BY chunk_count DESC;
        """

        conn = connect(self.db_config)
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql)
                return [dict(row) for row in cur.fetchall()]
        finally:
            conn.close()

    def _build_filters(self, filters: dict[str, Any] | None) -> tuple[str, dict]:
        """
        Translate metadata filters into JSONB predicates.

        A chunk missing the field is kept rather than dropped, so partial
        metadata never hides otherwise relevant content.
        """
        if not filters:
            return "", {}

        clauses = []
        params: dict[str, Any] = {}

        for index, (key, value) in enumerate(filters.items()):
            if value is None:
                continue
            name = f"filter_{index}"
            clauses.append(
                f"AND (metadata->>%(key_{index})s IS NULL "
                f"OR metadata->>%(key_{index})s = %({name})s)"
            )
            params[f"key_{index}"] = key
            params[name] = str(value)

        return "\n      ".join(clauses), params

    def retrieve(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> list[dict]:
        """Return the top matching knowledge objects for a query."""
        query_vector = self.embedder.embed_query(query)
        identifiers = identifiers_in_query(query)

        filter_sql, filter_params = self._build_filters(filters)
        candidates = max(MIN_CANDIDATES, top_k * CANDIDATE_MULTIPLIER)

        sql = HYBRID_SQL.format(table=CHUNKS_TABLE, filter_clauses=filter_sql)
        params = {
            "query_vector": str(query_vector),
            "query_text": query,
            "candidates": candidates,
            "top_k": top_k,
            "rrf_k": RRF_K,
            "identifiers": identifiers or [""],
            "has_identifiers": bool(identifiers),
            "identifier_boost": IDENTIFIER_BOOST,
            **filter_params,
        }

        conn = connect(self.db_config)
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        finally:
            conn.close()

        results = []
        for row in rows:
            metadata = row["metadata"] or {}
            results.append(
                {
                    "id": str(row["id"]),
                    "content": row["content"],
                    "chunk_text": row["content"],
                    "semantic_text": row["semantic_text"],
                    "raw_text": row["raw_text"],
                    "record_id": row["record_id"],
                    "content_type": row["content_type"],
                    "chunk_type": row["chunk_type"],
                    "section": row["section"],
                    "page_number": row["page_number"],
                    "metadata": metadata,
                    "metadata_json": metadata,
                    "score": float(row["rrf_score"] or 0.0)
                    + float(row["identifier_boost"] or 0.0),
                    "vector_distance": row["vector_distance"],
                    "vector_rank": row["vector_rank"],
                    "keyword_rank": row["keyword_rank"],
                    "identifier_match": bool(row["identifier_boost"]),
                }
            )

        logger.info(
            "Retrieved %d objects (top_k=%d, identifiers=%s)",
            len(results),
            top_k,
            identifiers or "none",
        )
        return results
