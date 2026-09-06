"""
Preflight checks.

Ingestion touches an LLM host and a database before it writes anything, and a
failure deep in the pipeline is expensive and hard to read. These checks
surface the same problems up front with an actionable message.
"""
from __future__ import annotations

import logging

from pdf_ingestion.config import (
    ENV_FILE,
    GeminiConfig,
    VectorDBConfig,
    gemini_config,
    vectordb_config,
)
from pdf_ingestion.db import (
    CHUNKS_TABLE,
    DOCUMENTS_TABLE,
    SOURCES_TABLE,
    connect,
    writable_columns,
)
from pdf_ingestion.embeddings import EXPECTED_DIMENSIONS, GeminiEmbedder

logger = logging.getLogger(__name__)

# Columns the chunk writer depends on. Missing ones are reported as warnings
# because build_insert skips them rather than failing.
EXPECTED_CHUNK_COLUMNS = {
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
    "metadata",
    "embedding",
}


class CheckResult:
    def __init__(self, name: str, ok: bool, detail: str):
        self.name = name
        self.ok = ok
        self.detail = detail

    def render(self) -> str:
        mark = "PASS" if self.ok else "FAIL"
        return f"[{mark}] {self.name}: {self.detail}"


def check_config(db: VectorDBConfig, llm: GeminiConfig) -> list[CheckResult]:
    """
    Report where settings came from before anything tries to use them.

    A missing .env is not an error, since real environment variables are a
    valid way to configure this, but it is the first thing to rule out when
    the checks below point at hosts you did not expect.
    """
    found = ENV_FILE.exists()
    key_state = "set" if llm.api_key else "MISSING"
    return [
        CheckResult(
            "configuration",
            bool(llm.api_key),
            f"{ENV_FILE} {'loaded' if found else 'not present, using environment and defaults'}"
            f" -> db {db.host}:{db.port}/{db.dbname} as {db.user}, "
            f"gemini key {key_state}, embed={llm.embedding_model}, chat={llm.chat_model}",
        )
    ]


def check_gemini(config: GeminiConfig) -> list[CheckResult]:
    results: list[CheckResult] = []
    if not config.api_key:
        results.append(
            CheckResult(
                "gemini reachable",
                False,
                "GEMINI_API_KEY is empty — set it in .env before ingesting or querying",
            )
        )
        return results

    try:
        dimensions = GeminiEmbedder(config).probe()
        results.append(
            CheckResult(
                "gemini reachable",
                True,
                f"{config.api_base} / {config.embedding_model}",
            )
        )
        results.append(
            CheckResult(
                "embedding model",
                True,
                config.embedding_model,
            )
        )
        results.append(
            CheckResult(
                "chat model",
                True,
                config.chat_model,
            )
        )
        results.append(
            CheckResult(
                "embedding dimensions",
                dimensions == EXPECTED_DIMENSIONS,
                f"{dimensions} (schema expects {EXPECTED_DIMENSIONS})",
            )
        )
    except Exception as exc:
        results.append(
            CheckResult(
                "gemini reachable",
                False,
                f"Gemini probe failed ({exc.__class__.__name__}: {exc})",
            )
        )

    return results


def check_database(config: VectorDBConfig) -> list[CheckResult]:
    results = []
    try:
        conn = connect(config)
    except Exception as exc:
        return [
            CheckResult(
                "database reachable",
                False,
                f"cannot connect to {config.host}:{config.port}/{config.dbname} ({exc})",
            )
        ]

    try:
        results.append(
            CheckResult(
                "database reachable",
                True,
                f"{config.host}:{config.port}/{config.dbname}",
            )
        )
        with conn.cursor() as cur:
            cur.execute("SELECT extname FROM pg_extension WHERE extname = 'vector';")
            results.append(
                CheckResult(
                    "pgvector extension",
                    cur.fetchone() is not None,
                    "installed" if cur.rowcount else "missing — CREATE EXTENSION vector;",
                )
            )

            for table in (SOURCES_TABLE, DOCUMENTS_TABLE, CHUNKS_TABLE):
                try:
                    columns = writable_columns(cur, table)
                    detail = f"{len(columns)} writable columns"
                    if table == CHUNKS_TABLE:
                        missing = sorted(EXPECTED_CHUNK_COLUMNS - columns)
                        if missing:
                            detail += f"; not writable: {', '.join(missing)}"
                    results.append(CheckResult(f"table {table}", True, detail))
                except Exception as exc:
                    results.append(CheckResult(f"table {table}", False, str(exc)))

            cur.execute(f"SELECT COUNT(*) FROM {CHUNKS_TABLE};")
            results.append(
                CheckResult("indexed chunks", True, f"{cur.fetchone()[0]} rows")
            )
    finally:
        conn.close()

    return results


def run_diagnostics(
    db_config: VectorDBConfig | None = None,
    llm_config: GeminiConfig | None = None,
) -> list[CheckResult]:
    db = db_config or vectordb_config
    llm = llm_config or gemini_config
    return check_config(db, llm) + check_gemini(llm) + check_database(db)
