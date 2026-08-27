"""
Preflight checks.

Ingestion touches an LLM host and a database before it writes anything, and a
failure deep in the pipeline is expensive and hard to read. These checks
surface the same problems up front with an actionable message.
"""
from __future__ import annotations

import logging

import requests

from pdf_ingestion.config import (
    ENV_FILE,
    OllamaConfig,
    VectorDBConfig,
    ollama_config,
    vectordb_config,
)
from pdf_ingestion.db import (
    CHUNKS_TABLE,
    DOCUMENTS_TABLE,
    SOURCES_TABLE,
    connect,
    writable_columns,
)
from pdf_ingestion.embeddings import EXPECTED_DIMENSIONS, NomicEmbedder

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


def check_config(db: VectorDBConfig, llm: OllamaConfig) -> list[CheckResult]:
    """
    Report where settings came from before anything tries to use them.

    A missing .env is not an error, since real environment variables are a
    valid way to configure this, but it is the first thing to rule out when
    the checks below point at hosts you did not expect.
    """
    found = ENV_FILE.exists()
    return [
        CheckResult(
            "configuration",
            True,
            f"{ENV_FILE} {'loaded' if found else 'not present, using environment and defaults'}"
            f" -> db {db.host}:{db.port}/{db.dbname} as {db.user}, ollama {llm.base_url}",
        )
    ]


def check_ollama(config: OllamaConfig) -> list[CheckResult]:
    results = []
    try:
        response = requests.get(f"{config.base_url}/api/tags", timeout=10)
        response.raise_for_status()
        installed = {
            model.get("name", "").split(":")[0]
            for model in response.json().get("models", [])
        }
        results.append(
            CheckResult("ollama reachable", True, f"{config.base_url}")
        )

        for label, model in (
            ("embedding model", config.embedding_model),
            ("chat model", config.chat_model),
        ):
            present = model.split(":")[0] in installed
            results.append(
                CheckResult(
                    label,
                    present,
                    f"{model} {'available' if present else 'NOT PULLED — run: ollama pull ' + model}",
                )
            )
    except requests.RequestException as exc:
        results.append(
            CheckResult(
                "ollama reachable",
                False,
                f"cannot reach {config.base_url} ({exc.__class__.__name__}). "
                "Ingestion and querying both require this host.",
            )
        )
        return results

    try:
        dimensions = NomicEmbedder(config).probe()
        results.append(
            CheckResult(
                "embedding dimensions",
                dimensions == EXPECTED_DIMENSIONS,
                f"{dimensions} (schema expects {EXPECTED_DIMENSIONS})",
            )
        )
    except Exception as exc:
        results.append(CheckResult("embedding dimensions", False, str(exc)))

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
    llm_config: OllamaConfig | None = None,
) -> list[CheckResult]:
    db = db_config or vectordb_config
    llm = llm_config or ollama_config
    return check_config(db, llm) + check_ollama(llm) + check_database(db)
