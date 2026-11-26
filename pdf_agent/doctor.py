"""
Preflight checks.

Ingestion touches an LLM host and a database before it writes anything, and a
failure deep in the pipeline is expensive and hard to read. These checks
surface the same problems up front with an actionable message.

Nothing here writes, ingests, or alters the schema. The only paid call is a
single embedding probe, made last and only when every earlier check passed.
Secrets are never printed: settings are reported by name.
"""
from __future__ import annotations

import logging
import re

import requests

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

EMBEDDING_COLUMN_SQL = """
SELECT format_type(atttypid, atttypmod)
FROM pg_attribute
WHERE attrelid = to_regclass(%s) AND attname = 'embedding' AND NOT attisdropped;
"""

STORED_MODELS_SQL = f"""
SELECT DISTINCT metadata->>'embedding_model' FROM {CHUNKS_TABLE};
"""


class CheckResult:
    def __init__(self, name: str, ok: bool, detail: str):
        self.name = name
        self.ok = ok
        self.detail = detail

    def render(self) -> str:
        mark = "PASS" if self.ok else "FAIL"
        return f"[{mark}] {self.name}: {self.detail}"


def vector_dimension(type_name: str | None) -> int | None:
    """768 for 'vector(768)'; None for anything else."""
    match = re.fullmatch(r"vector\((\d+)\)", type_name or "")
    return int(match.group(1)) if match else None


def check_config(db: VectorDBConfig, llm: GeminiConfig) -> list[CheckResult]:
    """
    Report where settings came from, and every required one still unset.

    A missing .env is not an error, since real environment variables are a
    valid way to configure this, but it is the first thing to rule out when
    the checks below point somewhere you did not expect.
    """
    source = f"{ENV_FILE} {'loaded' if ENV_FILE.exists() else 'not present; using the environment'}"
    missing = sorted(set(db.missing() + llm.missing_for_embedding() + llm.missing_for_chat()))
    target = (
        f"db {db.host or '?'}:{db.port}/{db.dbname or '?'} as {db.user or '?'}, "
        f"embed={llm.embedding_model or '?'}, chat={llm.chat_model or '?'}"
    )
    if missing:
        return [CheckResult("configuration", False, f"{source}; set {', '.join(missing)} ({target})")]
    return [CheckResult("configuration", True, f"{source} -> {target}")]


def check_database(config: VectorDBConfig, llm: GeminiConfig) -> tuple[list[CheckResult], int | None]:
    """Database checks, plus the live embedding column's dimension for the probe to compare against."""
    if config.missing():
        return [CheckResult("database reachable", False, f"not attempted; set {', '.join(config.missing())}")], None
    try:
        conn = connect(config)
    except Exception as exc:
        reason = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        if config.password:
            reason = reason.replace(config.password, "<redacted>")
        return [
            CheckResult(
                "database reachable",
                False,
                f"cannot connect to {config.host}:{config.port}/{config.dbname} "
                f"({exc.__class__.__name__}: {reason})",
            )
        ], None

    results = [CheckResult("database reachable", True, f"{config.host}:{config.port}/{config.dbname}")]
    column_dimension: int | None = None
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
            row = cur.fetchone()
            results.append(
                CheckResult(
                    "pgvector extension",
                    row is not None,
                    f"installed ({row[0]})" if row else "missing; apply schema.sql (it runs CREATE EXTENSION vector)",
                )
            )

            tables_ok = True
            for table in (SOURCES_TABLE, DOCUMENTS_TABLE, CHUNKS_TABLE):
                try:
                    columns = writable_columns(cur, table)
                    detail = f"{len(columns)} writable columns"
                    if table == CHUNKS_TABLE:
                        missing = sorted(EXPECTED_CHUNK_COLUMNS - columns)
                        if missing:
                            detail += f"; not writable: {', '.join(missing)}"
                    results.append(CheckResult(f"table {table}", True, detail))
                except Exception:
                    tables_ok = False
                    results.append(CheckResult(f"table {table}", False, "missing; apply schema.sql"))

            if tables_ok:
                cur.execute(EMBEDDING_COLUMN_SQL, (CHUNKS_TABLE,))
                row = cur.fetchone()
                column_type = row[0] if row else None
                column_dimension = vector_dimension(column_type)
                results.append(
                    CheckResult(
                        "embedding column",
                        column_dimension == EXPECTED_DIMENSIONS,
                        f"{column_type or 'missing'} (embedder writes {EXPECTED_DIMENSIONS})",
                    )
                )

                cur.execute(STORED_MODELS_SQL)
                stored = sorted(model or "(unrecorded)" for (model,) in cur.fetchall())
                if not stored:
                    results.append(CheckResult("stored embeddings", True, f"none yet; {llm.embedding_model or '?'} will fill the index"))
                else:
                    same = stored == [llm.embedding_model]
                    results.append(
                        CheckResult(
                            "stored embeddings",
                            same,
                            f"made with {', '.join(stored)}"
                            + ("" if same else f"; configured {llm.embedding_model!r} is incompatible with them"),
                        )
                    )
                cur.execute(f"SELECT COUNT(*) FROM {CHUNKS_TABLE};")
                results.append(CheckResult("indexed chunks", True, f"{cur.fetchone()[0]} rows"))
    finally:
        conn.close()
    return results, column_dimension


def _model_exists(config: GeminiConfig, model: str, wanted: tuple[str, ...]) -> CheckResult:
    """models.get: confirms the model exists for this key and supports the method used. No tokens are spent."""
    name = model.removeprefix("models/")
    url = f"{config.api_base.rstrip('/')}/models/{name}"
    try:
        response = requests.get(url, headers={"x-goog-api-key": config.api_key}, timeout=30)
    except requests.RequestException as exc:
        return CheckResult(f"model {name}", False, f"Gemini API unreachable ({exc.__class__.__name__})")
    if not response.ok:
        try:
            detail = response.json().get("error", {}).get("message", "")
        except ValueError:
            detail = ""
        return CheckResult(f"model {name}", False, f"HTTP {response.status_code} {detail}".strip())
    methods = response.json().get("supportedGenerationMethods") or []
    usable = any(method in methods for method in wanted)
    return CheckResult(
        f"model {name}",
        usable,
        f"available; supports {', '.join(m for m in wanted if m in methods) or 'none of ' + ', '.join(wanted)}",
    )


def check_models(config: GeminiConfig) -> list[CheckResult]:
    if config.missing_for_embedding() or config.missing_for_chat():
        names = sorted(set(config.missing_for_embedding() + config.missing_for_chat()))
        return [CheckResult("gemini models", False, f"not checked; set {', '.join(names)}")]
    return [
        _model_exists(config, config.embedding_model, ("batchEmbedContents", "embedContent")),
        _model_exists(config, config.chat_model, ("generateContent",)),
    ]


def check_embedding_probe(config: GeminiConfig, column_dimension: int | None) -> list[CheckResult]:
    """One paid call, building requests exactly as ingestion (documents) and search (queries) do."""
    try:
        dimensions = GeminiEmbedder(config).probe()
    except Exception as exc:
        return [CheckResult("embedding probe", False, f"{exc.__class__.__name__}: {exc}")]
    target = column_dimension or EXPECTED_DIMENSIONS
    ok = dimensions["document"] == dimensions["query"] == target
    return [
        CheckResult(
            "embedding probe",
            ok,
            f"{config.embedding_model}: document {dimensions['document']}d, query {dimensions['query']}d "
            f"(column stores {target}d)",
        )
    ]


def run_diagnostics(
    db_config: VectorDBConfig | None = None,
    llm_config: GeminiConfig | None = None,
) -> list[CheckResult]:
    db = db_config or vectordb_config
    llm = llm_config or gemini_config

    results = check_config(db, llm)
    database, column_dimension = check_database(db, llm)
    results += database
    models = check_models(llm)
    results += models

    if all(result.ok for result in results):
        results += check_embedding_probe(llm, column_dimension)
    else:
        results.append(
            CheckResult("embedding probe", False, "skipped (no paid call) until the checks above pass")
        )
    return results
