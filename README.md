# PDF Ingestion — Agentic RAG Over PDFs

Ingests PDFs into PostgreSQL + pgvector as structured knowledge objects, and
answers questions using hybrid retrieval with clarification and citations.
Uses the Gemini API for embeddings and generation, and stores vectors in our
own VectorDB schema (`schema.sql`).

Uses a local Postgres + pgvector database (`vectordb` on localhost). Set
`GEMINI_API_KEY` in `.env`, run `doctor`, apply `schema.sql`, ingest, and ask.

## How it works

PDFs are not chunked into fixed windows. The parser recovers document
structure, and the chunker emits one knowledge object per logical record,
falling back to overlapping windows only for free-form prose.

```mermaid
flowchart TD
    PDF[PDF] --> Parse[Parser: font clustering + table detection]
    Parse --> Router{Structure detected?}
    Router -->|table| Rows[One object per table row]
    Router -->|bounded section| Section[One object per section]
    Router -->|free prose| Window[Boundary-safe token windows]
    Rows --> Enrich[Add identifiers + semantic_text]
    Section --> Enrich
    Window --> Enrich
    Enrich --> Embed[Gemini gemini-embedding-001]
    Embed --> DB[(rag_knowledge_chunks)]
    Ask[Question] --> Hybrid[Vector + full-text, fused by RRF]
    DB --> Hybrid
    Hybrid --> Answer[Answer with citations]
```

Three design decisions matter most:

**Heading levels come from a font profile, not fixed point sizes.** The body
text size is whichever size carries the most characters; the sizes above it
become heading levels by rank, up to six. Sizes carrying negligible text are
skipped, since a rare cover-page size would otherwise consume a level and
collapse the real section structure beneath it. Bold body text stays body
text, which is what keeps section paths clean.

**Boilerplate is identified by repetition, not by rules about page position.**
Text appearing on a quarter or more of the sampled pages is a running header
or footer; combined with markers for legal notices and contents dot-leaders,
it is barred from opening a section and flagged for demotion at query time.
Without this, a brand line typeset large becomes the top-level heading and
the whole document collapses beneath it.

**Tables become one object per row.** Each row is rendered with its column
headers (`Reference: 39147200`, `Category: ...`) so a row retrieves as a
complete record instead of a fragment stripped of its key. Cells are
recomposed from the page's word list rather than taken from PyMuPDF's table
extractor, which drops glyphs drawn off the baseline and would turn
`S_ORG_EXT` into `S ORG EXT` — losing exactly the identifiers users search
for.

**Retrieval is hybrid.** Vector similarity does not reliably encode exact
tokens such as reference numbers or error codes. Results from pgvector and
the generated `tsv` column are fused with Reciprocal Rank Fusion, and chunks
whose indexed identifiers appear in the query are promoted.

## Prerequisites

This project uses **your own local** PostgreSQL + pgvector (not a shared LAN IP).

You need:

- Python 3.10+
- Local PostgreSQL listening on `localhost:5432`
- The `vector` / pgvector extension for your Postgres major version
- Packages in `requirements.txt`
- `GEMINI_API_KEY` in `.env`

| Service | What must be true |
|---|---|
| PostgreSQL | Database `vectordb` on localhost |
| pgvector | `CREATE EXTENSION vector;` succeeds |
| Schema | Tables from [schema.sql](schema.sql) created once |
| Gemini API key | `GEMINI_API_KEY` set in `.env` |
| Models | Defaults: `gemini-embedding-001` + `gemini-3.6-flash` |

One-time local DB setup:

```bash
createdb -h localhost vectordb
psql -h localhost -d vectordb -f schema.sql
pg_isready -h localhost
psql -h localhost -d vectordb -c '\dt'
```

Gemini is called over HTTPS with your API key.

## Setup on a new machine

### 1. Clone and create a virtualenv

```bash
git clone https://github.com/utkarshyashraj/pdf_ingestion.git
cd pdf_ingestion

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure `.env`

```bash
cp .env.example .env
```

Defaults already target the shared host. Edit only if credentials differ:

```bash
# .env — defaults match localhost
VECTORDB_HOST=localhost
VECTORDB_PORT=5432
VECTORDB_NAME=vectordb
VECTORDB_USER=shubhangisingh
VECTORDB_PASSWORD=

GEMINI_API_KEY=your-key-here
GEMINI_API_BASE=https://generativelanguage.googleapis.com/v1beta
EMBEDDING_MODEL=gemini-embedding-001
CHAT_MODEL=gemini-3.6-flash
```

The project loads `.env` from the **repo root** automatically (via
`python-dotenv`), no matter which directory you invoke the CLI from. Real
environment variables still override `.env`, which is what CI and containers
need.

If Postgres runs on the same laptop instead of `201`:

```bash
VECTORDB_HOST=localhost
```

### 3. Apply the schema (once per database)

If `vectordb` is empty or missing the RAG tables:

```bash
# From a machine that can reach Postgres (often the new machine itself):
psql -h localhost -d vectordb -f schema.sql
```

Create the database first if needed:

```bash
createdb -h localhost vectordb
psql -h localhost -d vectordb -f schema.sql
```

`CREATE EXTENSION vector` and all indexes are in `schema.sql`. Re-running it
is safe (`IF NOT EXISTS`).

If the live database already has the tables from an earlier deploy, you do
**not** need to recreate them. The writer only inserts into columns that
exist; missing optional columns are skipped rather than failing.

### 4. Gemini models

Defaults (override in `.env` if needed):

- Embeddings: `gemini-embedding-001` → **768-dimensional** vectors
- Chat: `gemini-3.6-flash`

That dimension must match `embedding vector(768)` in `schema.sql`. Changing
the embedding model later requires altering the column and re-ingesting.

### 5. Preflight — do this before ingesting

```bash
python -m pdf_agent.cli doctor
```

You want every line `PASS`. The first line shows where config came from and
which hosts will be used, for example:

```text
[PASS] configuration: .../.env loaded -> db localhost:5432/vectordb as shubhangisingh, gemini key set
[PASS] gemini reachable: https://generativelanguage.googleapis.com/v1beta / gemini-embedding-001
[PASS] embedding model: gemini-embedding-001
[PASS] chat model: gemini-3.6-flash
[PASS] embedding dimensions: 768 (schema expects 768)
[PASS] database reachable: localhost:5432/vectordb
[PASS] pgvector extension: installed
[PASS] table rag_sources: ...
[PASS] table rag_documents: ...
[PASS] table rag_knowledge_chunks: ...
```

If something fails, fix that first. Typical causes:

| Failure | What to do |
|---|---|
| `configuration` shows unexpected hosts | Edit `.env`, or unset shadowing env vars (`env \| grep VECTORDB` / `GEMINI`) |
| `gemini reachable` | Confirm `GEMINI_API_KEY` works against the Gemini API |
| `GEMINI_API_KEY` missing | Copy `.env.example` to `.env` and set the key |
| `database reachable` | Confirm Postgres is up, credentials in `.env`, and `pg_hba.conf` allows this client IP |
| `pgvector extension` | `CREATE EXTENSION vector;` on `vectordb` |
| missing tables | Apply `schema.sql` |

### 6. Ingest PDFs

Sample PDFs ship under `data/`. Ingest the directory or a single file:

```bash
python -m pdf_agent.cli ingest data/
python -m pdf_agent.cli ingest data/26.6_UPDATE.pdf
```

Progress logs every 128 chunks. Re-ingesting the same file updates rows in
place (deterministic ids); it does not duplicate.

### 7. Ask questions

```bash
python -m pdf_agent.cli ask "What is reference 39147200?"
python -m pdf_agent.cli ask "What changed in 26.6?" --json
python -m pdf_agent.cli chat
```

Ambiguous questions (for example two similar update guides) trigger a
clarification turn before answering.

## Inspect without writing

Parse and show the exact `rag_knowledge_chunks` rows an ingest would write
(no database, no embedding host):

```bash
python -m pdf_agent.cli inspect data/26.6_UPDATE.pdf --limit 5
```

Output includes `id`, `source_id`, `document_id`, `raw_text`, `semantic_text`,
`metadata`, and every other writable column. Only `embedding` is null.

Add `--verbose` to any command for pipeline logging.

## Configuration reference

All settings come from the environment / `.env`. See [.env.example](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `VECTORDB_HOST` | `localhost` | PostgreSQL host |
| `VECTORDB_PORT` | `5432` | PostgreSQL port |
| `VECTORDB_NAME` | `vectordb` | Database name |
| `VECTORDB_USER` | _(your OS user)_ | Database user |
| `VECTORDB_PASSWORD` | _(empty for local trust)_ | Database password |
| `GEMINI_API_KEY` | _(required)_ | Google AI Studio / Gemini API key |
| `GEMINI_API_BASE` | `https://generativelanguage.googleapis.com/v1beta` | Gemini API base URL |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | 768-dim embedding model |
| `CHAT_MODEL` | `gemini-3.6-flash` | Generation / metadata model |
| `CHUNK_SIZE_TOKENS` | `384` | Max tokens before a section is windowed |
| `CHUNK_OVERLAP_TOKENS` | `64` | Overlap between windows |
| `METADATA_MAX_TOKENS` | `4000` | Text sent to the metadata extractor |

## Column mapping

Each knowledge object populates `rag_knowledge_chunks` as follows.

- `id` — `sha256(document_id:stable_path:ordinal)`
- `record_id` — the object's primary identifier, when it has one
- `content_type` — `table_row`, `table`, `section`, or `prose_window`
- `chunk_type` — `knowledge_object`, or `text_window` for windowed prose
- `raw_text` — verbatim extracted text
- `content` — normalized text with wrapping repaired
- `semantic_text` — the enriched string that is embedded, carrying document title, section path, table columns, and identifiers ahead of the body
- `section` — nearest enclosing heading
- `page_number` — the page the chunk's own text came from, not the page its section started on
- `timestamp` — the document's effective date, parsed from the cover page where the model did not supply one
- `metadata` — see below
- `tsv` — generated by the database; never written directly
- `created_at` — database default; never written by the client

`metadata` holds everything a retriever or answering prompt may need without a
second query. All of it is inferred generically, with no per-document rules.

| Group | Keys |
|---|---|
| Document | `document_title`, `cover_date`, `page_count`, `file_name`, `source_path`, plus the model's `document_type`, `topic_summary`, `version_label`, `scope`, `geographic_scope`, `language`, `sensitivity` |
| Structure | `section`, `section_path`, `stable_path`, `heading_chain`, `heading_depth`, `h1_header`–`h3_header`, `page_start`, `page_end` |
| Identifiers | `identifiers`, `identifiers_by_kind`, `identifier_kinds`, `record_id` |
| Tables | `table_columns`, `table_row_index`, `table_row_count` |
| Shape | `char_count`, `word_count`, `token_estimate`, `has_table`, `has_code`, `has_url`, `has_numeric`, `has_figure` |
| Quality | `is_boilerplate`, `is_running_text` |
| Position | `ordinal`, `chunk_count`, `prev_chunk_id`, `next_chunk_id` |

Three of these do real work at query time. `is_boilerplate` and
`is_running_text` demote copyright notices and contents listings.
`prev_chunk_id` and `next_chunk_id` let a retrieved fragment be widened into
its surroundings. `table_columns` tells the model what each value in a row
means.

Writes are filtered against the columns that actually exist, so a schema
missing an optional column writes fewer fields instead of failing.

## Development / offline checks

These do **not** need a live database:

```bash
python -m pytest tests/
python dry_run_ingest.py            # exits non-zero on a regression
python dry_run_ingest.py --dump     # also write knowledge_chunks_output.json
```

`dry_run_ingest.py` reports section structure, heading depth, table coverage,
token distribution, identifier recall, and page fidelity. It fails the build
on collapsed structure, mid-word cuts, lost underscore identifiers, thin
titles, or chunks that cannot be traced to the page they cite.

Exercise the SQL layer against a local scratch database (optional):

```bash
createdb rag_validation_scratch
python validate_sql.py
```

Once a live index exists on the shared host:

```bash
python query_harness.py             # retrieval assertions only
python query_harness.py --agent     # also drive the full agent loop
```

## Layout

```
pdf_ingestion/
  config.py             Environment-driven configuration (.env loader)
  parser.py             PDF to structured elements
  chunker.py            Elements to knowledge objects
  identifiers.py        Generic identifier extraction
  semantic_text.py      Enriched embedding string
  embeddings.py         Gemini embeddings (gemini-embedding-001)
  gemini_client.py      Gemini chat helper
  metadata_extractor.py Document metadata via the chat model
  db.py                 Connections, deterministic ids, adaptive inserts
  push_to_vectordb.py   Ingestion pipeline
  retrieve.py           Hybrid RRF retrieval
pdf_agent/
  prompts.py            Ambiguity and synthesis prompts
  agent.py              Retrieve, clarify, synthesize
  doctor.py             Preflight checks
  cli.py                Command line entry point
tests/
  test_chunk_boundaries.py  Chunker boundary invariants
dry_run_ingest.py       Offline corpus quality gate
validate_sql.py         Database layer checks
query_harness.py        Live retrieval and clarification tests
schema.sql              Table definitions
.env.example            Template for .env
data/                   Sample PDFs
```

## Status

The ingestion path is validated offline against the 7-document, 2,015-page
corpus in `data/`: 12,619 knowledge objects, quality gate passing, near-100%
page fidelity and identifier recall.

On this machine, the end-to-end path is:

```bash
python -m pdf_agent.cli doctor
python -m pdf_agent.cli ingest data/
python query_harness.py --agent
```
