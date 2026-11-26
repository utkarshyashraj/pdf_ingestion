# PDF Ingestion — Agentic RAG Over PDFs

Ingests PDFs into PostgreSQL + pgvector as structured knowledge objects, and
answers questions using hybrid retrieval with clarification and citations.
Uses the Gemini API for embeddings and generation, and stores vectors in our
own VectorDB schema (`schema.sql`).

Uses a local Postgres + pgvector database (`ragdb` on localhost, e.g. a
Docker container). Fill in `.env`, apply `schema.sql`, run `doctor`, ingest,
and ask.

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
    Enrich --> Embed[Gemini gemini-embedding-2, 768 dims]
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
- Node.js 20+ (only for the MCP server)
- Local PostgreSQL listening on `localhost:5432`
- The `vector` / pgvector extension for your Postgres major version
- Packages in `requirements.txt`
- `GEMINI_API_KEY` in `.env`

| Service | What must be true |
|---|---|
| PostgreSQL | Database `ragdb` on localhost |
| pgvector | `CREATE EXTENSION vector;` succeeds |
| Schema | Tables from [schema.sql](schema.sql) created once |
| Gemini API key | `GEMINI_API_KEY` set in `.env` |
| Models | Set explicitly in `.env`: `gemini-embedding-2` + `gemini-3.8-flash` (no code defaults) |

Gemini is called over HTTPS; the API key is sent in the `x-goog-api-key`
header, never in a URL.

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

Then replace both `__FILL_ME__` values (`VECTORDB_PASSWORD`, `GEMINI_API_KEY`):

```bash
# .env — a local Postgres + pgvector container
VECTORDB_HOST=localhost
VECTORDB_PORT=5432
VECTORDB_NAME=ragdb
VECTORDB_USER=postgres
VECTORDB_PASSWORD=__FILL_ME__

GEMINI_API_KEY=__FILL_ME__
GEMINI_API_BASE=https://generativelanguage.googleapis.com/v1beta
EMBEDDING_MODEL=gemini-embedding-2
CHAT_MODEL=gemini-3.8-flash
```

The project loads `.env` from the **repo root** automatically (via
`python-dotenv`), no matter which directory you invoke the CLI from. Real
environment variables still override `.env`, which is what CI and containers
need.

The database settings and both models have **no code defaults**. Anything
unset, or still `__FILL_ME__`, fails with the variable's name instead of
connecting to some default host or embedding with some default model.

### 3. Apply the schema (once per database)

`schema.sql` creates the `vector` extension, the three tables and all
indexes; re-running it is safe (`IF NOT EXISTS`). With the Postgres container
running, apply it with the container's own `psql`:

```bash
docker exec -i rag-postgres psql -U postgres -d ragdb -v ON_ERROR_STOP=1 < schema.sql
```

or, without `psql`, through the project's own connection settings:

```bash
python -c "from pathlib import Path; from pdf_ingestion.db import connect; c = connect(); c.autocommit = True; c.cursor().execute(Path('schema.sql').read_text()); c.close()"
```

The writer only inserts into columns that exist; missing optional columns are
skipped rather than failing.

### 4. Gemini models

Set both explicitly in `.env`:

- Embeddings: `gemini-embedding-2`, requested at **768 dimensions**
  (`embedContentConfig.outputDimensionality`). It takes the retrieval role as a
  text prefix rather than a task type, and returns normalised vectors.
  `gemini-embedding-001` is also supported (task type sent, vectors
  normalised client-side).
- Chat: `gemini-3.8-flash` (document metadata and the CLI agent).

The dimension must match `embedding vector(768)` in `schema.sql`. Vectors
from different embedding models are incompatible: the whole index must come
from one model, so changing it means re-embedding every document.

### 5. Preflight — do this before ingesting

```bash
python -m pdf_agent.cli doctor
```

You want every line `PASS`. `doctor` never writes or ingests. It checks, in
order:
- the configuration, naming any unset settings;
- the database: reachability, pgvector, the tables, the live `embedding`
  column's dimension, and the model behind any stored vectors;
- both models, through the Gemini API's free `models.get`;
- finally, only if all of that passed, **one** embedding call. It builds
  requests exactly as ingestion and search do, and checks their dimension
  against the column.

```text
[PASS] configuration: .../.env loaded -> db localhost:5432/ragdb as postgres, embed=gemini-embedding-2, chat=gemini-3.8-flash
[PASS] database reachable: localhost:5432/ragdb
[PASS] pgvector extension: installed (<version>)
[PASS] table rag_sources: ...
[PASS] table rag_documents: ...
[PASS] table rag_knowledge_chunks: ...
[PASS] embedding column: vector(768) (embedder writes 768)
[PASS] stored embeddings: none yet; gemini-embedding-2 will fill the index
[PASS] indexed chunks: 0 rows
[PASS] model gemini-embedding-2: available; supports batchEmbedContents, embedContent
[PASS] model gemini-3.8-flash: available; supports generateContent
[PASS] embedding probe: gemini-embedding-2: document 768d, query 768d (column stores 768d)
```

If something fails, fix that first. Typical causes:

| Failure | What to do |
|---|---|
| `configuration` names settings | Set them in `.env`, or unset shadowing env vars (`env \| grep VECTORDB` / `GEMINI`) |
| `database reachable` | Confirm the container is up (`docker ps`) and the credentials in `.env` |
| `pgvector extension` / missing tables | Apply `schema.sql` |
| `embedding column` not `vector(768)` | The schema does not match the embedder; do not ingest |
| `stored embeddings` lists another model | The index was built with a different model; re-embedding is required |
| `model …` HTTP 4xx | Wrong model name or key; check the model list in the Gemini API docs |
| `embedding probe` | The message is the API's own; nothing was written |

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

### 8. Expose the knowledge base over MCP

An MCP client (Claude Code, Claude Desktop, the MCP Inspector) reaches the
index through two processes:

```
MCP client --stdio--> mcp-server/ (TypeScript) --HTTP, localhost--> rag_api/ (FastAPI) --> pdf_ingestion --> Postgres + Gemini
```

The TypeScript server is a protocol adapter only: it holds no database or
Gemini credentials and never connects to either. Everything is read-only.

Start the RAG API first, from the repository root, and leave it running:

```bash
python -m rag_api.app                       # http://127.0.0.1:8765, localhost only
curl http://127.0.0.1:8765/v1/health        # "status": "ok" once the DB and key are in place
```

`RAG_API_PORT` changes the port. Interactive API docs are at
`http://127.0.0.1:8765/docs`.

Build the MCP server once:

```bash
cd mcp-server
npm install
npm run build
```

Then register it with your MCP client, which starts it on demand. For Claude
Code, a project `.mcp.json`:

```json
{
  "mcpServers": {
    "pdf-knowledge": {
      "command": "node",
      "args": ["mcp-server/dist/index.js"],
      "env": { "RAG_API_URL": "http://127.0.0.1:8765" }
    }
  }
}
```

To try it without a client:

```bash
npx @modelcontextprotocol/inspector --cli node mcp-server/dist/index.js --method tools/list
```

| MCP tool / resource | Does |
|---|---|
| `search_knowledge(query, top_k=5, file_name?, version_label?, document_type?)` | Hybrid search; ranked candidates with raw scores, no relevance threshold |
| `get_chunks(chunk_ids)` | Chunks by id, for reading evidence and following `prev_chunk_id` / `next_chunk_id` |
| `trace_evidence(chunk_ids)` | Provenance per chunk: document, page range, section path, table structure, raw and normalised text, stored metadata, and previous/next chunks each with their own id and page |
| `list_documents()` | Indexed documents with parsed titles and chunk counts |
| `knowledge://documents` | The same catalog as a JSON resource |

Search results do not inline neighbouring text; context is reached by id
through `get_chunks` or `trace_evidence`, so every piece of evidence is
attributable to a chunk and page. Only each chunk's own extracted text is
stored, so whole-page text and page images are not available.

`RAG_API_URL` (default `http://127.0.0.1:8765`) and `RAG_API_TIMEOUT_MS`
(default 60000) are the server's only settings. If the API is not running,
every tool returns an error saying so.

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
| `VECTORDB_HOST` | _(required)_ | PostgreSQL host, e.g. `localhost` |
| `VECTORDB_PORT` | `5432` | PostgreSQL port |
| `VECTORDB_NAME` | _(required)_ | Database name, e.g. `ragdb` |
| `VECTORDB_USER` | _(required)_ | Database user |
| `VECTORDB_PASSWORD` | _(empty: trust authentication)_ | Database password |
| `GEMINI_API_KEY` | _(required)_ | Google AI Studio / Gemini API key |
| `GEMINI_API_BASE` | `https://generativelanguage.googleapis.com/v1beta` | Gemini API base URL |
| `EMBEDDING_MODEL` | _(required)_ | `gemini-embedding-2` or `gemini-embedding-001`, requested at 768 dims |
| `CHAT_MODEL` | _(required)_ | Generation / metadata model, e.g. `gemini-3.8-flash` |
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
pip install -r requirements-dev.txt
python -m pytest tests/
python dry_run_ingest.py            # exits non-zero on a regression
python dry_run_ingest.py --dump     # also write knowledge_chunks_output.json
(cd mcp-server && npm test)         # build, typecheck, MCP + client + stdio tests
```

`tests/test_rag_api.py` covers the API contract with the retriever and
database stubbed out. The MCP server's tests run it against a fake RAG API,
including a check that its stdout carries nothing but JSON-RPC.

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
  embeddings.py         Gemini embeddings (768-dim, per-model request contract)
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
rag_api/
  models.py             Request/response contract (Pydantic)
  service.py            Read-only operations over KnowledgeRetriever and db
  app.py                FastAPI app and entry point (localhost only)
mcp-server/             TypeScript MCP server (stdio)
  src/ragClient.ts      Typed, validated client for the RAG API
  src/index.ts          Tools, resource, and entry point
  test/                 Vitest suites
tests/
  test_chunk_boundaries.py  Chunker boundary invariants
  test_rag_api.py       RAG API contract
dry_run_ingest.py       Offline corpus quality gate
validate_sql.py         Database layer checks
query_harness.py        Live retrieval and clarification tests
schema.sql              Table definitions
.env.example            Template for .env
requirements-dev.txt    Test-only additions to requirements.txt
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
