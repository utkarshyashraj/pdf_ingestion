# Universal Ingestion — Agentic RAG Over PDFs

Ingests PDFs into PostgreSQL + pgvector as structured knowledge objects, and answers questions using hybrid retrieval with clarification and citations. Runs against Ollama for both embedding and generation.

## How it works

PDFs are not chunked into fixed windows. The parser recovers document structure, and the chunker emits one knowledge object per logical record, falling back to overlapping windows only for free-form prose.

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
    Enrich --> Embed[nomic-embed-text]
    Embed --> DB[(rag_knowledge_chunks)]
    Ask[Question] --> Hybrid[Vector + full-text, fused by RRF]
    DB --> Hybrid
    Hybrid --> Answer[Answer with citations]
```

Three design decisions matter most:

**Heading levels come from a font profile, not fixed point sizes.** The body text size is whichever size carries the most characters; the sizes above it become heading levels by rank, up to six. Sizes carrying negligible text are skipped, since a rare cover-page size would otherwise consume a level and collapse the real section structure beneath it. Bold body text stays body text, which is what keeps section paths clean.

**Boilerplate is identified by repetition, not by rules about page position.** Text appearing on a quarter or more of the sampled pages is a running header or footer; combined with markers for legal notices and contents dot-leaders, it is barred from opening a section and flagged for demotion at query time. Without this, a brand line typeset large becomes the top-level heading and the whole document collapses beneath it.

**Tables become one object per row.** Each row is rendered with its column headers (`Reference: 39147200`, `Category: ...`) so a row retrieves as a complete record instead of a fragment stripped of its key. Cells are recomposed from the page's word list rather than taken from PyMuPDF's table extractor, which drops glyphs drawn off the baseline and would turn `S_ORG_EXT` into `S ORG EXT` — losing exactly the identifiers users search for.

**Retrieval is hybrid.** Vector similarity does not reliably encode exact tokens such as reference numbers or error codes. Results from pgvector and the generated `tsv` column are fused with Reciprocal Rank Fusion, and chunks whose indexed identifiers appear in the query are promoted.

## Prerequisites

- Python 3.10+
- PostgreSQL with `pgvector`, and the tables in [schema.sql](schema.sql)
- Ollama serving `nomic-embed-text` and `llama3.2`

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env      # defaults already match the 192.168.11.201 host
psql -d vectordb -f schema.sql
```

Confirm everything is reachable before ingesting:

```bash
python -m pdf_agent.cli doctor
```

This checks Ollama, that both models are pulled, embedding dimensionality, database connectivity, pgvector, and that the live table has the columns the writer expects. Ingestion fails fast here rather than partway through a long run.

## Usage

```bash
python -m pdf_agent.cli ingest data/                    # a directory
python -m pdf_agent.cli ingest data/26.6_UPDATE.pdf     # one file
python -m pdf_agent.cli ask "What is reference 39147200?"
python -m pdf_agent.cli ask "What changed in 26.6?" --json
python -m pdf_agent.cli chat
```

Inspect the rows an ingest would write, without a database or embedding host:

```bash
python -m pdf_agent.cli inspect data/26.6_UPDATE.pdf --limit 5
```

The output is the actual `rag_knowledge_chunks` rows, built by the same
function the ingest uses, so ids and metadata match what gets stored. Only
`embedding` is null, since filling it needs the embedding host.

Add `--verbose` to any command for pipeline logging.

Re-ingesting a file is safe. Chunk ids are `sha256(document:stable_path:ordinal)` and the document id derives from the file path alone, so rows are updated in place rather than duplicated — including when the same file is ingested under a different source name.

Embedding and writing are interleaved in batches of 128 with progress logging, so a failure late in a large document does not discard the work already done; re-running resumes over the same deterministic ids.

## Configuration

All settings come from the environment; see [.env.example](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `VECTORDB_HOST` | `192.168.11.201` | PostgreSQL host |
| `VECTORDB_PORT` | `5432` | PostgreSQL port |
| `VECTORDB_NAME` | `vectordb` | Database name |
| `VECTORDB_USER` | `postgres` | Database user |
| `VECTORDB_PASSWORD` | `postgres` | Database password |
| `OLLAMA_BASE_URL` | `http://192.168.11.201:11434` | Ollama endpoint |
| `EMBEDDING_MODEL` | `nomic-embed-text` | 768-dim embedding model |
| `CHAT_MODEL` | `llama3.2` | Generation model |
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
`is_running_text` demote copyright notices and contents listings, which match
plausibly on wording but answer nothing. `prev_chunk_id` and `next_chunk_id`
let a retrieved fragment be widened into its surroundings, which is what makes
a twelve-token table row answerable on its own. `table_columns` tells the model
what each value in a row means.

Writes are filtered against the columns that actually exist, so a schema missing an optional column writes fewer fields instead of failing.

## Development

Run the offline quality gate over every PDF in `data/`:

```bash
python dry_run_ingest.py            # exits non-zero on a regression
python dry_run_ingest.py --dump     # also write knowledge_chunks_output.json
```

It reports section structure, heading depth, table coverage, token distribution, identifier recall, and page fidelity, and fails the build on a document whose structure has collapsed to a single section, on chunks beginning with word fragments, on underscore-style identifiers lost during extraction, on a title that never rose above a brand line, or on chunks that cannot be traced back to the page they cite. Needs no network access.

Page fidelity is the check worth understanding: it samples chunks, takes their
distinctive long words, and confirms those words really appear on the recorded
page. It is what caught windowed prose inheriting its section's starting page
rather than carrying its own.

Unit tests cover the chunker's boundary invariants:

```bash
python -m pytest tests/
```

Exercise the database layer against a local scratch database:

```bash
createdb rag_validation_scratch
python validate_sql.py
```

Covers schema introspection, upsert idempotency, the generated tsvector, JSONB identifier matching, and RRF ordering. Vector ranking is not covered here since it requires pgvector.

Once a live index exists, exercise retrieval and the clarification loop:

```bash
python query_harness.py             # retrieval assertions only
python query_harness.py --agent     # also drive the full agent loop
```

The cases cover exact identifier lookup, version-scoped questions across the two near-identical Siebel update guides, cross-document ambiguity between the Siebel and Salesforce REST API guides, conceptual questions, table lookups, and a question the corpus cannot answer. This requires reachable Ollama and PostgreSQL hosts.

## Layout

```
pdf_ingestion/
  config.py             Environment-driven configuration
  parser.py             PDF to structured elements
  chunker.py            Elements to knowledge objects
  identifiers.py        Generic identifier extraction
  semantic_text.py      Enriched embedding string
  embeddings.py         Ollama embeddings with nomic task prefixes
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
```

## Status

The ingestion path is validated offline against the 7-document, 2,015-page corpus in `data/`: 12,619 knowledge objects, quality gate passing, 100% page fidelity on six of seven documents and 95.7% on the seventh, and 100% identifier recall on five of seven (96.2% on the two update guides, where a handful of names wrap inside very narrow table columns).

The retrieval query itself is executed for real in `validate_sql.py` against a local PostgreSQL with `vector` and `<=>` stubbed, which covers its fusion, boost, and penalty arithmetic. What remains unverified is vector ranking quality and the agent loop end to end, because the configured Ollama and PostgreSQL host has not been reachable from the development machine. Run `python -m pdf_agent.cli doctor`, then `query_harness.py --agent`, to confirm that path.
