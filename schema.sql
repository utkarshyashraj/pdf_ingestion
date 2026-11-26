-- Own VectorDB RAG schema for pdf_ingestion.
-- PostgreSQL + pgvector store used by ingest, hybrid retrieval, and the agent.
-- Apply once against the target database:
--   psql -h $VECTORDB_HOST -U $VECTORDB_USER -d $VECTORDB_NAME -f schema.sql

CREATE EXTENSION IF NOT EXISTS vector;

-- Provenance for ingested corpora (releases, product docs, etc.).
CREATE TABLE IF NOT EXISTS rag_sources (
    id          text PRIMARY KEY,
    name        text UNIQUE NOT NULL,
    source_type text,
    description text,
    created_at  timestamptz DEFAULT now()
);

-- One row per PDF / document file.
CREATE TABLE IF NOT EXISTS rag_documents (
    id            text PRIMARY KEY,
    source_id     text REFERENCES rag_sources (id),
    file_name     text NOT NULL,
    source_path   text UNIQUE NOT NULL,
    title         text,
    doc_meta_json jsonb DEFAULT '{}'::jsonb,
    -- Optional mirror of doc_meta_json; the writer fills it when present and
    -- skips it when the live table does not have the column.
    metadata      jsonb DEFAULT '{}'::jsonb,
    created_at    timestamptz DEFAULT now()
);

-- Knowledge objects / chunks retrieved by hybrid search.
-- embedding holds Gemini vectors requested at outputDimensionality=768 from the
-- single EMBEDDING_MODEL configured for the whole index (gemini-embedding-2).
CREATE TABLE IF NOT EXISTS rag_knowledge_chunks (
    id            text PRIMARY KEY,
    source_id     text REFERENCES rag_sources (id),
    document_id   text REFERENCES rag_documents (id),
    record_id     text,
    content_type  text,
    chunk_type    text,
    content       text,
    semantic_text text,
    raw_text      text,
    page_number   int,
    section       text,
    "timestamp"   timestamptz,
    metadata      jsonb DEFAULT '{}'::jsonb,
    embedding     vector(768),
    created_at    timestamptz DEFAULT now(),
    tsv           tsvector GENERATED ALWAYS AS (
                      to_tsvector('english', coalesce(semantic_text, content, ''))
                  ) STORED
);

CREATE INDEX IF NOT EXISTS rag_chunks_tsv_idx
    ON rag_knowledge_chunks USING GIN (tsv);

CREATE INDEX IF NOT EXISTS rag_chunks_metadata_idx
    ON rag_knowledge_chunks USING GIN (metadata);

-- Identifier lookups are containment queries against a JSONB array.
CREATE INDEX IF NOT EXISTS rag_chunks_identifiers_idx
    ON rag_knowledge_chunks USING GIN ((metadata -> 'identifiers'));

CREATE INDEX IF NOT EXISTS rag_chunks_document_idx
    ON rag_knowledge_chunks (document_id);

-- Cosine distance to match the <=> operator used by the retriever.
CREATE INDEX IF NOT EXISTS rag_chunks_embedding_idx
    ON rag_knowledge_chunks USING hnsw (embedding vector_cosine_ops);
