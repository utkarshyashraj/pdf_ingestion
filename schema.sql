-- Reference schema for the RAG store.
-- Mirrors the deployed rag_knowledge_chunks definition, including the
-- generated tsvector column that hybrid retrieval ranks against.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rag_sources (
    id          text PRIMARY KEY,
    name        text UNIQUE NOT NULL,
    source_type text,
    description text,
    created_at  timestamptz DEFAULT now()
);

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
