#!/usr/bin/env node
/**
 * MCP server (stdio) over the PDF knowledge base.
 *
 * A protocol adapter only: every tool is one call to the Python RAG API, which
 * owns retrieval, the database, and Gemini. Read-only by design, so an agent
 * gathers and weighs evidence itself rather than receiving a finished answer.
 *
 * stdout carries MCP messages exclusively; all logging goes to stderr.
 *
 *   RAG_API_URL=http://127.0.0.1:8765 node dist/index.js
 */
import { realpathSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import type { CallToolResult } from "@modelcontextprotocol/sdk/types.js";
import { z } from "zod";

import {
  ChunksResponseSchema,
  DEFAULT_API_URL,
  DEFAULT_TIMEOUT_MS,
  DocumentSchema,
  EvidenceResponseSchema,
  RagApiError,
  RagClient,
  SearchResponseSchema,
} from "./ragClient.js";

export const SERVER_NAME = "pdf-knowledge";
export const SERVER_VERSION = "0.1.0";

export const MAX_TOP_K = 20;
export const MAX_CHUNK_IDS = 20;
export const DOCUMENTS_URI = "knowledge://documents";

const READ_ONLY = {
  readOnlyHint: true,
  destructiveHint: false,
  idempotentHint: true,
  openWorldHint: false,
} as const;

export const searchKnowledgeInput = {
  query: z.string().min(1).describe("What to look for, in natural language or as exact identifiers."),
  top_k: z
    .number()
    .int()
    .min(1)
    .max(MAX_TOP_K)
    .default(5)
    .describe(`How many ranked candidates to return (1-${MAX_TOP_K}).`),
  file_name: z.string().optional().describe("Restrict to one document; values come from list_documents."),
  version_label: z.string().optional().describe("Restrict to a version label (loose: chunks without one still match)."),
  document_type: z.string().optional().describe("Restrict to a document type (loose: chunks without one still match)."),
};

export const getChunksInput = {
  chunk_ids: z
    .array(z.string().min(1))
    .min(1)
    .max(MAX_CHUNK_IDS)
    .describe(`Chunk ids to fetch (1-${MAX_CHUNK_IDS}), e.g. from search_knowledge or a prev/next link.`),
};

export const traceEvidenceInput = {
  chunk_ids: z
    .array(z.string().min(1))
    .min(1)
    .max(MAX_CHUNK_IDS)
    .describe(`Chunk ids to trace (1-${MAX_CHUNK_IDS}), e.g. the chunks an answer will cite.`),
};

const documentsOutput = { documents: z.array(DocumentSchema) };

export const log = (...parts: unknown[]): void => {
  console.error(`[${SERVER_NAME}]`, ...parts);
};

function toolResult(structured: Record<string, unknown>): CallToolResult {
  return {
    content: [{ type: "text", text: JSON.stringify(structured) }],
    structuredContent: structured,
  };
}

/**
 * Run a tool body, turning failures into an error the model can act on.
 * The SDK converts a thrown error into an `isError` result carrying its message.
 */
async function runTool(name: string, body: () => Promise<CallToolResult>): Promise<CallToolResult> {
  try {
    return await body();
  } catch (error) {
    if (error instanceof RagApiError) {
      log(`${name} failed: [${error.code}] ${error.message}`);
      throw new Error(`[${error.code}] ${error.message}`);
    }
    log(`${name} failed unexpectedly:`, error);
    throw error;
  }
}

export function createServer(client: RagClient): McpServer {
  const server = new McpServer(
    { name: SERVER_NAME, version: SERVER_VERSION },
    {
      instructions:
        "Read-only access to PDFs indexed as knowledge chunks. Use list_documents to see what is " +
        "indexed, search_knowledge to find candidate chunks, get_chunks to read a chunk or follow " +
        "its prev_chunk_id / next_chunk_id into surrounding text, and trace_evidence to establish " +
        "exactly where a chunk came from. Cite chunk_id, file_name, and page.",
    },
  );

  server.registerTool(
    "search_knowledge",
    {
      title: "Search knowledge",
      description: [
        "Hybrid search over the indexed PDFs: vector similarity and full-text ranking fused by",
        "Reciprocal Rank Fusion, with chunks whose identifiers appear in the query boosted and",
        "boilerplate demoted.",
        "",
        "Results are ranked candidates, not guaranteed relevant results. There is no relevance",
        "threshold, so up to top_k chunks come back even when nothing in the corpus answers the",
        "query; judge relevance from each chunk's content. score, vector_distance (cosine, lower is",
        "closer), vector_rank, and keyword_rank are the retriever's raw signals.",
        "",
        "Filters match metadata exactly but keep chunks that lack the field, so file_name narrows",
        "strictly while version_label and document_type may not. Valid values come from",
        "list_documents. Follow prev_chunk_id / next_chunk_id with get_chunks to read surrounding text,",
        "and use trace_evidence to verify a chunk's source before relying on it.",
      ].join("\n"),
      inputSchema: searchKnowledgeInput,
      outputSchema: SearchResponseSchema.shape,
      annotations: READ_ONLY,
    },
    (args) => runTool("search_knowledge", async () => toolResult(await client.search(args))),
  );

  server.registerTool(
    "get_chunks",
    {
      title: "Get chunks",
      description: [
        "Fetch chunks by chunk_id, in the order given.",
        "",
        "Use it to read exact evidence, verify a chunk an answer cites, or widen a hit by following",
        'its prev_chunk_id / next_chunk_id. Ids that match nothing are listed under "missing".',
      ].join("\n"),
      inputSchema: getChunksInput,
      outputSchema: ChunksResponseSchema.shape,
      annotations: READ_ONLY,
    },
    ({ chunk_ids }) => runTool("get_chunks", async () => toolResult(await client.getChunks(chunk_ids))),
  );

  server.registerTool(
    "trace_evidence",
    {
      title: "Trace evidence",
      description: [
        "Provenance for chunks: exactly where each one came from, as recorded at ingestion.",
        "",
        "For each chunk_id returns the document (document_id, file_name, document_title,",
        "source_path), its location (page_number, page_start-page_end, section, section_path,",
        "heading_chain), its structure (content_type, chunk_type, record_id, ordinal of chunk_count,",
        "and for table rows table_columns and table_row_index), its text three ways (content as",
        "normalised, raw_text as extracted from the PDF, semantic_text as embedded), the full stored",
        "metadata, and the previous and next chunks, each with its own chunk_id and page_number.",
        "",
        "Use it to cite precisely, to attribute neighbouring text to the chunk it actually belongs",
        "to, or to check how a chunk was extracted when its content looks malformed (for example a",
        "table row whose column labels look like data). Only the chunk's own extracted text is",
        "stored: whole-page text and page images are not available. Unknown ids are listed under",
        '"missing".',
      ].join("\n"),
      inputSchema: traceEvidenceInput,
      outputSchema: EvidenceResponseSchema.shape,
      annotations: READ_ONLY,
    },
    ({ chunk_ids }) => runTool("trace_evidence", async () => toolResult(await client.traceEvidence(chunk_ids))),
  );

  server.registerTool(
    "list_documents",
    {
      title: "List documents",
      description: [
        "The indexed documents with chunk counts, largest first.",
        "",
        "Each file_name is a valid search_knowledge filter value. document_title is the title",
        "parsed from the PDF; document_type, topic_summary, and version_label describe what the",
        "document covers. Any of these is null when ingestion did not record it.",
      ].join("\n"),
      outputSchema: documentsOutput,
      annotations: READ_ONLY,
    },
    () => runTool("list_documents", async () => toolResult({ documents: await client.listDocuments() })),
  );

  server.registerResource(
    "documents",
    DOCUMENTS_URI,
    {
      title: "Indexed documents",
      description: "Catalog of indexed documents, as returned by list_documents.",
      mimeType: "application/json",
    },
    async (uri) => {
      try {
        const documents = await client.listDocuments();
        return {
          contents: [{ uri: uri.href, mimeType: "application/json", text: JSON.stringify(documents, null, 2) }],
        };
      } catch (error) {
        const message = error instanceof RagApiError ? `[${error.code}] ${error.message}` : String(error);
        log(`resource ${DOCUMENTS_URI} failed: ${message}`);
        throw new Error(message);
      }
    },
  );

  return server;
}

function timeoutFromEnv(): number {
  const raw = process.env.RAG_API_TIMEOUT_MS;
  const value = raw === undefined ? DEFAULT_TIMEOUT_MS : Number(raw);
  if (!Number.isFinite(value) || value <= 0) {
    throw new Error(`RAG_API_TIMEOUT_MS must be a positive number of milliseconds, got ${JSON.stringify(raw)}`);
  }
  return value;
}

export async function main(): Promise<void> {
  // A stray console.log from any dependency would corrupt the protocol stream.
  console.log = console.error;
  console.info = console.error;

  const client = new RagClient({
    baseUrl: process.env.RAG_API_URL ?? DEFAULT_API_URL,
    timeoutMs: timeoutFromEnv(),
  });
  const server = createServer(client);
  await server.connect(new StdioServerTransport());
  log(`ready on stdio; RAG API at ${client.baseUrl}`);
}

function isEntryPoint(): boolean {
  const script = process.argv[1];
  if (!script) return false;
  try {
    return realpathSync(script) === realpathSync(fileURLToPath(import.meta.url));
  } catch {
    return false;
  }
}

if (isEntryPoint()) {
  main().catch((error) => {
    log("fatal:", error);
    process.exit(1);
  });
}
