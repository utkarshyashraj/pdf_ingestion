/**
 * Typed client for the Python RAG API (rag_api/app.py).
 *
 * The schemas here mirror rag_api/models.py and are checked on every response,
 * so a contract change on the Python side surfaces as an explicit
 * `invalid_response` error instead of malformed data reaching the model.
 * This client holds no credentials: the API owns the database and Gemini.
 */
import { z } from "zod";

export const DEFAULT_API_URL = "http://127.0.0.1:8765";

// Search may embed through Gemini with retries, so it is given far longer
// than a plain lookup would need.
export const DEFAULT_TIMEOUT_MS = 60_000;

export const API_START_HINT =
  "Start it from the repository root with: python -m rag_api.app";

export const ChunkSchema = z.object({
  chunk_id: z.string(),
  file_name: z.string().nullable(),
  document_title: z.string().nullable(),
  version_label: z.string().nullable(),
  page: z.number().int().nullable(),
  section: z.string().nullable(),
  section_path: z.string().nullable(),
  content_type: z.string().nullable(),
  record_id: z.string().nullable(),
  content: z.string().nullable(),
  prev_chunk_id: z.string().nullable(),
  next_chunk_id: z.string().nullable(),
  table_columns: z.array(z.string()).nullable(),
});

// Neighbouring text is not inlined in search results: it is reached by id
// through get_chunks or trace_evidence, so every piece is attributable.
export const SearchResultSchema = ChunkSchema.extend({
  score: z.number(),
  vector_distance: z.number().nullable(),
  vector_rank: z.number().int().nullable(),
  keyword_rank: z.number().int().nullable(),
  identifier_match: z.boolean(),
  is_boilerplate: z.boolean(),
});

export const SearchResponseSchema = z.object({
  query: z.string(),
  filters: z.record(z.string(), z.string()),
  results: z.array(SearchResultSchema),
});

export const ChunksResponseSchema = z.object({
  chunks: z.array(ChunkSchema),
  missing: z.array(z.string()),
});

export const NeighbourChunkSchema = z.object({
  chunk_id: z.string(),
  found: z.boolean(),
  page_number: z.number().int().nullable(),
  section: z.string().nullable(),
  content: z.string().nullable(),
});

export const EvidenceSchema = z.object({
  chunk_id: z.string(),
  document_id: z.string().nullable(),
  file_name: z.string().nullable(),
  document_title: z.string().nullable(),
  source_path: z.string().nullable(),
  page_number: z.number().int().nullable(),
  page_start: z.number().int().nullable(),
  page_end: z.number().int().nullable(),
  section: z.string().nullable(),
  section_path: z.string().nullable(),
  heading_chain: z.array(z.string()).nullable(),
  chunk_type: z.string().nullable(),
  content_type: z.string().nullable(),
  record_id: z.string().nullable(),
  ordinal: z.number().int().nullable(),
  chunk_count: z.number().int().nullable(),
  table_columns: z.array(z.string()).nullable(),
  table_row_index: z.number().int().nullable(),
  is_boilerplate: z.boolean().nullable(),
  content: z.string().nullable(),
  raw_text: z.string().nullable(),
  semantic_text: z.string().nullable(),
  metadata: z.record(z.string(), z.unknown()),
  previous: NeighbourChunkSchema.nullable(),
  next: NeighbourChunkSchema.nullable(),
});

export const EvidenceResponseSchema = z.object({
  evidence: z.array(EvidenceSchema),
  missing: z.array(z.string()),
});

export const DocumentSchema = z.object({
  file_name: z.string(),
  document_title: z.string().nullable(),
  document_type: z.string().nullable(),
  topic_summary: z.string().nullable(),
  version_label: z.string().nullable(),
  chunk_count: z.number().int(),
});

export const DocumentsResponseSchema = z.array(DocumentSchema);

export const HealthResponseSchema = z.object({
  status: z.enum(["ok", "degraded"]),
  database: z.boolean(),
  database_error: z.string().nullable(),
  gemini_key_configured: z.boolean(),
});

const ErrorResponseSchema = z.object({
  error: z.object({ code: z.string(), message: z.string() }),
});

export type Chunk = z.infer<typeof ChunkSchema>;
export type SearchResponse = z.infer<typeof SearchResponseSchema>;
export type ChunksResponse = z.infer<typeof ChunksResponseSchema>;
export type EvidenceResponse = z.infer<typeof EvidenceResponseSchema>;
export type Document = z.infer<typeof DocumentSchema>;
export type HealthResponse = z.infer<typeof HealthResponseSchema>;

export interface SearchParams {
  query: string;
  top_k?: number;
  file_name?: string;
  version_label?: string;
  document_type?: string;
}

/**
 * A failed API call. `code` is the API's own error code, or one of
 * `api_unavailable`, `api_timeout`, `api_error`, `invalid_response` for
 * failures that never produced a structured API error.
 */
export class RagApiError extends Error {
  constructor(
    readonly code: string,
    message: string,
    readonly status?: number,
  ) {
    super(message);
    this.name = "RagApiError";
  }
}

export interface RagClientOptions {
  baseUrl?: string;
  timeoutMs?: number;
  fetchImpl?: typeof fetch;
}

export class RagClient {
  readonly baseUrl: string;
  readonly timeoutMs: number;
  private readonly fetchImpl: typeof fetch;

  constructor(options: RagClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? DEFAULT_API_URL).replace(/\/+$/, "");
    this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    this.fetchImpl = options.fetchImpl ?? fetch;
  }

  search(params: SearchParams): Promise<SearchResponse> {
    return this.request("POST", "/v1/search", SearchResponseSchema, params);
  }

  getChunks(chunkIds: string[]): Promise<ChunksResponse> {
    return this.request("POST", "/v1/chunks", ChunksResponseSchema, {
      chunk_ids: chunkIds,
    });
  }

  traceEvidence(chunkIds: string[]): Promise<EvidenceResponse> {
    return this.request("POST", "/v1/evidence", EvidenceResponseSchema, {
      chunk_ids: chunkIds,
    });
  }

  listDocuments(): Promise<Document[]> {
    return this.request("GET", "/v1/documents", DocumentsResponseSchema);
  }

  health(): Promise<HealthResponse> {
    return this.request("GET", "/v1/health", HealthResponseSchema);
  }

  private async request<T>(
    method: "GET" | "POST",
    path: string,
    schema: z.ZodType<T>,
    body?: unknown,
  ): Promise<T> {
    const url = `${this.baseUrl}${path}`;
    let response: Response;
    try {
      response = await this.fetchImpl(url, {
        method,
        headers: body === undefined ? undefined : { "content-type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: AbortSignal.timeout(this.timeoutMs),
      });
    } catch (error) {
      if (error instanceof Error && error.name === "TimeoutError") {
        throw new RagApiError(
          "api_timeout",
          `RAG API at ${this.baseUrl} did not respond within ${this.timeoutMs / 1000}s (${method} ${path}).`,
        );
      }
      throw new RagApiError(
        "api_unavailable",
        `RAG API is not reachable at ${this.baseUrl} (${describeCause(error)}). ${API_START_HINT}`,
      );
    }

    const payload = await readJson(response);

    if (!response.ok) {
      const parsed = ErrorResponseSchema.safeParse(payload);
      if (parsed.success) {
        throw new RagApiError(parsed.data.error.code, parsed.data.error.message, response.status);
      }
      throw new RagApiError(
        "api_error",
        `RAG API returned HTTP ${response.status} for ${method} ${path} without a structured error.`,
        response.status,
      );
    }

    const parsed = schema.safeParse(payload);
    if (!parsed.success) {
      throw new RagApiError(
        "invalid_response",
        `RAG API response for ${method} ${path} does not match the expected contract: ${z.prettifyError(parsed.error)}`,
        response.status,
      );
    }
    return parsed.data;
  }
}

async function readJson(response: Response): Promise<unknown> {
  try {
    return await response.json();
  } catch {
    return undefined;
  }
}

/** The network-level reason, e.g. ECONNREFUSED, which `fetch failed` alone hides. */
function describeCause(error: unknown): string {
  if (error instanceof Error) {
    const cause = (error as Error & { cause?: { code?: string; message?: string } }).cause;
    return cause?.code ?? cause?.message ?? error.message;
  }
  return String(error);
}
