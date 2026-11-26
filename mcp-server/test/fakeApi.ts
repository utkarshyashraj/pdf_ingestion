/**
 * A real HTTP server standing in for the Python RAG API, so tests exercise
 * actual fetch, timeouts, and status handling rather than a mocked fetch.
 */
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";

export interface RecordedRequest {
  method: string;
  path: string;
  body: unknown;
}

export type Route = (body: unknown) => { status: number; body?: unknown; raw?: string; delayMs?: number };

export interface FakeApi {
  url: string;
  requests: RecordedRequest[];
  routes: Map<string, Route>;
  close(): Promise<void>;
}

export const CHUNK = {
  chunk_id: "chunk-a",
  file_name: "data-model-reference-guide.pdf",
  document_title: "Siebel Data Model Reference Guide",
  version_label: null,
  page: 239,
  section: "Domain Type Definitions",
  section_path: "Siebel Data Model Reference Guide > Domain Type Definitions",
  content_type: "table_row",
  record_id: null,
  content: "Domain Type: DNRM\nMeaning: Denormalized",
  prev_chunk_id: "chunk-prev",
  next_chunk_id: "chunk-next",
  table_columns: ["Domain Type", "Meaning"],
};

export const SEARCH_RESPONSE = {
  query: "S_ORG_EXT columns",
  filters: {},
  results: [
    {
      ...CHUNK,
      score: 0.0283,
      vector_distance: 0.7155,
      vector_rank: 24,
      keyword_rank: 1,
      identifier_match: false,
      is_boilerplate: false,
    },
  ],
};

export const CHUNKS_RESPONSE = { chunks: [CHUNK], missing: ["no-such-chunk"] };

export const EVIDENCE_RESPONSE = {
  evidence: [
    {
      chunk_id: "chunk-a",
      document_id: "doc-1",
      file_name: "data-model-reference-guide.pdf",
      document_title: "Siebel Data Model Reference Guide",
      source_path: "data/data-model-reference-guide.pdf",
      page_number: 239,
      page_start: 239,
      page_end: 239,
      section: "Domain Type Definitions",
      section_path: "Siebel Data Model Reference Guide > Domain Type Definitions",
      heading_chain: ["Siebel Data Model Reference Guide", "Domain Type Definitions"],
      chunk_type: "knowledge_object",
      content_type: "table_row",
      record_id: null,
      ordinal: 1712,
      chunk_count: 2855,
      table_columns: ["Domain Type", "Meaning"],
      table_row_index: 6,
      is_boilerplate: false,
      content: "Domain Type: DNRM\nMeaning: Denormalized",
      raw_text: "Domain Type: DNRM\nMeaning: Denormalized",
      semantic_text: "Document: Siebel Data Model Reference Guide\n\nDomain Type: DNRM",
      metadata: { file_name: "data-model-reference-guide.pdf", ordinal: 1712 },
      previous: { chunk_id: "chunk-prev", found: true, page_number: 239, section: "Domain Type Definitions", content: "Domain Type: MLS" },
      next: { chunk_id: "chunk-next", found: true, page_number: 240, section: "Domain Type Definitions", content: "Domain Type: (blank)" },
    },
  ],
  missing: ["no-such-chunk"],
};

export const DOCUMENTS = [
  {
    file_name: "data-model-reference-guide.pdf",
    document_title: "Siebel Data Model Reference Guide",
    document_type: null,
    topic_summary: null,
    version_label: null,
    chunk_count: 2855,
  },
];

export const HEALTH = { status: "ok", database: true, database_error: null, gemini_key_configured: true };

export function defaultRoutes(): Map<string, Route> {
  return new Map<string, Route>([
    ["POST /v1/search", () => ({ status: 200, body: SEARCH_RESPONSE })],
    ["POST /v1/chunks", () => ({ status: 200, body: CHUNKS_RESPONSE })],
    ["POST /v1/evidence", () => ({ status: 200, body: EVIDENCE_RESPONSE })],
    ["GET /v1/documents", () => ({ status: 200, body: DOCUMENTS })],
    ["GET /v1/health", () => ({ status: 200, body: HEALTH })],
  ]);
}

async function readBody(request: IncomingMessage): Promise<unknown> {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(chunk as Buffer);
  const text = Buffer.concat(chunks).toString("utf8");
  return text ? JSON.parse(text) : undefined;
}

export async function startFakeApi(routes: Map<string, Route> = defaultRoutes()): Promise<FakeApi> {
  const requests: RecordedRequest[] = [];
  const server: Server = createServer(async (request: IncomingMessage, response: ServerResponse) => {
    const path = new URL(request.url ?? "/", "http://localhost").pathname;
    const body = await readBody(request);
    requests.push({ method: request.method ?? "", path, body });

    const route = routes.get(`${request.method} ${path}`);
    const reply = route
      ? route(body)
      : { status: 404, body: { error: { code: "not_found", message: "Not Found" } } };
    if (reply.delayMs) await new Promise((resolve) => setTimeout(resolve, reply.delayMs));
    if (response.destroyed) return;

    response.writeHead(reply.status, { "content-type": reply.raw ? "text/plain" : "application/json" });
    response.end(reply.raw ?? JSON.stringify(reply.body));
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${port}`,
    requests,
    routes,
    close: () =>
      new Promise((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  };
}

/** A URL nothing listens on: bind an ephemeral port, then release it. */
export async function unusedUrl(): Promise<string> {
  const server = createServer();
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  await new Promise<void>((resolve) => server.close(() => resolve()));
  return `http://127.0.0.1:${port}`;
}
