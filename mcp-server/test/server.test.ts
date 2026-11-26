import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import type { CallToolResult } from "@modelcontextprotocol/sdk/types.js";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { createServer, DOCUMENTS_URI } from "../src/index.js";
import { RagClient } from "../src/ragClient.js";
import {
  CHUNKS_RESPONSE,
  DOCUMENTS,
  EVIDENCE_RESPONSE,
  SEARCH_RESPONSE,
  startFakeApi,
  unusedUrl,
  type FakeApi,
} from "./fakeApi.js";

let api: FakeApi;

async function connect(baseUrl: string): Promise<Client> {
  const server = createServer(new RagClient({ baseUrl, timeoutMs: 2_000 }));
  const client = new Client({ name: "test-client", version: "0.0.0" });
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
  await Promise.all([server.connect(serverTransport), client.connect(clientTransport)]);
  return client;
}

async function call(client: Client, name: string, args: Record<string, unknown> = {}): Promise<CallToolResult> {
  return (await client.callTool({ name, arguments: args })) as CallToolResult;
}

function text(result: CallToolResult): string {
  return result.content.map((part) => (part.type === "text" ? part.text : "")).join("");
}

beforeEach(async () => {
  api = await startFakeApi();
});

afterEach(async () => {
  await api.close();
});

describe("MCP surface", () => {
  it("exposes exactly the four read-only tools and one resource", async () => {
    const client = await connect(api.url);

    const { tools } = await client.listTools();
    expect(tools.map((tool) => tool.name).sort()).toEqual([
      "get_chunks",
      "list_documents",
      "search_knowledge",
      "trace_evidence",
    ]);
    for (const tool of tools) {
      expect(tool.annotations).toMatchObject({ readOnlyHint: true, destructiveHint: false });
      expect(tool.outputSchema).toBeDefined();
    }
    const search = tools.find((tool) => tool.name === "search_knowledge");
    expect(search?.description).toContain("ranked candidates, not guaranteed relevant results");
    expect(search?.inputSchema.required).toEqual(["query"]);

    const trace = tools.find((tool) => tool.name === "trace_evidence");
    expect(trace?.inputSchema.required).toEqual(["chunk_ids"]);
    expect(trace?.description).toContain("whole-page text and page images are not available");
    // Neighbours in the advertised output schema are objects with their own id, never bare text.
    const schema = JSON.stringify(trace?.outputSchema);
    expect(schema).toMatch(/"previous":\{"anyOf":\[\{"type":"object","properties":\{"chunk_id"/);
    expect(schema).toMatch(/"next":\{"anyOf":\[\{"type":"object","properties":\{"chunk_id"/);

    const { resources } = await client.listResources();
    expect(resources.map((resource) => [resource.uri, resource.mimeType])).toEqual([
      [DOCUMENTS_URI, "application/json"],
    ]);
  });
});

describe("tool input validation", () => {
  it.each([
    ["search_knowledge", {}],
    ["search_knowledge", { query: "" }],
    ["search_knowledge", { query: "x", top_k: 0 }],
    ["search_knowledge", { query: "x", top_k: 21 }],
    ["search_knowledge", { query: "x", top_k: 2.5 }],
    ["get_chunks", {}],
    ["get_chunks", { chunk_ids: [] }],
    ["get_chunks", { chunk_ids: Array.from({ length: 21 }, (_, n) => `id-${n}`) }],
    ["get_chunks", { chunk_ids: [""] }],
    ["trace_evidence", {}],
    ["trace_evidence", { chunk_ids: [] }],
    ["trace_evidence", { chunk_ids: Array.from({ length: 21 }, (_, n) => `id-${n}`) }],
    ["trace_evidence", { chunk_ids: "chunk-a" }],
  ])("%s rejects %j without calling the API", async (name, args) => {
    const client = await connect(api.url);

    const result = await call(client, name, args);
    expect(result.isError).toBe(true);
    expect(text(result)).toContain("Input validation error");
    expect(api.requests).toEqual([]);
  });

  it("applies the top_k default", async () => {
    const client = await connect(api.url);

    await call(client, "search_knowledge", { query: "S_ORG_EXT columns" });
    expect(api.requests[0]?.body).toEqual({ query: "S_ORG_EXT columns", top_k: 5 });
  });
});

describe("tool results", () => {
  it("search_knowledge returns the API response as structured and text content", async () => {
    const client = await connect(api.url);

    const result = await call(client, "search_knowledge", { query: "S_ORG_EXT columns", file_name: "a.pdf" });
    expect(result.isError).toBeFalsy();
    expect(result.structuredContent).toEqual(SEARCH_RESPONSE);
    expect(JSON.parse(text(result))).toEqual(SEARCH_RESPONSE);
    expect(api.requests[0]?.body).toEqual({ query: "S_ORG_EXT columns", top_k: 5, file_name: "a.pdf" });
  });

  it("get_chunks returns chunks and missing ids", async () => {
    const client = await connect(api.url);

    const result = await call(client, "get_chunks", { chunk_ids: ["chunk-a", "no-such-chunk"] });
    expect(result.structuredContent).toEqual(CHUNKS_RESPONSE);
  });

  it("search results carry no anonymous neighbouring text", async () => {
    const client = await connect(api.url);

    const result = await call(client, "search_knowledge", { query: "x" });
    for (const item of (result.structuredContent as typeof SEARCH_RESPONSE).results) {
      expect(item).not.toHaveProperty("surrounding_context");
    }
  });

  it("trace_evidence returns provenance and reports missing ids", async () => {
    const client = await connect(api.url);

    const result = await call(client, "trace_evidence", { chunk_ids: ["chunk-a", "no-such-chunk"] });
    expect(result.isError).toBeFalsy();
    expect(result.structuredContent).toEqual(EVIDENCE_RESPONSE);
    expect(JSON.parse(text(result))).toEqual(EVIDENCE_RESPONSE);
    expect(api.requests[0]).toEqual({
      method: "POST",
      path: "/v1/evidence",
      body: { chunk_ids: ["chunk-a", "no-such-chunk"] },
    });
  });

  it("list_documents wraps the catalog", async () => {
    const client = await connect(api.url);

    const result = await call(client, "list_documents");
    expect(result.structuredContent).toEqual({ documents: DOCUMENTS });
  });

  it("the resource returns the catalog as JSON", async () => {
    const client = await connect(api.url);

    const { contents } = await client.readResource({ uri: DOCUMENTS_URI });
    expect(contents).toHaveLength(1);
    expect(contents[0]?.mimeType).toBe("application/json");
    expect(JSON.parse((contents[0] as { text: string }).text)).toEqual(DOCUMENTS);
  });
});

describe("failures become tool errors", () => {
  it("carries the API's error code and message", async () => {
    api.routes.set("POST /v1/search", () => ({
      status: 500,
      body: { error: { code: "config_missing", message: "GEMINI_API_KEY is not set for the RAG API" } },
    }));
    const client = await connect(api.url);

    const result = await call(client, "search_knowledge", { query: "x" });
    expect(result.isError).toBe(true);
    expect(text(result)).toBe("[config_missing] GEMINI_API_KEY is not set for the RAG API");
  });

  it("tells the agent the RAG API needs to be started", async () => {
    const client = await connect(await unusedUrl());

    for (const name of ["list_documents", "get_chunks", "search_knowledge", "trace_evidence"]) {
      const args =
        name === "get_chunks" || name === "trace_evidence"
          ? { chunk_ids: ["a"] }
          : name === "search_knowledge"
            ? { query: "x" }
            : {};
      const result = await call(client, name, args);
      expect(result.isError).toBe(true);
      expect(text(result)).toMatch(/^\[api_unavailable\] RAG API is not reachable at .*python -m rag_api\.app/);
    }
  });

  it("trace_evidence carries API errors and times out like the other tools", async () => {
    api.routes.set("POST /v1/evidence", () => ({
      status: 503,
      body: { error: { code: "db_unavailable", message: "OperationalError: timeout expired" } },
    }));
    const client = await connect(api.url);

    const failed = await call(client, "trace_evidence", { chunk_ids: ["a"] });
    expect(failed.isError).toBe(true);
    expect(text(failed)).toBe("[db_unavailable] OperationalError: timeout expired");

    api.routes.set("POST /v1/evidence", () => ({ status: 200, body: EVIDENCE_RESPONSE, delayMs: 1_000 }));
    const server = createServer(new RagClient({ baseUrl: api.url, timeoutMs: 150 }));
    const impatient = new Client({ name: "test-client", version: "0.0.0" });
    const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
    await Promise.all([server.connect(serverTransport), impatient.connect(clientTransport)]);

    const timedOut = await call(impatient, "trace_evidence", { chunk_ids: ["a"] });
    expect(timedOut.isError).toBe(true);
    expect(text(timedOut)).toMatch(/^\[api_timeout\]/);
  });

  it("a contract mismatch is an error, not malformed data", async () => {
    api.routes.set("GET /v1/documents", () => ({ status: 200, body: [{ file_name: 3 }] }));
    const client = await connect(api.url);

    const result = await call(client, "list_documents");
    expect(result.isError).toBe(true);
    expect(text(result)).toContain("[invalid_response]");
  });
});
