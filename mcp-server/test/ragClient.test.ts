import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { RagApiError, RagClient } from "../src/ragClient.js";
import {
  CHUNKS_RESPONSE,
  DOCUMENTS,
  EVIDENCE_RESPONSE,
  HEALTH,
  SEARCH_RESPONSE,
  startFakeApi,
  unusedUrl,
  type FakeApi,
} from "./fakeApi.js";

let api: FakeApi;
let client: RagClient;

beforeEach(async () => {
  api = await startFakeApi();
  client = new RagClient({ baseUrl: `${api.url}/`, timeoutMs: 2_000 });
});

afterEach(async () => {
  await api.close();
});

async function rejection(promise: Promise<unknown>): Promise<RagApiError> {
  const error = await promise.then(
    () => {
      throw new Error("expected the call to fail");
    },
    (reason: unknown) => reason,
  );
  expect(error).toBeInstanceOf(RagApiError);
  return error as RagApiError;
}

describe("successful responses", () => {
  it("posts search parameters and returns the parsed response", async () => {
    const response = await client.search({ query: "S_ORG_EXT columns", top_k: 3, file_name: "a.pdf" });

    expect(response).toEqual(SEARCH_RESPONSE);
    expect(api.requests).toEqual([
      { method: "POST", path: "/v1/search", body: { query: "S_ORG_EXT columns", top_k: 3, file_name: "a.pdf" } },
    ]);
  });

  it("posts chunk ids", async () => {
    expect(await client.getChunks(["chunk-a", "no-such-chunk"])).toEqual(CHUNKS_RESPONSE);
    expect(api.requests[0]).toEqual({
      method: "POST",
      path: "/v1/chunks",
      body: { chunk_ids: ["chunk-a", "no-such-chunk"] },
    });
  });

  it("posts evidence chunk ids and returns provenance with attributed neighbours", async () => {
    const response = await client.traceEvidence(["chunk-a", "no-such-chunk"]);

    expect(response).toEqual(EVIDENCE_RESPONSE);
    expect(response.missing).toEqual(["no-such-chunk"]);
    expect(response.evidence[0]?.previous).toMatchObject({ chunk_id: "chunk-prev", page_number: 239 });
    expect(api.requests[0]).toEqual({
      method: "POST",
      path: "/v1/evidence",
      body: { chunk_ids: ["chunk-a", "no-such-chunk"] },
    });
  });

  it("accepts a first or last chunk with no neighbour on one side", async () => {
    const [item] = EVIDENCE_RESPONSE.evidence;
    api.routes.set("POST /v1/evidence", () => ({
      status: 200,
      body: { evidence: [{ ...item, previous: null }], missing: [] },
    }));

    const response = await client.traceEvidence(["chunk-a"]);
    expect(response.evidence[0]?.previous).toBeNull();
  });

  it("gets the document catalog and health without a body", async () => {
    expect(await client.listDocuments()).toEqual(DOCUMENTS);
    expect(await client.health()).toEqual(HEALTH);
    expect(api.requests.map((r) => [r.method, r.path, r.body])).toEqual([
      ["GET", "/v1/documents", undefined],
      ["GET", "/v1/health", undefined],
    ]);
  });
});

describe("API error handling", () => {
  it("surfaces the API's structured error code, message, and status", async () => {
    api.routes.set("GET /v1/documents", () => ({
      status: 503,
      body: { error: { code: "db_unavailable", message: "OperationalError: timeout expired" } },
    }));

    const error = await rejection(client.listDocuments());
    expect(error.code).toBe("db_unavailable");
    expect(error.status).toBe(503);
    expect(error.message).toBe("OperationalError: timeout expired");
  });

  it("passes validation errors through", async () => {
    api.routes.set("POST /v1/search", () => ({
      status: 422,
      body: { error: { code: "validation_error", message: "top_k: Input should be less than or equal to 20" } },
    }));

    const error = await rejection(client.search({ query: "x", top_k: 99 }));
    expect(error.code).toBe("validation_error");
    expect(error.status).toBe(422);
  });

  it("reports an unstructured failure as api_error", async () => {
    api.routes.set("GET /v1/documents", () => ({ status: 500, raw: "Internal Server Error" }));

    const error = await rejection(client.listDocuments());
    expect(error.code).toBe("api_error");
    expect(error.message).toContain("HTTP 500");
  });

  it("rejects a response that breaks the contract", async () => {
    api.routes.set("POST /v1/chunks", () => ({ status: 200, body: { chunks: [{ chunk_id: 7 }], missing: [] } }));

    const error = await rejection(client.getChunks(["chunk-a"]));
    expect(error.code).toBe("invalid_response");
    expect(error.message).toContain("does not match the expected contract");
  });

  it("rejects evidence whose neighbour lacks its own id", async () => {
    const [item] = EVIDENCE_RESPONSE.evidence;
    api.routes.set("POST /v1/evidence", () => ({
      status: 200,
      body: { evidence: [{ ...item, next: { page_number: 240, content: "anonymous text" } }], missing: [] },
    }));

    const error = await rejection(client.traceEvidence(["chunk-a"]));
    expect(error.code).toBe("invalid_response");
  });

  it("surfaces evidence validation errors from the API", async () => {
    api.routes.set("POST /v1/evidence", () => ({
      status: 422,
      body: { error: { code: "validation_error", message: "chunk_ids: List should have at most 20 items" } },
    }));

    const error = await rejection(client.traceEvidence(["a"]));
    expect(error.code).toBe("validation_error");
    expect(error.status).toBe(422);
  });
});

describe("API unavailable", () => {
  it("explains that the RAG API must be started", async () => {
    const down = new RagClient({ baseUrl: await unusedUrl(), timeoutMs: 2_000 });

    const error = await rejection(down.listDocuments());
    expect(error.code).toBe("api_unavailable");
    expect(error.message).toContain("not reachable");
    expect(error.message).toContain("ECONNREFUSED");
    expect(error.message).toContain("python -m rag_api.app");
  });

  it("times out a request that never completes", async () => {
    api.routes.set("POST /v1/search", () => ({ status: 200, body: SEARCH_RESPONSE, delayMs: 1_000 }));
    const impatient = new RagClient({ baseUrl: api.url, timeoutMs: 150 });

    const error = await rejection(impatient.search({ query: "x" }));
    expect(error.code).toBe("api_timeout");
    expect(error.message).toContain("did not respond within 0.15s");
  });

  it("times out an evidence request and explains an unavailable API", async () => {
    api.routes.set("POST /v1/evidence", () => ({ status: 200, body: EVIDENCE_RESPONSE, delayMs: 1_000 }));
    const impatient = new RagClient({ baseUrl: api.url, timeoutMs: 150 });
    expect((await rejection(impatient.traceEvidence(["a"]))).code).toBe("api_timeout");

    const down = new RagClient({ baseUrl: await unusedUrl(), timeoutMs: 2_000 });
    const error = await rejection(down.traceEvidence(["a"]));
    expect(error.code).toBe("api_unavailable");
    expect(error.message).toContain("python -m rag_api.app");
  });
});
