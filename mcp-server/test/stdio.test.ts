/**
 * Runs the built server as a real child process and checks the stdio contract:
 * every byte on stdout is a JSON-RPC message, and logging lands on stderr.
 */
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { LATEST_PROTOCOL_VERSION } from "@modelcontextprotocol/sdk/types.js";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { startFakeApi, type FakeApi } from "./fakeApi.js";

const ENTRY = fileURLToPath(new URL("../dist/index.js", import.meta.url));

let api: FakeApi;

beforeEach(async () => {
  api = await startFakeApi();
  // One failing route, so the server has an error to log during the session.
  api.routes.set("POST /v1/chunks", () => ({
    status: 503,
    body: { error: { code: "db_unavailable", message: "OperationalError: timeout expired" } },
  }));
});

afterEach(async () => {
  await api.close();
});

interface Session {
  stdout: string;
  stderr: string;
  responses: Map<number, Record<string, unknown>>;
}

/** Send the given requests one at a time, waiting for each response, then close stdin. */
async function runSession(requests: Array<{ method: string; params?: unknown }>): Promise<Session> {
  const child = spawn(process.execPath, [ENTRY], {
    env: { ...process.env, RAG_API_URL: api.url, RAG_API_TIMEOUT_MS: "5000" },
    stdio: ["pipe", "pipe", "pipe"],
  });

  let stdout = "";
  let stderr = "";
  const responses = new Map<number, Record<string, unknown>>();
  const waiters = new Map<number, () => void>();

  child.stderr.setEncoding("utf8").on("data", (chunk: string) => (stderr += chunk));
  child.stdout.setEncoding("utf8").on("data", (chunk: string) => {
    stdout += chunk;
    for (const line of chunk.split("\n")) {
      if (!line.trim()) continue;
      try {
        const message = JSON.parse(line) as { id?: number };
        if (typeof message.id === "number") {
          responses.set(message.id, message);
          waiters.get(message.id)?.();
        }
      } catch {
        // Recorded in stdout and asserted on below.
      }
    }
  });

  const send = (message: unknown) => child.stdin.write(`${JSON.stringify(message)}\n`);
  const exchange = (id: number, method: string, params?: unknown) =>
    new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`no response to ${method}`)), 10_000);
      waiters.set(id, () => {
        clearTimeout(timer);
        resolve();
      });
      send({ jsonrpc: "2.0", id, method, params });
    });

  await exchange(1, "initialize", {
    protocolVersion: LATEST_PROTOCOL_VERSION,
    capabilities: {},
    clientInfo: { name: "stdio-test", version: "0.0.0" },
  });
  send({ jsonrpc: "2.0", method: "notifications/initialized" });
  let id = 2;
  for (const request of requests) await exchange(id++, request.method, request.params);

  child.stdin.end();
  await new Promise((resolve) => child.once("exit", resolve));
  return { stdout, stderr, responses };
}

describe("stdio transport", () => {
  it("built entry point exists (npm test builds first)", () => {
    expect(existsSync(ENTRY)).toBe(true);
  });

  it("writes only JSON-RPC to stdout and logs to stderr", async () => {
    const session = await runSession([
      { method: "tools/list" },
      { method: "tools/call", params: { name: "search_knowledge", arguments: { query: "S_ORG_EXT columns" } } },
      { method: "tools/call", params: { name: "get_chunks", arguments: { chunk_ids: ["chunk-a"] } } },
      { method: "resources/read", params: { uri: "knowledge://documents" } },
      { method: "tools/call", params: { name: "trace_evidence", arguments: { chunk_ids: ["chunk-a"] } } },
    ]);

    const lines = session.stdout.split("\n").filter((line) => line.trim());
    expect(lines.length).toBeGreaterThanOrEqual(6);
    for (const line of lines) {
      const message = JSON.parse(line) as { jsonrpc?: string };
      expect(message.jsonrpc).toBe("2.0");
    }

    const tools = session.responses.get(2)?.result as { tools: Array<{ name: string }> };
    expect(tools.tools.map((tool) => tool.name).sort()).toEqual([
      "get_chunks",
      "list_documents",
      "search_knowledge",
      "trace_evidence",
    ]);
    expect((session.responses.get(3)?.result as { isError?: boolean }).isError).toBeFalsy();
    expect((session.responses.get(4)?.result as { isError?: boolean }).isError).toBe(true);
    expect(session.responses.get(5)?.result).toBeDefined();
    expect((session.responses.get(6)?.result as { isError?: boolean }).isError).toBeFalsy();

    expect(session.stderr).toContain("ready on stdio");
    expect(session.stderr).toContain("get_chunks failed: [db_unavailable]");
    expect(session.stdout).not.toContain("ready on stdio");
  }, 30_000);
});
