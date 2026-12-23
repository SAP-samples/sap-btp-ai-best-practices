/**
 * Tests for the authentication behavior of ui/src/services/api.js:
 * no credentials in requests, approuter CSRF token handling, 401
 * session-expiry notification, and the public build's single-use tickets.
 *
 * Run from the repository root:
 *   npm --prefix ui test -- tests/api-auth.test.js
 */
import { describe, expect, it } from "vitest";

import * as api from "../src/services/api.js";
import { ApiError, CSRF_HEADER, csrfFetch, onSessionExpired, request, resetCsrfToken } from "../src/services/api.js";

/**
 * Build a fake fetch that records calls and answers from a queue.
 *
 * @param {Array<{status?: number, headers?: Record<string, string>, body?: string}>} replies Responses in order.
 * @returns {{ fetchImpl: typeof fetch, calls: Array<{url: string, init: RequestInit}> }}
 */
function fakeFetch(replies) {
  const calls = [];
  const fetchImpl = async (url, init) => {
    calls.push({ url, init });
    const reply = replies.shift() || {};
    const status = reply.status || 200;
    const body = status === 204 ? null : reply.body ?? null;
    return new Response(body, { status, headers: reply.headers || {} });
  };
  return { fetchImpl, calls };
}

describe("private build", () => {
  it("exports no API key and sends no X-API-Key header", async () => {
    expect("API_KEY" in api).toBe(false);
    resetCsrfToken();
    const { fetchImpl, calls } = fakeFetch([{}]);
    await csrfFetch("http://127.0.0.1:8000/api/ecns", { method: "GET" }, { fetchImpl, baseUrl: "http://127.0.0.1:8000" });
    const headers = calls[0].init.headers;
    expect(Object.keys(headers).some((name) => name.toLowerCase() === "x-api-key")).toBe(false);
    expect(headers["X-Requested-With"]).toBe("XMLHttpRequest");
  });

  it("behind the approuter fetches a CSRF token once and sends it on every write", async () => {
    resetCsrfToken();
    const { fetchImpl, calls } = fakeFetch([{ headers: { [CSRF_HEADER]: "token-1" } }, {}, {}]);
    await csrfFetch("/api/ecns/a/reassess", { method: "POST" }, { fetchImpl, baseUrl: "" });
    await csrfFetch("/api/history", { method: "DELETE" }, { fetchImpl, baseUrl: "" });
    expect(calls).toHaveLength(3);
    expect(calls[0].url).toBe("/api/me");
    expect(calls[0].init.headers[CSRF_HEADER]).toBe("Fetch");
    expect(calls[1].init.headers[CSRF_HEADER]).toBe("token-1");
    expect(calls[2].init.headers[CSRF_HEADER]).toBe("token-1");
  });

  it("refreshes a stale CSRF token once on 403 Required", async () => {
    resetCsrfToken();
    const { fetchImpl, calls } = fakeFetch([
      { headers: { [CSRF_HEADER]: "old" } },
      { status: 403, headers: { [CSRF_HEADER]: "Required" } },
      { headers: { [CSRF_HEADER]: "new" } },
      {},
    ]);
    const response = await csrfFetch("/api/plant-settings", { method: "PUT" }, { fetchImpl, baseUrl: "" });
    expect(response.status).toBe(200);
    expect(calls).toHaveLength(4);
    expect(calls[3].init.headers[CSRF_HEADER]).toBe("new");
  });

  it("skips CSRF for reads and for direct local development calls", async () => {
    resetCsrfToken();
    const { fetchImpl, calls } = fakeFetch([{}, {}]);
    await csrfFetch("/api/ecns", { method: "GET" }, { fetchImpl, baseUrl: "" });
    await csrfFetch("http://127.0.0.1:8000/api/uploads", { method: "POST" }, { fetchImpl, baseUrl: "http://127.0.0.1:8000" });
    expect(calls).toHaveLength(2);
    expect(calls.every((call) => !(CSRF_HEADER in call.init.headers))).toBe(true);
  });

  it("notifies session-expiry listeners on 401", async () => {
    resetCsrfToken();
    let notified = 0;
    const unsubscribe = onSessionExpired(() => {
      notified += 1;
    });
    const { fetchImpl } = fakeFetch([{ status: 401 }]);
    await csrfFetch("/api/ecns", { method: "GET" }, { fetchImpl, baseUrl: "" });
    unsubscribe();
    expect(notified).toBe(1);
  });

  it("turns a plain-text approuter 401 into an AUTH_REQUIRED ApiError", async () => {
    const original = globalThis.fetch;
    globalThis.fetch = async () => new Response("Unauthorized", { status: 401 });
    try {
      await expect(request("/api/ecns")).rejects.toEqual(
        expect.objectContaining({ status: 401, code: "AUTH_REQUIRED" }),
      );
      await expect(request("/api/ecns")).rejects.toBeInstanceOf(ApiError);
    } finally {
      globalThis.fetch = original;
    }
  });
});

describe("public build", () => {
  it("gives every data call its own single-use ticket", async () => {
    const { fetchImpl, calls } = fakeFetch([
      { status: 204, headers: { [CSRF_HEADER]: "ticket-1" } },
      {},
      { status: 204, headers: { [CSRF_HEADER]: "ticket-2" } },
      {},
    ]);
    const options = { fetchImpl, baseUrl: "", publicMode: true };
    await csrfFetch("/api/ecns?page=2", { method: "GET" }, options);
    await csrfFetch("/api/ecns/a/reassess", { method: "POST" }, options);
    expect(calls).toHaveLength(4);
    expect(calls[0].url).toBe("/api/me");
    expect(calls[0].init.headers[CSRF_HEADER]).toBe("Fetch");
    expect(calls[0].init.headers["X-Operation-Method"]).toBe("GET");
    expect(calls[0].init.headers["X-Operation-Path"]).toBe("/api/ecns");
    expect(calls[1].init.headers[CSRF_HEADER]).toBe("ticket-1");
    expect(calls[2].init.headers["X-Operation-Method"]).toBe("POST");
    expect(calls[2].init.headers["X-Operation-Path"]).toBe("/api/ecns/a/reassess");
    expect(calls[3].init.headers[CSRF_HEADER]).toBe("ticket-2");
  });

  it("needs no ticket for health and identity reads", async () => {
    const { fetchImpl, calls } = fakeFetch([{}, {}]);
    const options = { fetchImpl, baseUrl: "", publicMode: true };
    await csrfFetch("/api/me", { method: "GET" }, options);
    await csrfFetch("/api/health", { method: "GET" }, options);
    expect(calls.map((call) => call.url)).toEqual(["/api/me", "/api/health"]);
    expect(calls[0].init.headers[CSRF_HEADER]).toBeUndefined();
  });

  it("never retries a refused call or ticket", async () => {
    const refused = fakeFetch([{ status: 204, headers: { [CSRF_HEADER]: "ticket-1" } }, { status: 403 }]);
    const response = await csrfFetch("/api/history", { method: "DELETE" }, { fetchImpl: refused.fetchImpl, baseUrl: "", publicMode: true });
    expect(response.status).toBe(403);
    expect(refused.calls).toHaveLength(2);
    const limited = fakeFetch([{ status: 429 }]);
    const quota = await csrfFetch("/api/ecns", { method: "GET" }, { fetchImpl: limited.fetchImpl, baseUrl: "", publicMode: true });
    expect(quota.status).toBe(429);
    expect(limited.calls).toHaveLength(1);
  });

  it("accepts only relative API paths", async () => {
    const { fetchImpl } = fakeFetch([]);
    await expect(
      csrfFetch("https://elsewhere.example/api/x", { method: "GET" }, { fetchImpl, baseUrl: "", publicMode: true }),
    ).rejects.toThrow(/relative API path/);
  });
});
