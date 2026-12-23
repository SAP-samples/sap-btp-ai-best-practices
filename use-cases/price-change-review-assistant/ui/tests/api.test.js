/**
 * Tests for ui/src/services/api.js: no credentials in requests, approuter
 * CSRF token handling, and 401 session-expiry notification.
 *
 * Run from the repository root:
 *   npm --prefix ui test
 */
import test from "node:test";
import assert from "node:assert/strict";

import * as api from "../src/services/api.js";
import { CSRF_HEADER, csrfFetch, onSessionExpired, resetCsrfToken } from "../src/services/api.js";

/**
 * Build a fake fetch that records calls and answers from a queue.
 *
 * @param {Array<{status?: number, headers?: Record<string, string>}>} replies Responses in order.
 * @returns {{ fetchImpl: typeof fetch, calls: Array<{url: string, init: RequestInit}> }}
 */
function fakeFetch(replies) {
  const calls = [];
  const fetchImpl = async (url, init) => {
    calls.push({ url, init });
    const reply = replies.shift() || {};
    return new Response(null, { status: reply.status || 200, headers: reply.headers || {} });
  };
  return { fetchImpl, calls };
}

test("the module exports no API key and sends no X-API-Key header", async () => {
  assert.equal("API_KEY" in api, false);
  resetCsrfToken();
  const { fetchImpl, calls } = fakeFetch([{}]);
  await csrfFetch("http://127.0.0.1:8000/api/price-change-drafts", { method: "GET" }, { fetchImpl, baseUrl: "http://127.0.0.1:8000" });
  const headers = calls[0].init.headers;
  assert.equal(Object.keys(headers).some((name) => name.toLowerCase() === "x-api-key"), false);
  assert.equal(headers["X-Requested-With"], "XMLHttpRequest");
});

test("behind the approuter a write call fetches and sends a CSRF token once", async () => {
  resetCsrfToken();
  const { fetchImpl, calls } = fakeFetch([
    { headers: { [CSRF_HEADER]: "token-1" } },
    {},
    {}
  ]);
  await csrfFetch("/api/price-change-drafts/d1/approve", { method: "POST" }, { fetchImpl, baseUrl: "" });
  await csrfFetch("/api/price-change-drafts/d2/reject", { method: "POST" }, { fetchImpl, baseUrl: "" });
  assert.equal(calls.length, 3);
  assert.equal(calls[0].url, "/api/me");
  assert.equal(calls[0].init.headers[CSRF_HEADER], "Fetch");
  assert.equal(calls[1].init.headers[CSRF_HEADER], "token-1");
  assert.equal(calls[2].init.headers[CSRF_HEADER], "token-1");
});

test("a stale CSRF token is refreshed once on 403 Required", async () => {
  resetCsrfToken();
  const { fetchImpl, calls } = fakeFetch([
    { headers: { [CSRF_HEADER]: "old" } },
    { status: 403, headers: { [CSRF_HEADER]: "Required" } },
    { headers: { [CSRF_HEADER]: "new" } },
    {}
  ]);
  const response = await csrfFetch("/api/price-change-drafts/d1", { method: "PATCH" }, { fetchImpl, baseUrl: "" });
  assert.equal(response.status, 200);
  assert.equal(calls.length, 4);
  assert.equal(calls[3].init.headers[CSRF_HEADER], "new");
});

test("read calls and local development calls skip CSRF", async () => {
  resetCsrfToken();
  const { fetchImpl, calls } = fakeFetch([{}, {}]);
  await csrfFetch("/api/price-change-drafts", { method: "GET" }, { fetchImpl, baseUrl: "" });
  await csrfFetch("http://127.0.0.1:8000/api/emails/manual", { method: "POST" }, { fetchImpl, baseUrl: "http://127.0.0.1:8000" });
  assert.equal(calls.length, 2);
  assert.equal(calls.every((call) => !(CSRF_HEADER in call.init.headers)), true);
});

test("a 401 response notifies session-expiry listeners", async () => {
  resetCsrfToken();
  let notified = 0;
  const unsubscribe = onSessionExpired(() => {
    notified += 1;
  });
  const { fetchImpl } = fakeFetch([{ status: 401 }]);
  await csrfFetch("/api/price-change-drafts", { method: "GET" }, { fetchImpl, baseUrl: "" });
  unsubscribe();
  assert.equal(notified, 1);
});

test("public build: every data call uses its own single-use ticket", async () => {
  const { fetchImpl, calls } = fakeFetch([
    { status: 204, headers: { [CSRF_HEADER]: "ticket-1" } },
    {},
    { status: 204, headers: { [CSRF_HEADER]: "ticket-2" } },
    {}
  ]);
  const options = { fetchImpl, baseUrl: "", publicMode: true };
  await csrfFetch("/api/price-change-drafts?status=pending", { method: "GET" }, options);
  await csrfFetch("/api/price-change-drafts/d1/approve", { method: "POST" }, options);
  assert.equal(calls.length, 4);
  assert.equal(calls[0].url, "/api/me");
  assert.equal(calls[0].init.headers[CSRF_HEADER], "Fetch");
  assert.equal(calls[0].init.headers["X-Operation-Method"], "GET");
  assert.equal(calls[0].init.headers["X-Operation-Path"], "/api/price-change-drafts");
  assert.equal(calls[1].init.headers[CSRF_HEADER], "ticket-1");
  assert.equal(calls[2].init.headers["X-Operation-Method"], "POST");
  assert.equal(calls[2].init.headers["X-Operation-Path"], "/api/price-change-drafts/d1/approve");
  assert.equal(calls[3].init.headers[CSRF_HEADER], "ticket-2");
});

test("public build: health and identity reads need no ticket", async () => {
  const { fetchImpl, calls } = fakeFetch([{}, {}]);
  const options = { fetchImpl, baseUrl: "", publicMode: true };
  await csrfFetch("/api/me", { method: "GET" }, options);
  await csrfFetch("/api/health", { method: "GET" }, options);
  assert.deepEqual(calls.map((call) => call.url), ["/api/me", "/api/health"]);
  assert.equal(calls[0].init.headers[CSRF_HEADER], undefined);
});

test("public build: a refused call or ticket is never retried", async () => {
  const refused = fakeFetch([{ status: 204, headers: { [CSRF_HEADER]: "ticket-1" } }, { status: 403 }]);
  const response = await csrfFetch("/api/price-change-history", { method: "DELETE" }, { fetchImpl: refused.fetchImpl, baseUrl: "", publicMode: true });
  assert.equal(response.status, 403);
  assert.equal(refused.calls.length, 2);
  const limited = fakeFetch([{ status: 429 }]);
  const quota = await csrfFetch("/api/price-change-drafts", { method: "GET" }, { fetchImpl: limited.fetchImpl, baseUrl: "", publicMode: true });
  assert.equal(quota.status, 429);
  assert.equal(limited.calls.length, 1);
});

test("public build: only relative API paths are accepted", async () => {
  const { fetchImpl } = fakeFetch([]);
  await assert.rejects(
    csrfFetch("https://elsewhere.example/api/x", { method: "GET" }, { fetchImpl, baseUrl: "", publicMode: true }),
    /relative API path/
  );
});
