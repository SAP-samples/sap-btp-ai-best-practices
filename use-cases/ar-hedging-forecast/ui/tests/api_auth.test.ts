/**
 * HTTP client authentication, CSRF token lifecycle and 401 session-expiry tests.
 *
 * Run from ui/:
 *   npm test
 */
import test from "node:test";
import assert from "node:assert/strict";
import {
  AJAX_HEADERS,
  ApiError,
  behindApprouter,
  COMPANY_CODE_HEADER,
  CSRF_HEADER,
  CSRF_TOKEN_PATH,
  csrfFetch,
  DEMO_ROLE_HEADER,
  needsCsrfToken,
  onSessionExpired,
  request,
  resetCsrfToken,
  setActiveRoleHeader,
  setCompanyCodeHeader
} from "../src/services/api.ts";

test("empty base URL indicates same-origin calls behind the approuter", () => {
  assert.equal(behindApprouter(""), true);
  assert.equal(behindApprouter("http://127.0.0.1:8000"), false);
});

test("needsCsrfToken applies only to state-changing calls behind the approuter", () => {
  assert.equal(needsCsrfToken("GET", ""), false);
  assert.equal(needsCsrfToken("HEAD", ""), false);
  assert.equal(needsCsrfToken("POST", ""), true);
  assert.equal(needsCsrfToken("DELETE", ""), true);
  assert.equal(needsCsrfToken("POST", "http://127.0.0.1:8000"), false);
});

test("request sends X-Requested-With and never sends X-API-Key", async () => {
  const originalFetch = globalThis.fetch;
  let capturedHeaders: Record<string, string> = {};

  globalThis.fetch = (async (_url: RequestInfo | URL, init?: RequestInit) => {
    capturedHeaders = (init?.headers as Record<string, string>) || {};
    return new Response(JSON.stringify({ status: "healthy" }), { status: 200 });
  }) as typeof fetch;

  try {
    const result = await request<{ status: string }>("/api/health");
    assert.deepEqual(result, { status: "healthy" });
    assert.equal(capturedHeaders["X-Requested-With"], AJAX_HEADERS["X-Requested-With"]);
    assert.equal("X-API-Key" in capturedHeaders, false);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("csrfFetch fetches, caches, and refreshes the CSRF token once on 403 Required", async () => {
  resetCsrfToken();
  const calls: Array<{ url: string; method: string; csrf: string | null }> = [];
  let tokenCounter = 0;
  let postAttempts = 0;

  const fakeFetch = (async (url: RequestInfo | URL, init?: RequestInit) => {
    const headers = (init?.headers as Record<string, string>) || {};
    const method = (init?.method || "GET").toUpperCase();
    const csrf = headers[CSRF_HEADER] ?? null;
    calls.push({ url: String(url), method, csrf });

    if (method === "GET" && String(url) === CSRF_TOKEN_PATH && csrf === "Fetch") {
      tokenCounter += 1;
      return new Response("{}", {
        status: 200,
        headers: { [CSRF_HEADER]: `token-${tokenCounter}` }
      });
    }

    postAttempts += 1;
    // Reject the second POST with a stale-token 403 so csrfFetch must refresh once.
    if (postAttempts === 2) {
      return new Response("Forbidden", {
        status: 403,
        headers: { [CSRF_HEADER]: "Required" }
      });
    }
    return new Response(JSON.stringify({ ok: true }), { status: 200 });
  }) as typeof fetch;

  // 1st POST: fetches token-1 and sends it.
  const first = await csrfFetch("/api/llm-demo/chat", { method: "POST" }, { fetchImpl: fakeFetch, baseUrl: "" });
  assert.equal(first.status, 200);

  // 2nd POST: reuses token-1, receives 403 Required, fetches token-2, retries and succeeds.
  const second = await csrfFetch("/api/llm-demo/chat", { method: "POST" }, { fetchImpl: fakeFetch, baseUrl: "" });
  assert.equal(second.status, 200);

  assert.deepEqual(calls, [
    { url: "/api/me", method: "GET", csrf: "Fetch" },
    { url: "/api/llm-demo/chat", method: "POST", csrf: "token-1" },
    { url: "/api/llm-demo/chat", method: "POST", csrf: "token-1" },
    { url: "/api/me", method: "GET", csrf: "Fetch" },
    { url: "/api/llm-demo/chat", method: "POST", csrf: "token-2" }
  ]);
  resetCsrfToken();
});

test("HTTP 401 notifies session-expired listeners and throws ApiError(401)", async () => {
  const originalFetch = globalThis.fetch;
  let expiredCount = 0;
  const unsubscribe = onSessionExpired(() => {
    expiredCount += 1;
  });

  globalThis.fetch = (async () =>
    new Response(JSON.stringify({ detail: "Sign-in required" }), { status: 401 })) as typeof fetch;

  try {
    await assert.rejects(
      () => request("/api/me"),
      (err: unknown) => err instanceof ApiError && err.status === 401 && err.detail === "Sign-in required"
    );
    assert.equal(expiredCount, 1);
  } finally {
    unsubscribe();
    globalThis.fetch = originalFetch;
  }
});

test("setActiveRoleHeader forwards X-Demo-Role on subsequent API requests", async () => {
  const originalFetch = globalThis.fetch;
  let captured: Record<string, string> = {};

  globalThis.fetch = (async (_url: RequestInfo | URL, init?: RequestInit) => {
    captured = (init?.headers as Record<string, string>) || {};
    return new Response(JSON.stringify({ ok: true }), { status: 200 });
  }) as typeof fetch;

  try {
    setActiveRoleHeader("hedge_manager");
    await request("/api/cycles");
    assert.equal(captured[DEMO_ROLE_HEADER], "hedge_manager");
  } finally {
    setActiveRoleHeader(null);
    globalThis.fetch = originalFetch;
  }
});

test("X-Company-Code is sent only while a company code is selected", async () => {
  const originalFetch = globalThis.fetch;
  const seen: Array<string | undefined> = [];
  globalThis.fetch = (async (_url: RequestInfo | URL, init?: RequestInit) => {
    seen.push(((init?.headers as Record<string, string>) || {})[COMPANY_CODE_HEADER]);
    return new Response("{}", { status: 200 });
  }) as typeof fetch;

  try {
    setCompanyCodeHeader("DEMO");
    await request("/api/cycles");
    setCompanyCodeHeader(null);
    await request("/api/cycles");
    assert.deepEqual(seen, ["DEMO", undefined]);
  } finally {
    setCompanyCodeHeader(null);
    globalThis.fetch = originalFetch;
  }
});
