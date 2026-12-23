/**
 * HTTP client for the FastAPI backend.
 *
 * Authentication (docs/user-authentication.md): in Cloud Foundry the UI is
 * served by the SAP Application Router (`approuter/`). The approuter signs the
 * user in through SAP BTP (XSUAA), keeps the session in a cookie and adds the
 * user's JWT to every `/api/*` call before forwarding it to the API. The
 * browser never holds a credential: no API key or token is compiled into this
 * bundle.
 *
 * `VITE_API_BASE_URL`:
 * - `""` (empty string, set by deploy.sh) -> same-origin calls via the approuter.
 * - a URL such as `http://127.0.0.1:8000` -> direct calls to a local API
 *   running with `AUTH_MODE=local` (Vite dev server, e2e tests).
 * - unset -> `http://127.0.0.1:8000`.
 *
 * CSRF (private build): the approuter protects state-changing `/api/*` calls.
 * Before the first POST/PUT/PATCH/DELETE the client fetches a token from
 * `GET /api/me` with `X-CSRF-Token: Fetch`, sends it on every write, and
 * refreshes it once when the approuter answers 403 with `X-CSRF-Token: Required`.
 *
 * Public showcase build (`VITE_DEPLOY_TARGET=public`, docs/public-access.md):
 * nobody signs in. Every data call (reads included, except `/api/health` and
 * `/api/me`) first asks the approuter for a single-use ticket bound to its
 * method and path, then sends it once. Anonymous calls are never retried
 * automatically, so a refused ticket is never replayed.
 *
 * Every caller uses {@link request}; its signature is unchanged from the
 * former API-key client, so `ecn-api.js` and `workspace-api.js` need no change.
 */

const env = import.meta.env || {};

// `??` (not `||`) so that an explicit empty string selects same-origin calls.
export const API_BASE_URL = (env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");

/**
 * Sent with every call so the approuter treats it as AJAX and answers 401 on
 * session expiry instead of redirecting to the HTML login page.
 */
export const AJAX_HEADERS = Object.freeze({ "X-Requested-With": "XMLHttpRequest" });

/** HTTP status meaning the sign-in session is missing or expired. */
export const SESSION_EXPIRED_STATUS = 401;

/** Approuter endpoint that ends the BTP session (approuter/xs-app.json). */
export const LOGOUT_PATH = "/do/logout";

/** Header used by the SAP approuter CSRF protection and the public tickets. */
export const CSRF_HEADER = "X-CSRF-Token";

/** Lightest authenticated GET route, used to fetch a CSRF token or a ticket. */
export const CSRF_TOKEN_PATH = "/api/me";

const SAFE_METHODS = new Set(["GET", "HEAD", "OPTIONS"]);

/** True in the public showcase build (set by `./deploy.sh public`). */
export const PUBLIC_DEPLOYMENT = env.VITE_DEPLOY_TARGET === "public";

/**
 * Calls the public approuter forwards without a ticket. Keep in sync with
 * `FREE_READS` in approuter/public-guard.js.
 */
export const TICKET_FREE_READS = Object.freeze(["/api/health", "/api/me"]);

/** Cached CSRF token for this page; null until the first write call. */
let csrfToken = null;

/** Listeners notified whenever an API response comes back with 401. */
const sessionExpiredListeners = new Set();

/** A safe HTTP error whose fields mirror the API ErrorResponse contract. */
export class ApiError extends Error {
  /** Create an API error from the response status and safe server envelope. */
  constructor(status, code, message, details = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

/**
 * True when the page is served behind the approuter (same-origin `/api/*` calls).
 *
 * @param {string} [baseUrl] API base URL.
 * @returns {boolean} Whether calls go through the approuter.
 */
export function behindApprouter(baseUrl = API_BASE_URL) {
  return baseUrl === "";
}

/**
 * Decide whether a request must carry the approuter CSRF token.
 *
 * @param {string} [method] HTTP method.
 * @param {string} [baseUrl] API base URL.
 * @returns {boolean} True for write methods behind the approuter.
 */
export function needsCsrfToken(method, baseUrl = API_BASE_URL) {
  return behindApprouter(baseUrl) && !SAFE_METHODS.has((method || "GET").toUpperCase());
}

/**
 * Subscribe to 401 session-expiry events.
 *
 * @param {() => void} listener Called on every 401 response.
 * @returns {() => void} Unsubscribe function.
 */
export function onSessionExpired(listener) {
  sessionExpiredListeners.add(listener);
  return () => sessionExpiredListeners.delete(listener);
}

/** Notify every session-expiry listener. */
function notifySessionExpired() {
  for (const listener of sessionExpiredListeners) {
    listener();
  }
}

/** Forget the cached CSRF token (used by unit tests). */
export function resetCsrfToken() {
  csrfToken = null;
}

/**
 * Fetch a fresh approuter CSRF token for the current session.
 *
 * @param {typeof fetch} fetchImpl Fetch implementation.
 * @param {string} baseUrl API base URL ("" behind the approuter).
 * @returns {Promise<string | null>} The token, or null when none was returned.
 */
async function fetchCsrfToken(fetchImpl, baseUrl) {
  const response = await fetchImpl(`${baseUrl}${CSRF_TOKEN_PATH}`, {
    method: "GET",
    headers: { ...AJAX_HEADERS, [CSRF_HEADER]: "Fetch" },
  });
  return response.headers.get(CSRF_HEADER);
}

/**
 * Return fetch options with the CSRF token (or ticket) header added.
 *
 * @param {RequestInit} init Fetch options with a plain-object `headers`.
 * @param {string | null} token Token to send; unchanged options when empty.
 * @returns {RequestInit} New fetch options.
 */
function withCsrfToken(init, token) {
  if (!token) return init;
  return { ...init, headers: { ...(init.headers || {}), [CSRF_HEADER]: token } };
}

/**
 * Send one call of the public build with a fresh single-use ticket.
 *
 * @param {string} url Same-origin URL starting with `/api/`.
 * @param {RequestInit} init Fetch options (AJAX header already added).
 * @param {typeof fetch} fetchImpl Fetch implementation.
 * @returns {Promise<Response>} The API response, or the refused ticket response (403/429).
 * @throws {Error} When the URL is not a relative API path or no ticket is returned.
 */
async function publicFetch(url, init, fetchImpl) {
  const method = (init.method || "GET").toUpperCase();
  const path = url.split("?")[0];
  if (!path.startsWith("/api/") || path.includes("\\") || path.includes("#")) {
    throw new Error("Expected a relative API path");
  }
  if (method === "GET" && TICKET_FREE_READS.includes(path)) {
    return fetchImpl(url, init);
  }
  const grant = await fetchImpl(CSRF_TOKEN_PATH, {
    method: "GET",
    cache: "no-store",
    redirect: "error",
    signal: init.signal,
    headers: {
      ...AJAX_HEADERS,
      [CSRF_HEADER]: "Fetch",
      "X-Operation-Method": method,
      "X-Operation-Path": path,
    },
  });
  if (!grant.ok) return grant;
  const ticket = grant.headers.get(CSRF_HEADER);
  if (!ticket) {
    throw new Error("Missing request ticket. Reload the application.");
  }
  return fetchImpl(url, { ...withCsrfToken(init, ticket), redirect: "error", cache: "no-store" });
}

/**
 * `fetch` wrapper that adds the AJAX header and handles approuter CSRF tokens
 * (private build) or single-use tickets (public build).
 *
 * @param {string} url Absolute or same-origin URL.
 * @param {RequestInit} init Fetch options; `headers` must be a plain object.
 * @param {{ fetchImpl?: typeof fetch, baseUrl?: string, publicMode?: boolean }} [options]
 *   Test hooks; `publicMode` defaults to the build target.
 * @returns {Promise<Response>} Raw response (401 also notifies listeners).
 */
export async function csrfFetch(url, init = {}, options = {}) {
  const { fetchImpl = fetch, baseUrl = API_BASE_URL, publicMode = PUBLIC_DEPLOYMENT } = options;
  const prepared = { ...init, headers: { ...AJAX_HEADERS, ...(init.headers || {}) } };
  let response;
  if (publicMode && behindApprouter(baseUrl)) {
    response = await publicFetch(url, prepared, fetchImpl);
  } else if (!needsCsrfToken(prepared.method, baseUrl)) {
    response = await fetchImpl(url, prepared);
  } else {
    csrfToken ??= await fetchCsrfToken(fetchImpl, baseUrl);
    response = await fetchImpl(url, withCsrfToken(prepared, csrfToken));
    if (response.status === 403 && response.headers.get(CSRF_HEADER)?.toLowerCase() === "required") {
      // The cached token belonged to an earlier session: refresh once and retry.
      csrfToken = await fetchCsrfToken(fetchImpl, baseUrl);
      response = await fetchImpl(url, withCsrfToken(prepared, csrfToken));
    }
  }
  if (response.status === SESSION_EXPIRED_STATUS) {
    notifySessionExpired();
  }
  return response;
}

/**
 * Parse a response body as JSON without throwing on empty or non-JSON bodies
 * (the approuter answers some errors with plain text or HTML).
 *
 * @param {Response} response Fetch response.
 * @returns {Promise<object | null>} Parsed JSON, `null` for an empty body, or `{ raw }`.
 */
async function parseJsonBody(response) {
  const text = await response.text();
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return { raw: text };
  }
}

/**
 * Build the client error for a non-2xx response.
 *
 * @param {Response} response Fetch response.
 * @param {object | null} payload Parsed body.
 * @returns {ApiError} Error carrying the server envelope, or a safe fallback.
 */
function errorFor(response, payload) {
  if (response.status === SESSION_EXPIRED_STATUS && !payload?.code) {
    return new ApiError(401, "AUTH_REQUIRED", "Your session has expired. Reload the page to sign in again.");
  }
  return new ApiError(
    response.status,
    payload?.code || "HTTP_ERROR",
    payload?.message || `Request failed with status ${response.status}`,
    payload?.details ?? null,
  );
}

/**
 * Call one API endpoint with JSON/FormData-aware headers and abort support.
 *
 * @param {string} endpoint Path starting with "/api/", including any query string.
 * @param {{ method?: string, body?: unknown, headers?: HeadersInit,
 *   signal?: AbortSignal, responseType?: "json" | "blob" }} [options]
 * @returns {Promise<any>} Parsed JSON (or a Blob for `responseType: "blob"`).
 * @throws {ApiError} With the server's `code`, `message` and `details` for non-2xx responses.
 */
export async function request(
  endpoint,
  { method = "GET", body = null, headers = {}, signal = undefined, responseType = "json" } = {},
) {
  const requestHeaders = Object.fromEntries(new Headers(headers).entries());
  let requestBody = body;
  if (body !== null && !(body instanceof FormData)) {
    requestHeaders["Content-Type"] = "application/json";
    requestBody = JSON.stringify(body);
  }

  const response = await csrfFetch(`${API_BASE_URL}${endpoint}`, {
    method,
    headers: requestHeaders,
    body: requestBody,
    signal,
  });
  if (response.ok && responseType === "blob") return response.blob();
  const payload = await parseJsonBody(response);
  if (!response.ok) {
    throw errorFor(response, payload);
  }
  return payload;
}

/**
 * Return the signed-in user for the shell header.
 *
 * @param {{ signal?: AbortSignal }} [options] Optional cancellation.
 * @returns {Promise<{ user_id: string, display_name: string, email: string | null,
 *   sign_in_required: boolean }>} Identity reported by `GET /api/me`.
 */
export function getCurrentUser({ signal } = {}) {
  return request(CSRF_TOKEN_PATH, { signal });
}
