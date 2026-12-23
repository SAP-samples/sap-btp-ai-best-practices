/**
 * HTTP transport for the FastAPI backend (used by src/services/api.js).
 *
 * Authentication (see docs/user-authentication.md): in Cloud Foundry the UI is
 * served by the SAP Application Router (`approuter/`). The approuter signs the
 * user in through SAP BTP (XSUAA), keeps the session in a cookie and adds the
 * user's JWT to every `/api/*` call before forwarding it to the API. The
 * browser therefore never holds a credential: no API key or token is compiled
 * into this bundle.
 *
 * `VITE_API_BASE_URL`:
 * - `""` (empty string, set by deploy.sh) -> same-origin calls via the approuter.
 * - unset -> `http://127.0.0.1:8000` for local development (API with AUTH_MODE=local).
 *
 * CSRF: the approuter protects state-changing `/api/*` calls. Before the first
 * POST/PUT/PATCH/DELETE, the client fetches a token from `GET /api/me` with
 * `X-CSRF-Token: Fetch`, sends it on every write, and refreshes it once when the
 * approuter answers 403 with `X-CSRF-Token: Required`.
 *
 * Public showcase build (`VITE_DEPLOY_TARGET=public`, docs/public-access.md):
 * nobody signs in. Every data call (reads included, except `/api/health` and
 * `/api/me`) first asks the approuter for a single-use ticket bound to its
 * method and path, then sends it once. Anonymous calls are never retried
 * automatically, so a refused ticket is never replayed.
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

/** Header used by the SAP approuter CSRF protection. */
export const CSRF_HEADER = "X-CSRF-Token";

/** Lightest authenticated GET route, used to fetch a CSRF token. */
export const CSRF_TOKEN_PATH = "/api/me";

const SAFE_METHODS = new Set(["GET", "HEAD", "OPTIONS"]);

/** True in the public showcase build (set by `./deploy.sh public`). */
export const PUBLIC_DEPLOYMENT = env.VITE_DEPLOY_TARGET === "public";

/** Calls the public approuter forwards without a ticket (approuter/public-guard.js). */
export const TICKET_FREE_READS = Object.freeze(["/api/health", "/api/me"]);

/** Cached CSRF token for this page; null until the first write call. */
let csrfToken = null;

/** Listeners notified whenever an API response comes back with 401. */
const sessionExpiredListeners = new Set();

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

/** Call every registered 401 listener. */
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
 * Ask the approuter for a CSRF token.
 *
 * @param {typeof fetch} fetchImpl Fetch implementation.
 * @param {string} baseUrl API base URL.
 * @returns {Promise<string|null>} Token from the `X-CSRF-Token` response header.
 */
async function fetchCsrfToken(fetchImpl, baseUrl) {
  const response = await fetchImpl(`${baseUrl}${CSRF_TOKEN_PATH}`, {
    method: "GET",
    headers: { ...AJAX_HEADERS, [CSRF_HEADER]: "Fetch" }
  });
  return response.headers.get(CSRF_HEADER);
}

/**
 * Return fetch options with the CSRF token (or public ticket) header added.
 *
 * @param {RequestInit} init Fetch options.
 * @param {string|null} token Token to send; options are returned unchanged when empty.
 * @returns {RequestInit} Options with the header.
 */
function withCsrfToken(init, token) {
  if (!token) return init;
  return { ...init, headers: { ...(init.headers || {}), [CSRF_HEADER]: token } };
}

/**
 * Send one call of the public build with a fresh single-use ticket.
 *
 * @param {string} url Same-origin URL starting with `/api/`.
 * @param {RequestInit} request Fetch options (AJAX header already added).
 * @param {typeof fetch} fetchImpl Fetch implementation.
 * @returns {Promise<Response>} The API response, or the refused ticket response (403/429).
 * @throws {Error} When the URL is not a relative API path or no ticket is returned.
 */
async function publicFetch(url, request, fetchImpl) {
  const method = (request.method || "GET").toUpperCase();
  const path = url.split("?")[0];
  if (!path.startsWith("/api/") || path.includes("\\") || path.includes("#")) {
    throw new Error("Expected a relative API path");
  }
  if (method === "GET" && TICKET_FREE_READS.includes(path)) {
    return fetchImpl(url, request);
  }
  const grant = await fetchImpl(CSRF_TOKEN_PATH, {
    method: "GET",
    cache: "no-store",
    redirect: "error",
    headers: {
      ...AJAX_HEADERS,
      [CSRF_HEADER]: "Fetch",
      "X-Operation-Method": method,
      "X-Operation-Path": path
    }
  });
  if (!grant.ok) return grant;
  const ticket = grant.headers.get(CSRF_HEADER);
  if (!ticket) {
    throw new Error("Missing request ticket. Reload the application.");
  }
  return fetchImpl(url, { ...withCsrfToken(request, ticket), redirect: "error", cache: "no-store" });
}

/**
 * `fetch` wrapper that adds the AJAX header and handles approuter CSRF tokens
 * (private build) or single-use tickets (public build).
 *
 * @param {string} url Absolute or same-origin URL.
 * @param {RequestInit} init Fetch options.
 * @param {{ fetchImpl?: typeof fetch, baseUrl?: string, publicMode?: boolean }} [options]
 *   Test hooks; `publicMode` defaults to the build target.
 * @returns {Promise<Response>} Raw response (401 also notifies listeners).
 */
export async function csrfFetch(url, init = {}, options = {}) {
  const { fetchImpl = fetch, baseUrl = API_BASE_URL, publicMode = PUBLIC_DEPLOYMENT } = options;
  const request = { ...init, headers: { ...AJAX_HEADERS, ...(init.headers || {}) } };
  let response;
  if (publicMode && behindApprouter(baseUrl)) {
    response = await publicFetch(url, request, fetchImpl);
  } else if (!needsCsrfToken(request.method, baseUrl)) {
    response = await fetchImpl(url, request);
  } else {
    csrfToken ??= await fetchCsrfToken(fetchImpl, baseUrl);
    response = await fetchImpl(url, withCsrfToken(request, csrfToken));
    if (response.status === 403 && response.headers.get(CSRF_HEADER)?.toLowerCase() === "required") {
      // The cached token belonged to an earlier session: refresh once and retry.
      csrfToken = await fetchCsrfToken(fetchImpl, baseUrl);
      response = await fetchImpl(url, withCsrfToken(request, csrfToken));
    }
  }
  if (response.status === SESSION_EXPIRED_STATUS) {
    notifySessionExpired();
  }
  return response;
}

/**
 * Parse a fetch response body as JSON without throwing on empty/plain-text bodies.
 *
 * @param {Response} response Fetch response.
 * @returns {Promise<object>} Parsed JSON object or fallback payload.
 */
async function parseJsonResponse(response) {
  const text = await response.text();
  if (!text) {
    return {};
  }
  try {
    return JSON.parse(text);
  } catch {
    return { raw: text };
  }
}

/**
 * Build an Error that preserves structured API failure details.
 *
 * @param {Response} response Fetch response.
 * @param {object} payload Parsed error payload.
 * @returns {Error & { status?: number, payload?: object, detail?: unknown }} Request error.
 */
function buildRequestError(response, payload) {
  const detail = payload?.detail;
  const message =
    detail && typeof detail === "object" && detail.message
      ? detail.message
      : typeof detail === "string" && detail
        ? detail
        : `HTTP error! status: ${response.status}`;
  const error = new Error(message);
  error.status = response.status;
  error.payload = payload;
  error.detail = detail;
  return error;
}

/**
 * Send a JSON request and parse the JSON response.
 *
 * @param {string} endpoint Path starting with "/", e.g. "/api/items".
 * @param {string} [method] HTTP method.
 * @param {unknown} [body] Payload serialized as JSON.
 * @param {object} [headers] Extra headers.
 * @returns {Promise<object|null>} Parsed JSON response, or null for HTTP 204.
 * @throws {Error} With `status`, `payload` and `detail` for non-2xx responses.
 */
export async function request(endpoint, method = "GET", body = null, headers = {}) {
  const response = await csrfFetch(`${API_BASE_URL}${endpoint}`, {
    method,
    headers: { "Content-Type": "application/json", ...headers },
    body: body ? JSON.stringify(body) : null
  });

  // 204 No Content (e.g. DELETE /api/v1/usage) has no body to parse.
  if (response.ok && response.status === 204) return null;
  const payload = await parseJsonResponse(response);
  if (!response.ok) {
    throw buildRequestError(response, payload);
  }
  return payload;
}

/**
 * Send multipart form data to the API without forcing a JSON content type.
 *
 * @param {string} endpoint API endpoint path.
 * @param {string} method HTTP method.
 * @param {FormData} formData Multipart payload.
 * @param {object} headers Additional request headers.
 * @returns {Promise<object>} Parsed JSON response.
 */
export async function requestFormData(endpoint, method = "POST", formData, headers = {}) {
  const response = await csrfFetch(`${API_BASE_URL}${endpoint}`, {
    method,
    headers,
    body: formData
  });

  const payload = await parseJsonResponse(response);
  if (!response.ok) {
    throw buildRequestError(response, payload);
  }
  return payload;
}

/**
 * Download a binary response (for example a DPP JSON or zip archive) as a Blob.
 *
 * @param {string} endpoint API endpoint path.
 * @returns {Promise<Blob>} Response body.
 * @throws {Error} With `status` for non-2xx responses.
 */
export async function requestBlob(endpoint) {
  const response = await csrfFetch(`${API_BASE_URL}${endpoint}`, { method: "GET" });
  if (!response.ok) {
    const error = new Error(`Download failed with HTTP ${response.status}`);
    error.status = response.status;
    throw error;
  }
  return response.blob();
}

/**
 * Call an endpoint that streams newline-delimited JSON and emit each object.
 *
 * @param {string} endpoint Path starting with "/".
 * @param {{ method?: string, body?: unknown, headers?: object, onChunk?: (chunk: object) => void }} options
 * @returns {Promise<void>} Resolves when the stream ends.
 */
export async function streamNDJSON(endpoint, { method = "POST", body = null, headers = {}, onChunk } = {}) {
  const response = await csrfFetch(`${API_BASE_URL}${endpoint}`, {
    method,
    headers: { "Content-Type": "application/json", ...headers },
    body: body ? JSON.stringify(body) : null
  });

  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`);
  }

  const reader = response.body?.getReader();
  if (!reader) return;
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const obj = JSON.parse(trimmed);
        if (onChunk) onChunk(obj);
      } catch (e) {
        console.error("Failed to parse NDJSON line:", line, e);
      }
    }
  }

  if (buffer.trim()) {
    try {
      const obj = JSON.parse(buffer.trim());
      if (onChunk) onChunk(obj);
    } catch (e) {
      // ignore trailing partial
    }
  }
}
