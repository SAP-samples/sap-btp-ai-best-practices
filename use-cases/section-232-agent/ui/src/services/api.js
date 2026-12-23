/**
 * HTTP client for the FastAPI backend (metal composition / Section 232 API).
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

function notifySessionExpired() {
  for (const listener of sessionExpiredListeners) {
    listener();
  }
}

/** Forget the cached CSRF token (used by unit tests). */
export function resetCsrfToken() {
  csrfToken = null;
}

async function fetchCsrfToken(fetchImpl, baseUrl) {
  const response = await fetchImpl(`${baseUrl}${CSRF_TOKEN_PATH}`, {
    method: "GET",
    headers: { ...AJAX_HEADERS, [CSRF_HEADER]: "Fetch" }
  });
  return response.headers.get(CSRF_HEADER);
}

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

const TERMINAL_CLASSIFICATION_JOB_STATUSES = new Set(["completed", "failed", "partial_failed"]);

/**
 * Build a URL query string from a plain object, skipping empty values.
 *
 * @param {Record<string, unknown>} [params] Query parameters.
 * @returns {string} "" or "?a=1&b=2".
 */
export function buildQuery(params = {}) {
  const searchParams = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value === null || value === undefined || value === "") return;
    searchParams.set(key, String(value));
  });
  const query = searchParams.toString();
  return query ? `?${query}` : "";
}

/**
 * Build request headers: JSON content type unless the body is multipart.
 *
 * @param {object} headers Extra headers.
 * @param {unknown} body Request body.
 * @returns {object} Final headers (no credentials: the approuter adds the user JWT).
 */
function buildHeaders(headers = {}, body = null) {
  const finalHeaders = { ...headers };
  if (!(body instanceof FormData)) {
    finalHeaders["Content-Type"] = "application/json";
  }
  return finalHeaders;
}

/**
 * Serialize a request body: FormData as is, anything else as JSON.
 *
 * @param {unknown} body Request body.
 * @returns {BodyInit | null} Fetch body.
 */
function serializeBody(body) {
  if (body == null) return null;
  return body instanceof FormData ? body : JSON.stringify(body);
}

/**
 * Throw an Error carrying `status` and `payload` for a non-2xx response.
 *
 * The message prefers the API's `detail` (string or `detail.message`).
 *
 * @param {Response} response Fetch response.
 * @returns {Promise<void>} Resolves when the response is OK.
 * @throws {Error & { status: number, payload: unknown }} For non-2xx responses.
 */
async function throwIfNotOk(response) {
  if (response.ok) {
    return;
  }

  let message = `HTTP error! status: ${response.status}`;
  let errorBody = null;
  try {
    errorBody = await response.json();
    const detail = errorBody?.detail;
    if (typeof detail === "string") {
      message = detail;
    } else if (detail && typeof detail.message === "string") {
      message = detail.message;
    } else if (typeof errorBody?.error === "string") {
      message = errorBody.error;
    } else {
      message = JSON.stringify(errorBody);
    }
  } catch (_error) {
    // Keep the generic message when the response is not JSON.
  }
  if (response.status === SESSION_EXPIRED_STATUS) {
    message = "Your session has expired. Reload the page to sign in again.";
  }
  const error = new Error(message);
  error.status = response.status;
  error.payload = errorBody;
  throw error;
}

/**
 * Send a JSON or multipart request and parse the JSON response.
 *
 * @param {string} endpoint Path starting with "/", e.g. "/api/metal-composition/items".
 * @param {string} [method] HTTP method.
 * @param {unknown} [body] JSON payload or FormData.
 * @param {object} [headers] Extra headers.
 * @returns {Promise<object | null>} Parsed JSON, or null for 204.
 * @throws {Error & { status: number, payload: unknown }} For non-2xx responses.
 */
export async function request(endpoint, method = "GET", body = null, headers = {}) {
  const response = await csrfFetch(`${API_BASE_URL}${endpoint}`, {
    method,
    headers: buildHeaders(headers, body),
    body: serializeBody(body)
  });

  await throwIfNotOk(response);

  if (response.status === 204) {
    return null;
  }
  return response.json();
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function parseDownloadFilename(headerValue) {
  const match = /filename="([^"]+)"|filename=([^;]+)/i.exec(headerValue || "");
  const rawFilename = match?.[1] || match?.[2] || "";
  return rawFilename.trim();
}

/**
 * Download a binary response (PDF report) as a Blob with its file name.
 *
 * @param {string} endpoint Path starting with "/".
 * @param {string} [method] HTTP method.
 * @param {unknown} [body] JSON payload or FormData.
 * @param {object} [headers] Extra headers.
 * @returns {Promise<{ blob: Blob, filename: string }>} Body and Content-Disposition file name.
 */
export async function requestBinary(endpoint, method = "GET", body = null, headers = {}) {
  const response = await csrfFetch(`${API_BASE_URL}${endpoint}`, {
    method,
    headers: buildHeaders(headers, body),
    body: serializeBody(body)
  });

  await throwIfNotOk(response);

  return {
    blob: await response.blob(),
    filename: parseDownloadFilename(response.headers.get("Content-Disposition"))
  };
}

/**
 * Load the signed-in user for the shell bar (`GET /api/me`).
 *
 * @returns {Promise<{ user_id: string, display_name: string, sign_in_required: boolean }>} Identity.
 */
export function fetchCurrentUser() {
  return request(CSRF_TOKEN_PATH);
}

export function isTerminalClassificationJobStatus(status) {
  return TERMINAL_CLASSIFICATION_JOB_STATUSES.has(String(status || ""));
}

function isTransientJobPollingError(error) {
  const status = Number(error?.status);
  if ([502, 503, 504].includes(status)) {
    return true;
  }
  return error instanceof TypeError || error?.message === "Failed to fetch";
}

/** Longest time a page keeps polling one job before giving up (30 minutes). */
export const JOB_POLL_MAX_DURATION_MS = 30 * 60 * 1000;

/** Longest pause between two polls, also after repeated transient failures. */
export const JOB_POLL_MAX_INTERVAL_MS = 10000;

/**
 * Poll a classification job until it reaches a terminal status.
 *
 * Polling is bounded: it stops after `maxDurationMs` (an Error with
 * `code = "poll_timeout"`), when `signal` is aborted (for example when the
 * user leaves the page; an Error with `name = "AbortError"`), or after
 * `maxConsecutiveFailures` transient errors. The pause grows on failures and
 * never exceeds `JOB_POLL_MAX_INTERVAL_MS`.
 *
 * @param {string} jobId Job id returned by a submit call.
 * @param {{ intervalMs?: number, maxConsecutiveFailures?: number, maxDurationMs?: number,
 *           signal?: AbortSignal, onUpdate?: (job: object) => void, now?: () => number,
 *           sleepImpl?: (ms: number) => Promise<void>, requestImpl?: typeof request }} [options]
 * @returns {Promise<object>} The terminal job status.
 */
export async function pollClassificationJob(
  jobId,
  {
    intervalMs = 2000,
    maxConsecutiveFailures = 5,
    maxDurationMs = JOB_POLL_MAX_DURATION_MS,
    signal,
    onUpdate,
    now = Date.now,
    sleepImpl = sleep,
    requestImpl = request
  } = {}
) {
  const deadline = now() + maxDurationMs;
  let latest = null;
  let consecutiveFailures = 0;
  const throwIfStopped = () => {
    if (signal?.aborted) {
      const error = new Error("Job polling was cancelled.");
      error.name = "AbortError";
      throw error;
    }
    if (now() >= deadline) {
      const error = new Error("The job is still running. Refresh the page later to see the result.");
      error.code = "poll_timeout";
      throw error;
    }
  };
  while (true) {
    throwIfStopped();
    try {
      latest = await requestImpl(`/api/metal-composition/classification-jobs/${encodeURIComponent(jobId)}`);
      consecutiveFailures = 0;
      if (onUpdate) onUpdate(latest);
      if (isTerminalClassificationJobStatus(latest?.status)) {
        return latest;
      }
      throwIfStopped();
      await sleepImpl(Math.min(intervalMs, JOB_POLL_MAX_INTERVAL_MS));
    } catch (error) {
      if (error?.name === "AbortError" || error?.code === "poll_timeout") {
        throw error;
      }
      consecutiveFailures += 1;
      if (!isTransientJobPollingError(error) || consecutiveFailures >= maxConsecutiveFailures) {
        throw error;
      }
      await sleepImpl(Math.min(intervalMs * consecutiveFailures, JOB_POLL_MAX_INTERVAL_MS));
    }
  }
}
