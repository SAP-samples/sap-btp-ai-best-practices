/**
 * Single-use request tickets for the public showcase deployment.
 *
 * Installed by start.js only when XS_APP_CONFIG=xs-app.public.json (see
 * docs/public-access.md). Nobody signs in there, so this guard limits what an
 * anonymous browser can do through the Application Router:
 *
 *   1. The UI asks for a ticket with GET /api/me, "X-CSRF-Token: Fetch",
 *      "X-Operation-Method" and "X-Operation-Path". The guard answers 204 with
 *      a random ticket in "X-CSRF-Token" and, on first use, sets a Secure,
 *      HttpOnly, SameSite=Strict host cookie for the anonymous session.
 *   2. The next API call must carry that ticket. The ticket is bound to the
 *      session, the method and the path, expires after 30 seconds and is
 *      deleted before the call is forwarded, so it cannot be replayed.
 *   3. Tickets are rate limited per session and per router instance (429).
 *
 * Browser metadata (X-Requested-With, Sec-Fetch-Site, Origin) blocks
 * cross-site submissions. It does not authenticate a person: anyone can still
 * use the public UI. State lives in memory, so the public UI app must run as a
 * single instance.
 *
 * Usage (from start.js):
 *   ar.beforeRequestHandler.use(createPublicGuard(process.env.PUBLIC_UI_ORIGIN));
 */
"use strict";

const { randomBytes } = require("node:crypto");

const COOKIE = "__Host-public-session";
const SESSION_MS = 30 * 60_000;
const TICKET_MS = 30_000;
const WINDOW_MS = 60_000;
// Size the per-session budget for the busiest page. The Quality Reports page
// polls EVERY active job every 1.5 s (40 tickets a minute per job), and the
// batch-export page polls its job at the same rate. 200 per session covers
// four quality reports processed in parallel (the default
// QUALITY_REPORT_BATCH_SIZE) plus normal navigation; 600 per router instance
// leaves room for a few concurrent demo visitors.
const SESSION_TICKETS_PER_MINUTE = 200;
const ROUTER_TICKETS_PER_MINUTE = 600;
const MAX_SESSIONS = 4096;
// Calls that need no ticket: liveness and the identity/ticket endpoint.
const FREE_READS = new Set(["/api/health", "/api/me"]);
const OPERATION_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE"];

/**
 * Generate an opaque random value for a session or a ticket.
 *
 * @returns {string} 64 hex characters.
 */
function randomId() {
  return randomBytes(32).toString("hex");
}

/**
 * Send an empty, uncached response without forwarding the request.
 *
 * @param {object} res Node response.
 * @param {number} status HTTP status.
 * @param {object} [headers] Extra response headers.
 */
function finish(res, status, headers = {}) {
  res.writeHead(status, { "Cache-Control": "no-store", ...headers });
  res.end();
}

/**
 * Remove expired entries from a Map ordered by insertion with a fixed TTL.
 *
 * @param {Map<string, {expires: number}>} entries Sessions or tickets.
 * @param {number} now Current time in ms.
 */
function prune(entries, now) {
  for (const [id, entry] of entries) {
    if (entry.expires > now) break;
    entries.delete(id);
  }
}

/**
 * Drop timestamps older than the rolling one-minute window.
 *
 * @param {number[]} timestamps Ascending issue times.
 * @param {number} now Current time in ms.
 */
function slide(timestamps, now) {
  while (timestamps.length && timestamps[0] <= now - WINDOW_MS) timestamps.shift();
}

/**
 * Build the ticket guard for one public UI origin.
 *
 * @param {string} origin Canonical HTTPS origin of the public UI, e.g.
 *   "https://textile-dpp.cfapps.eu10-005.hana.ondemand.com".
 * @param {() => number} [clock] Time source (tests simulate expiry with it).
 * @returns {(req: any, res: any, next: Function) => void} Connect middleware.
 * @throws {Error} When the origin is not a canonical HTTPS origin.
 */
function createPublicGuard(origin, clock = Date.now) {
  if (!origin || !origin.startsWith("https://") || new URL(origin).origin !== origin) {
    throw new Error("A canonical HTTPS PUBLIC_UI_ORIGIN is required");
  }
  const sessions = new Map();
  const tickets = new Map();
  const issued = [];

  return function publicGuard(req, res, next) {
    const target = req.internalUrl;
    // Static files are not API calls; only destination routes need tickets.
    if (!target?.route?.destination) return next();
    const pathname = target.pathname;
    const h = req.headers;
    const read = req.method === "GET";
    const fetchTicket = read && pathname === "/api/me" && h["x-csrf-token"] === "Fetch";
    if (read && FREE_READS.has(pathname) && !fetchTicket) return next();

    if (h["x-requested-with"] !== "XMLHttpRequest" ||
        (h["sec-fetch-site"] && h["sec-fetch-site"] !== "same-origin") ||
        ((!read || h.origin) && h.origin !== origin)) {
      return finish(res, 403);
    }
    const now = clock();
    prune(sessions, now);
    prune(tickets, now);
    const cookie = (h.cookie || "").split(/;\s*/).find((part) => part.startsWith(COOKIE + "="));
    let id = cookie?.slice(COOKIE.length + 1);
    let session = sessions.get(id);

    if (fetchTicket) {
      const method = h["x-operation-method"];
      const operation = h["x-operation-path"];
      if (!OPERATION_METHODS.includes(method) || !operation?.startsWith("/api/") || operation.length > 512) {
        return finish(res, 400);
      }
      // The router budget still applies when a client discards its cookie.
      slide(issued, now);
      if (issued.length >= ROUTER_TICKETS_PER_MINUTE || (!session && sessions.size >= MAX_SESSIONS)) {
        return finish(res, 429, { "Retry-After": "60" });
      }
      const headers = {};
      if (!session) {
        id = randomId();
        session = { expires: now + SESSION_MS, issued: [] };
        sessions.set(id, session);
        headers["Set-Cookie"] = `${COOKIE}=${id}; Path=/; Secure; HttpOnly; SameSite=Strict; Max-Age=${SESSION_MS / 1000}`;
      }
      slide(session.issued, now);
      if (session.issued.length >= SESSION_TICKETS_PER_MINUTE) return finish(res, 429, { "Retry-After": "60" });
      issued.push(now);
      session.issued.push(now);
      const ticket = randomId();
      tickets.set(ticket, { id, method, operation, expires: now + TICKET_MS });
      return finish(res, 204, { ...headers, "X-CSRF-Token": ticket });
    }

    const value = h["x-csrf-token"];
    const ticket = tickets.get(value);
    if (!session || !ticket || ticket.id !== id || ticket.method !== req.method || ticket.operation !== pathname) {
      return finish(res, 403);
    }
    // Consume synchronously before forwarding, so a replay always fails.
    tickets.delete(value);
    delete h["x-csrf-token"];
    delete h.cookie;
    return next();
  };
}

module.exports = {
  COOKIE,
  SESSION_TICKETS_PER_MINUTE,
  ROUTER_TICKETS_PER_MINUTE,
  TICKET_MS,
  createPublicGuard,
};
