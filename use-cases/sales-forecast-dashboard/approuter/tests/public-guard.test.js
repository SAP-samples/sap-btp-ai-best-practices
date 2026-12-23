/**
 * Tests for approuter/public-guard.js (single-use tickets of the public deployment).
 *
 * Run from the repository root:
 *   node --test approuter/tests/*.test.js
 */
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const {
  COOKIE,
  ROUTER_TICKETS_PER_MINUTE,
  SESSION_TICKETS_PER_MINUTE,
  createPublicGuard,
} = require("../public-guard");

const origin = "https://app-demo.example.org";
const approve = "/api/items/item-1/approve";

/** Call the guard with browser metadata; return the response, or status 200 when forwarded. */
function send(guard, method, pathname, headers = {}) {
  const request = {
    method,
    internalUrl: { pathname, route: { destination: "api" } },
    headers: { origin, "sec-fetch-site": "same-origin", "x-requested-with": "XMLHttpRequest", ...headers },
  };
  const result = {};
  guard(
    request,
    {
      writeHead(status, fields) {
        Object.assign(result, { status, fields });
      },
      end() {},
    },
    () => Object.assign(result, { status: 200, forwarded: request.headers }),
  );
  return result;
}

/** Request a ticket for one operation. */
function grant(guard, method = "POST", path = approve, headers = {}) {
  return send(guard, "GET", "/api/me", {
    "x-csrf-token": "Fetch",
    "x-operation-method": method,
    "x-operation-path": path,
    ...headers,
  });
}

/** Extract the session cookie and ticket from a new grant. */
function credentials(result) {
  assert.equal(result.status, 204);
  assert.match(result.fields["Set-Cookie"], new RegExp(`^${COOKIE}=.*; Path=/; Secure; HttpOnly; SameSite=Strict`));
  assert.equal(result.fields["Cache-Control"], "no-store");
  return { cookie: result.fields["Set-Cookie"].split(";")[0], "x-csrf-token": result.fields["X-CSRF-Token"] };
}

test("tickets are bound to session, method and path, and consumed before forwarding", () => {
  const guard = createPublicGuard(origin);
  const headers = credentials(grant(guard));
  const other = credentials(grant(guard));
  assert.equal(send(guard, "POST", approve, { ...headers, cookie: other.cookie }).status, 403);
  assert.equal(send(guard, "GET", approve, headers).status, 403);
  assert.equal(send(guard, "POST", "/api/items/item-2/approve", headers).status, 403);
  assert.equal(send(guard, "POST", approve, { ...headers, origin: "https://other.example" }).status, 403);
  const first = send(guard, "POST", approve, headers);
  assert.equal(first.status, 200);
  assert.equal(first.forwarded.cookie, undefined);
  assert.equal(first.forwarded["x-csrf-token"], undefined);
  assert.equal(send(guard, "POST", approve, headers).status, 403, "a replayed ticket is refused");
});

test("data reads need a fresh ticket; health, identity and static files do not", () => {
  let now = 0;
  const guard = createPublicGuard(origin, () => now);
  const items = "/api/items";
  assert.equal(send(guard, "GET", "/api/health").status, 200);
  assert.equal(send(guard, "GET", "/api/me").status, 200);
  assert.equal(send(guard, "GET", items).status, 403);
  const headers = credentials(grant(guard, "GET", items));
  now += 30_000;
  assert.equal(send(guard, "GET", items, headers).status, 403, "tickets expire after 30 s");
  assert.equal(grant(guard, "POST", approve, { "sec-fetch-site": "cross-site" }).status, 403);
  assert.equal(grant(guard, "TRACE", approve).status, 400);
  assert.equal(grant(guard, "GET", "/etc/passwd").status, 400);
  let forwarded = false;
  guard({ method: "GET", internalUrl: { pathname: "/items", route: { localDir: "resources" } }, headers: {} }, {}, () => {
    forwarded = true;
  });
  assert.equal(forwarded, true);
});

test("an origin that is not canonical HTTPS stops startup", () => {
  assert.throws(() => createPublicGuard(undefined), /HTTPS/);
  assert.throws(() => createPublicGuard("http://app-demo.example.org"), /HTTPS/);
  assert.throws(() => createPublicGuard("https://app-demo.example.org/"), /HTTPS/);
});

test("session and router budgets apply and recover after one minute", () => {
  let now = 0;
  const guard = createPublicGuard(origin, () => now);
  const { cookie } = credentials(grant(guard));
  for (let n = 1; n < SESSION_TICKETS_PER_MINUTE; n++) {
    assert.equal(grant(guard, "POST", approve, { cookie }).status, 204);
  }
  assert.equal(grant(guard, "POST", approve, { cookie }).status, 429);
  for (let n = SESSION_TICKETS_PER_MINUTE; n < ROUTER_TICKETS_PER_MINUTE; n++) {
    assert.equal(grant(guard).status, 204);
  }
  assert.equal(grant(guard).status, 429);
  now += 60_000;
  assert.equal(grant(guard, "POST", approve, { cookie }).status, 204);
});

test("the session budget covers progress polling every 1.5 seconds", () => {
  const pollsPerMinute = Math.ceil(60_000 / 1_500);
  assert.ok(SESSION_TICKETS_PER_MINUTE >= pollsPerMinute * 2, "polling plus other calls must fit");
});

test("a ticket matches its path whether the router sees it encoded or decoded", () => {
  // DMA names contain spaces: the UI encodes them, the router may decode them.
  for (const seen of ["/api/timeseries/dma/NEW%20HAVEN", "/api/timeseries/dma/NEW HAVEN"]) {
    const guard = createPublicGuard(origin);
    const issued = grant(guard, "GET", "/api/timeseries/dma/NEW%20HAVEN");
    const cookie = issued.fields["Set-Cookie"].split(";")[0];
    const used = send(guard, "GET", seen, { cookie, "x-csrf-token": issued.fields["X-CSRF-Token"] });
    assert.equal(used.status, 200, seen);
  }
  const guard = createPublicGuard(origin);
  const issued = grant(guard, "GET", "/api/timeseries/dma/NEW%20HAVEN");
  const cookie = issued.fields["Set-Cookie"].split(";")[0];
  const other = send(guard, "GET", "/api/timeseries/dma/OTHER", { cookie, "x-csrf-token": issued.fields["X-CSRF-Token"] });
  assert.equal(other.status, 403);
  assert.equal(grant(createPublicGuard(origin), "GET", "/api/dma/%E0%A4%A").status, 400);
});
