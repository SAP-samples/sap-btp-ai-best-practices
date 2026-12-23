/**
 * Tests for approuter/public-proxy.js (server-side proxy credential).
 *
 * Run from the repository root:
 *   node --test approuter/tests/*.test.js
 */
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { randomBytes } = require("node:crypto");
const { PROXY_TAG, createPublicProxy } = require("../public-proxy");

const token = randomBytes(32).toString("hex");
const header = "x-public-proxy-token";
const binding = { tags: [PROXY_TAG], credentials: { proxy_token: token } };

/** Return a simulated CF environment for the given bindings and API URL. */
function environment(bindings, url = "https://app-api.example.org") {
  return {
    VCAP_SERVICES: JSON.stringify({ "user-provided": bindings }),
    destinations: JSON.stringify([{ name: "shipment-document-request-agent-api", url }]),
  };
}

test("missing, ambiguous, malformed or insecure settings stop public startup", () => {
  for (const bindings of [[], [binding, binding], [{ ...binding, credentials: {} }], [{ ...binding, tags: ["other"] }]]) {
    assert.throws(() => createPublicProxy(environment(bindings)), /binding/);
  }
  assert.throws(() => createPublicProxy(environment([binding], "http://app-api.example.org")), /HTTPS/);
});

test("only the configured HTTPS API receives the token, and browser values are dropped", () => {
  const middleware = createPublicProxy(environment([binding]));
  const target = { route: { destination: "shipment-document-request-agent-api" }, host: "app-api.example.org", protocol: "https:" };
  const req = { headers: { [header]: randomBytes(32).toString("hex") }, internalUrl: target };
  assert.equal(middleware(req, {}, () => true), true);
  assert.equal(req.headers[header], token);
  req.internalUrl = { ...target, host: "other.example.org" };
  let status;
  middleware(req, { writeHead: (code) => (status = code), end() {} }, assert.fail);
  assert.equal(status, 502);
  assert.equal(req.headers[header], undefined);
  req.internalUrl = { route: { localDir: "resources" } };
  assert.equal(middleware(req, {}, () => true), true);
  assert.equal(req.headers[header], undefined);
});
