/**
 * Tests for approuter/start.js: route file allowlist and SPA history fallback.
 *
 * Run from approuter/:
 *   npm test
 */
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const { loadRoutes, createSpaFallbackMiddleware } = require("../start.js");

test("loadRoutes defaults to private xs-app.json with XSUAA and CSRF", () => {
  const config = loadRoutes(undefined);
  assert.equal(config.authenticationMethod, "route");
  const apiRoute = config.routes.find((r) => r.destination);
  assert.equal(apiRoute.authenticationType, "xsuaa");
  assert.equal(apiRoute.scope, "$XSAPPNAME.User");
  assert.equal(apiRoute.csrfProtection, true);
});

test("loadRoutes loads xs-app.public.json without sign-in", () => {
  const config = loadRoutes("xs-app.public.json");
  assert.equal(config.authenticationMethod, "none");
  assert.equal(
    config.routes.every((r) => r.authenticationType === "none"),
    true
  );
});

test("loadRoutes rejects unexpected config filenames", () => {
  assert.throws(() => loadRoutes("../package.json"), /XS_APP_CONFIG must be one of/);
  assert.throws(() => loadRoutes("custom.json"), /XS_APP_CONFIG must be one of/);
});

test("SPA fallback rewrites missing extensionless routes to /index.html only for localDir GET/HEAD", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "approuter-spa-test-"));
  const resourcesDir = path.join(tmpDir, "resources");
  fs.mkdirSync(path.join(resourcesDir, "assets"), { recursive: true });
  fs.writeFileSync(path.join(resourcesDir, "index.html"), "<html></html>");
  fs.writeFileSync(path.join(resourcesDir, "logout.html"), "<html>out</html>");
  fs.writeFileSync(path.join(resourcesDir, "assets", "app.js"), "console.log(1);");

  const middleware = createSpaFallbackMiddleware(tmpDir);

  const run = (method, pathname, route) => {
    const req = { method, internalUrl: { pathname, route } };
    let called = false;
    middleware(req, {}, () => {
      called = true;
    });
    assert.equal(called, true);
    return req.internalUrl.pathname;
  };

  try {
    // Client-side SPA route -> rewritten to /index.html
    assert.equal(run("GET", "/home", { localDir: "resources" }), "/index.html");
    assert.equal(run("HEAD", "/products/123", { localDir: "resources" }), "/index.html");

    // Existing static files -> untouched
    assert.equal(run("GET", "/logout.html", { localDir: "resources" }), "/logout.html");
    assert.equal(run("GET", "/assets/app.js", { localDir: "resources" }), "/assets/app.js");

    // Missing asset with file extension -> untouched (returns 404, never HTML)
    assert.equal(run("GET", "/assets/missing.js", { localDir: "resources" }), "/assets/missing.js");

    // API destination route -> untouched
    assert.equal(run("GET", "/api/me", { destination: "ar-cash-forecast-api" }), "/api/me");

    // Non-GET/HEAD -> untouched
    assert.equal(run("POST", "/home", { localDir: "resources" }), "/home");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
