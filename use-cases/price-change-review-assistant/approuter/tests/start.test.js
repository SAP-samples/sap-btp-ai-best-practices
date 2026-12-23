/**
 * Tests for approuter/start.js and approuter/xs-app.json.
 *
 * Run from the repository root:
 *   node --test approuter/tests/*.test.js
 */
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const { loadRoutes, createSpaFallbackMiddleware } = require("../start.js");

test("every route except the logout page requires XSUAA and the User scope", () => {
  const config = loadRoutes();
  assert.equal(config.authenticationMethod, "route");
  for (const route of config.routes) {
    if (route.source === "^/logout\\.html$") {
      assert.equal(route.authenticationType, "none");
      continue;
    }
    assert.equal(route.authenticationType, "xsuaa", route.source);
    assert.equal(route.scope, "$XSAPPNAME.User", route.source);
  }
});

test("the API route forwards to the API destination with CSRF protection", () => {
  const apiRoute = loadRoutes().routes.find((route) => route.destination);
  assert.equal(apiRoute.destination, "email-price-classifier-api");
  assert.equal(apiRoute.source, "^/api/(.*)$");
  assert.equal(apiRoute.csrfProtection, true);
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
    assert.equal(run("GET", "/home", { localDir: "resources" }), "/index.html");
    assert.equal(run("HEAD", "/past", { localDir: "resources" }), "/index.html");
    assert.equal(run("GET", "/logout.html", { localDir: "resources" }), "/logout.html");
    assert.equal(run("GET", "/assets/app.js", { localDir: "resources" }), "/assets/app.js");
    assert.equal(run("GET", "/assets/missing.js", { localDir: "resources" }), "/assets/missing.js");
    assert.equal(run("GET", "/../../etc/passwd", { localDir: "resources" }), "/../../etc/passwd");
    assert.equal(run("GET", "/api/me", { destination: "email-price-classifier-api" }), "/api/me");
    assert.equal(run("POST", "/home", { localDir: "resources" }), "/home");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("XS_APP_CONFIG selects only known route files and defaults to sign-in", () => {
  const { isPublicConfig } = require("../start.js");
  assert.equal(loadRoutes(undefined).authenticationMethod, "route");
  assert.equal(loadRoutes("").authenticationMethod, "route");
  assert.equal(loadRoutes(" xs-app.public.json ").authenticationMethod, "none");
  assert.throws(() => loadRoutes("../package.json"), /XS_APP_CONFIG/);
  assert.throws(() => loadRoutes("xs-app.other.json"), /XS_APP_CONFIG/);
  assert.equal(isPublicConfig("xs-app.public.json"), true);
  assert.equal(isPublicConfig(undefined), false);
});

test("public routes need no sign-in and never serve the API docs as static files", () => {
  const config = loadRoutes("xs-app.public.json");
  const apiRoute = config.routes.find((route) => route.destination);
  assert.equal(apiRoute.destination, "email-price-classifier-api");
  assert.equal(apiRoute.authenticationType, "none");
  const staticRoute = config.routes.find((route) => route.localDir);
  const pattern = new RegExp(staticRoute.source);
  for (const blocked of ["/api/me", "/docs", "/redoc", "/openapi.json"]) {
    assert.equal(pattern.test(blocked), false, blocked);
  }
  for (const allowed of ["/", "/index.html", "/past", "/assets/app.js"]) {
    assert.equal(pattern.test(allowed), true, allowed);
  }
});
