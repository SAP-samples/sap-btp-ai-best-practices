/**
 * Start the SAP application router with the routes of the chosen deployment.
 *
 * The same approuter serves both deployments (see docs/user-authentication.md):
 *
 *   - private (manifest.yaml, ./deploy.sh private): routes from xs-app.json.
 *     Users sign in through SAP BTP (XSUAA) and need the application role
 *     collection defined in xs-security.json.
 *   - public (manifest-public.yaml, ./deploy.sh public): routes from
 *     xs-app.public.json. No sign-in; intended for open demos/showcases.
 *
 * The XS_APP_CONFIG environment variable selects the routes file and defaults
 * to xs-app.json so a missing setting always fails closed to sign-in.
 *
 * SPA fallback: React Router uses browser history paths (e.g. /home). A
 * beforeRequestHandler middleware (which runs AFTER XSUAA login and scope
 * checks) rewrites extensionless GET/HEAD requests for missing static files to
 * /index.html so direct navigation and browser refresh work.
 *
 * Usage (normally run by "npm start" in Cloud Foundry):
 *   node start.js
 *   XS_APP_CONFIG=xs-app.public.json node start.js
 */
"use strict";

const fs = require("fs");
const path = require("path");

// Only these files may be selected, so a misconfigured variable can never load
// an arbitrary file; anything else stops startup with a clear error.
const ALLOWED_CONFIGS = ["xs-app.json", "xs-app.public.json"];
const DEFAULT_CONFIG = "xs-app.json";

/**
 * Read and parse the routes file named by XS_APP_CONFIG.
 *
 * @param {string | undefined} requested Value of XS_APP_CONFIG (may be empty).
 * @param {string} [baseDir] Directory containing the xs-app JSON files.
 * @returns {object} Parsed xs-app configuration for approuter.start().
 * @throws {Error} When the name is not one of ALLOWED_CONFIGS.
 */
function loadRoutes(requested, baseDir = __dirname) {
  const name = (requested || DEFAULT_CONFIG).trim();
  if (!ALLOWED_CONFIGS.includes(name)) {
    throw new Error(`XS_APP_CONFIG must be one of ${ALLOWED_CONFIGS.join(", ")}; got "${name}"`);
  }
  console.log(`Application router routes: ${name}`);
  return JSON.parse(fs.readFileSync(path.join(baseDir, name), "utf8"));
}

/**
 * Create a connect middleware that rewrites client-side SPA paths to /index.html.
 *
 * Runs in the approuter's `beforeRequestHandler` slot (after XSUAA sign-in and
 * scope authorization, before `staticResourceHandler`). Only affects GET/HEAD
 * requests routed to a `localDir` whose target does not exist on disk and has
 * no file extension, so missing JS/CSS/image assets still return 404 and /api/*
 * destination routes are never touched.
 *
 * @param {string} [workingDir] Base working directory of the approuter.
 * @returns {(req: any, res: any, next: Function) => void} Connect middleware.
 */
function createSpaFallbackMiddleware(workingDir = __dirname) {
  const resolvedWorkingDir = path.resolve(workingDir);

  return function spaFallbackMiddleware(req, _res, next) {
    if (req.method !== "GET" && req.method !== "HEAD") {
      return next();
    }
    const internalUrl = req.internalUrl;
    if (!internalUrl || !internalUrl.route || !internalUrl.route.localDir) {
      return next();
    }

    const pathname = internalUrl.pathname || "/";
    if (pathname === "/" || path.extname(pathname)) {
      return next();
    }

    const localDir = path.resolve(resolvedWorkingDir, internalUrl.route.localDir);
    const relativePath = pathname.replace(/^\/+/, "");
    const candidate = path.resolve(localDir, relativePath);

    // Guard against path traversal outside the static resources folder.
    if (!candidate.startsWith(localDir + path.sep) && candidate !== localDir) {
      return next();
    }

    try {
      if (fs.statSync(candidate).isFile()) {
        return next();
      }
    } catch {
      // File does not exist: treat as a client-side React Router path.
    }

    internalUrl.pathname = "/index.html";
    return next();
  };
}

if (require.main === module) {
  const approuter = require("@sap/approuter");
  const ar = approuter();
  ar.beforeRequestHandler.use(createSpaFallbackMiddleware(__dirname));
  ar.start({ xsappConfig: loadRoutes(process.env.XS_APP_CONFIG) });
}

module.exports = {
  ALLOWED_CONFIGS,
  DEFAULT_CONFIG,
  loadRoutes,
  createSpaFallbackMiddleware,
};
