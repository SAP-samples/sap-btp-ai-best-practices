/**
 * Start the SAP Application Router for the email price classifier UI.
 *
 * The same approuter serves both deployments (docs/user-authentication.md,
 * docs/public-access.md). XS_APP_CONFIG selects the routes file:
 *
 *   - private (manifest.yaml, ./deploy.sh private): xs-app.json, the default.
 *     Browsers without a session are redirected to SAP BTP sign-in (XSUAA),
 *     the $XSAPPNAME.User scope is required, and /api/* is forwarded to the
 *     "email-price-classifier-api" destination with the signed-in user's JWT.
 *   - public (manifest-public.yaml, ./deploy.sh public): xs-app.public.json.
 *     No sign-in. public-guard.js requires a single-use ticket for each API
 *     call and public-proxy.js adds the server-side proxy credential.
 *
 * An unset XS_APP_CONFIG always falls back to sign-in, and only the two known
 * files can be selected.
 *
 * SPA fallback: the UI's page router uses browser history paths (/home, /past).
 * A beforeRequestHandler middleware, which runs AFTER sign-in and the scope
 * check, rewrites extensionless GET/HEAD requests for missing static files to
 * /index.html so direct navigation and browser refresh work.
 *
 * Usage (normally run by "npm start" in Cloud Foundry):
 *   node start.js
 *   XS_APP_CONFIG=xs-app.public.json node start.js
 * Tests:
 *   node --test tests/*.test.js
 */
"use strict";

const fs = require("fs");
const path = require("path");

// Only these files may be selected, so a misconfigured variable can never
// load an arbitrary file.
const PUBLIC_CONFIG = "xs-app.public.json";
const DEFAULT_CONFIG = "xs-app.json";
const ALLOWED_CONFIGS = [DEFAULT_CONFIG, PUBLIC_CONFIG];

/**
 * Create a connect middleware that rewrites client-side SPA paths to /index.html.
 *
 * Only affects GET/HEAD requests routed to a `localDir` whose target does not
 * exist on disk and has no file extension. Missing JS/CSS/image files still
 * return 404, and /api/* destination routes are never touched.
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
    const candidate = path.resolve(localDir, pathname.replace(/^\/+/, ""));

    // Guard against path traversal outside the static resources folder.
    if (!candidate.startsWith(localDir + path.sep) && candidate !== localDir) {
      return next();
    }

    try {
      if (fs.statSync(candidate).isFile()) {
        return next();
      }
    } catch {
      // File does not exist: treat it as a client-side route.
    }

    internalUrl.pathname = "/index.html";
    return next();
  };
}

/**
 * Read and parse the routes file named by XS_APP_CONFIG.
 *
 * @param {string | undefined} [requested] Value of XS_APP_CONFIG (may be empty).
 * @param {string} [baseDir] Directory containing the xs-app JSON files.
 * @returns {object} Parsed routes configuration for approuter.start().
 * @throws {Error} When the name is not one of ALLOWED_CONFIGS.
 */
function loadRoutes(requested, baseDir = __dirname) {
  const name = (requested || DEFAULT_CONFIG).trim();
  if (!ALLOWED_CONFIGS.includes(name)) {
    throw new Error(`XS_APP_CONFIG must be one of ${ALLOWED_CONFIGS.join(", ")}; got "${name}"`);
  }
  return JSON.parse(fs.readFileSync(path.join(baseDir, name), "utf8"));
}

/**
 * Return true when XS_APP_CONFIG selects the public deployment.
 *
 * @param {string | undefined} requested Value of XS_APP_CONFIG.
 * @returns {boolean} True for xs-app.public.json.
 */
function isPublicConfig(requested) {
  return (requested || "").trim() === PUBLIC_CONFIG;
}

if (require.main === module) {
  const approuter = require("@sap/approuter");
  const ar = approuter();
  const routes = loadRoutes(process.env.XS_APP_CONFIG);
  if (isPublicConfig(process.env.XS_APP_CONFIG)) {
    // Order matters: check the ticket first, then add the proxy credential.
    const { createPublicGuard } = require("./public-guard");
    const { createPublicProxy } = require("./public-proxy");
    ar.beforeRequestHandler.use(createPublicGuard(process.env.PUBLIC_UI_ORIGIN));
    ar.beforeRequestHandler.use(createPublicProxy(process.env));
  }
  console.log(`Application router routes: ${(process.env.XS_APP_CONFIG || DEFAULT_CONFIG).trim()}`);
  ar.beforeRequestHandler.use(createSpaFallbackMiddleware(__dirname));
  ar.start({ xsappConfig: routes });
}

module.exports = {
  ALLOWED_CONFIGS,
  DEFAULT_CONFIG,
  PUBLIC_CONFIG,
  loadRoutes,
  isPublicConfig,
  createSpaFallbackMiddleware,
};
