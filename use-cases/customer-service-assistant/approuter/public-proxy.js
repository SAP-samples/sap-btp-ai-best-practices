/**
 * Add the server-side proxy credential to API calls of the public deployment.
 *
 * Installed by start.js only when XS_APP_CONFIG=xs-app.public.json (see
 * README.md#public-showcase). The public API (AUTH_MODE=public) rejects every call
 * without the header "X-Public-Proxy-Token" holding the value of the
 * user-provided binding tagged "shipment-document-request-agent-public-proxy". Only
 * this router has that binding, so calls that bypass it are refused. The
 * value never reaches the browser.
 *
 * Startup fails when the binding is missing, ambiguous or malformed, or when
 * the destination is not one HTTPS URL.
 *
 * Usage (from start.js):
 *   ar.beforeRequestHandler.use(createPublicProxy(process.env));
 */
"use strict";

const PROXY_TAG = "shipment-document-request-agent-public-proxy";
const HEADER = "x-public-proxy-token";

/**
 * Build the middleware from the CF environment.
 *
 * @param {{VCAP_SERVICES?: string, destinations?: string}} env Process environment.
 * @returns {(req: any, res: any, next: Function) => void} Connect middleware.
 * @throws {Error} When the binding or destination is not valid.
 */
function createPublicProxy(env) {
  const bindings = JSON.parse(env.VCAP_SERVICES || "{}")["user-provided"] || [];
  const matches = bindings.filter((binding) => binding.tags?.includes(PROXY_TAG));
  const token = matches[0]?.credentials?.proxy_token;
  if (matches.length !== 1 || typeof token !== "string" || !/^[a-f0-9]{64}$/.test(token)) {
    throw new Error(`Expected one valid public proxy binding tagged ${PROXY_TAG}`);
  }
  const destinations = JSON.parse(env.destinations || "[]");
  const [api] = destinations;
  if (destinations.length !== 1 || !api.name || !/^https:\/\/[a-z0-9.-]+(:[0-9]+)?$/i.test(api.url)) {
    throw new Error("Expected one HTTPS API destination");
  }
  const apiHost = new URL(api.url).host;

  return function authenticateProxy(req, res, next) {
    // Never forward a value supplied by the browser.
    delete req.headers[HEADER];
    const target = req.internalUrl;
    if (target?.route?.destination) {
      if (target.route.destination !== api.name || target.protocol !== "https:" || target.host !== apiHost) {
        res.writeHead(502);
        return res.end();
      }
      req.headers[HEADER] = token;
    }
    return next();
  };
}

module.exports = { PROXY_TAG, createPublicProxy };
