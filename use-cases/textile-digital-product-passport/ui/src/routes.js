/**
 * Route Configuration
 *
 * Add your page routes here. The router will automatically register these routes.
 *
 * Format:
 * - string: Simple route that maps to a page with the same name
 * - object: Advanced route configuration with custom settings
 */

export const routes = [
  // DPP cockpit pages (each maps to src/pages/<name>/)
  "portfolio",
  "quality",
  "usage",
  "export",
  "settings",

  // Product detail is parameterized by model id; the generator only writes
  // string routes, so this object route is maintained by hand.
  { path: "/product/:modelId", page: "product", title: "Product DPP" }
];

/**
 * Route aliases - redirects one path to another
 */
export const aliases = {
  "/home": "/portfolio",
  "/dashboard": "/portfolio",
  // Old bookmarks of the former static deployment; the Application Router
  // redirects "/" to /portfolio (welcomeFile in approuter/xs-app*.json).
  "/index.html": "/portfolio"
};
