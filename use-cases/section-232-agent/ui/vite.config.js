import { defineConfig } from "vite";

/**
 * Vite configuration.
 *
 * In Cloud Foundry the built bundle (ui/dist) is served by the SAP
 * Application Router (approuter/), not by Vite. Locally, "npm run dev" calls
 * the API directly at VITE_API_BASE_URL (default http://127.0.0.1:8000,
 * API started with AUTH_MODE=local).
 */
export default defineConfig({});
