/**
 * Typings for the environment variables exposed by Vite (`import.meta.env`).
 *
 * - Local development: set `VITE_API_BASE_URL` in `ui/.env` (defaults to http://127.0.0.1:8000).
 * - Cloud Foundry: `deploy.sh` builds with `VITE_API_BASE_URL=""` so all `/api/*`
 *   calls go same-origin through the SAP application router (`approuter/`).
 */
interface ImportMetaEnv {
  /** Base URL of the FastAPI backend, or empty string when behind approuter. */
  readonly VITE_API_BASE_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
