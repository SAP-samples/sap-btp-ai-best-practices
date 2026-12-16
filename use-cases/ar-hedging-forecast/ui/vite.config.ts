/**
 * Vite configuration.
 *
 * - `@vitejs/plugin-react` enables JSX/TSX transforms and React Fast Refresh in dev.
 * - `preview.allowedHosts` lets `vite preview` (used as the production server on
 *   Cloud Foundry, see manifest.yaml) accept requests for the deployed route.
 *   `VITE_APP_HOST` is set per environment in manifest.yaml.
 */
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  preview: {
    allowedHosts: process.env.VITE_APP_HOST ? [process.env.VITE_APP_HOST] : []
  }
});
