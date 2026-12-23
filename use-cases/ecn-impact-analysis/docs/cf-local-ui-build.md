# Local UI build for Cloud Foundry

## Purpose

`deploy.sh` compiles the Vite UI on the developer machine before `cf push`
and copies the result into `approuter/resources`. The SAP Application Router
(`approuter/`, Node.js buildpack) serves those static files after sign-in and
forwards `/api/*` to the API, so the UI never runs Vite during staging or
startup.

## Inputs and output

- Inputs: installed dependencies in `ui/node_modules` and the deployment
  target (`private` with XSUAA sign-in; `public` for the showcase, see
  [public-access.md](public-access.md)).
- Build variables (none of them is a secret):
  - `VITE_API_BASE_URL=""`: the UI calls `/api/*` on its own origin, i.e. the
    Application Router. Nothing about the API URL or any credential is
    compiled into the bundle.
  - `VITE_DEPLOY_TARGET=private|public`: selects the CSRF token flow (private)
    or the single-use ticket flow (public) in `ui/src/services/api.js`.
- Output: `ui/dist/index.html`, assets and `ui/dist/logout.html` (copied from
  `ui/public/`), then copied to `approuter/resources` (gitignored).
- Client-side routes such as `/ecns/123`: the approuter's SPA fallback in
  `approuter/start.js` rewrites extensionless paths of missing files to
  `/index.html`, after sign-in and the scope check.
- The PDF.js module worker is bundled through Vite's `?worker&url` import with
  `worker.format: "es"`. This emits a hashed `.js` asset that is served with a
  JavaScript MIME type. A raw `.mjs?url` asset can receive
  `application/octet-stream` on some static servers and fail Chrome's module
  MIME check. PDF parsing stays in a separate worker, loaded only when a
  drawing is viewed.

## Related files

- `deploy.sh`: `build_ui_into_approuter` builds locally, checks the output,
  copies it, then runs `cf push --redact-env`.
- `manifest.yaml` / `manifest-public.yaml`: the UI app has `path: approuter`,
  `nodejs_buildpack` and `npm start`.
- `approuter/start.js`, `approuter/xs-app.json`: static routes and API routes.
- `ui/src/services/api.js`: reads the two Vite values embedded at build time.

The key build step is:

```bash
VITE_DEPLOY_TARGET="private" VITE_API_BASE_URL="" npm run build --prefix ui
```

Check that the bundle holds no credential:

```bash
VITE_API_BASE_URL="" npm run build --prefix ui && grep -rEi "x-api-key|api_key|proxy_token" ui/dist
```

## Run and verify

```bash
npm install --prefix ui
./deploy.sh
```

`./deploy.sh` is the user-run deployment command. For a local-only check, run
`bash -n deploy.sh` and `bash tests/test_deploy_ui_build.sh`; the latter uses
stub `npm` and `cf` commands and never contacts Cloud Foundry.

## E2E builds never touch `ui/dist`

The Playwright suite (`npm --prefix ui run test:e2e`) builds the UI with
test-only settings (`VITE_API_BASE_URL` pointing at the preview itself; every
`/api` call is mocked). It writes that build to `ui/dist-e2e` (git-ignored,
never deployed) and serves it on port 4273 (override with `E2E_PORT`). Earlier
it wrote to `ui/dist` on port 4173, so running the e2e suite silently replaced
the local build: a running `vite preview` then called itself instead of the
API and showed `Unexpected token '<', "<!doctype "... is not valid JSON`. If
you see that error, rebuild with `npm --prefix ui run build`.
