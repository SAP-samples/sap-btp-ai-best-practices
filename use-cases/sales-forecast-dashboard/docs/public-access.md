# Public showcase deployment (no sign-in)

## What it is

A second deployment of the same code, next to the private sign-in deployment,
that anyone with the URL can use without signing in. Selected with:

```bash
./deploy.sh public
```

| | Private (default) | Public showcase |
|---|---|---|
| Command | `./deploy.sh` / `./deploy.sh private` | `./deploy.sh public` (asks you to type `public`; `--yes` for CI) |
| Manifest | `manifest.yaml` | `manifest-public.yaml` |
| Apps | `sales-forecast-dashboard-private-api` / `-private-ui` | `sales-forecast-dashboard-api` / `-ui` (the original names) |
| URL | `https://sales-forecast-dashboard-private-ui.<apps-domain>` | `https://sales-forecast-dashboard-ui.<apps-domain>` |
| Sign-in | SAP BTP (XSUAA) + Role Collection | none; every visitor is the fixed user `public` |
| `AUTH_MODE` | `xsuaa` | `public` |
| Router routes | `approuter/xs-app.json` | `approuter/xs-app.public.json` |
| Bindings | AI Core, HANA, XSUAA | AI Core, HANA, public proxy credential |

## Decisions (2026-12-23)

- **Operations: full parity.** Anonymous visitors may call every operation of
  the private app: dashboard reads, the AI chatbot (spends AI Core tokens),
  `POST /api/admin/regenerate-data`, `GET /api/admin/memory` and the four
  `/api/regressor/*` pipeline calls. The regressor file paths are confined to
  the regressor workspace (finding F22-02437), so visitors cannot read or
  overwrite other files on the container.
- **Data: the same HANA binding as private.** Visitors see the same
  (anonymized) tables. The data regeneration writes only the dashboard JSON
  snapshot of the public API container, not HANA.
- **Naming: the public showcase keeps the original app names and URL**; the
  private deployment moved to the `-private` names.
- **No "public demo" notice** was added to the UI.

## Risks you accept with this deployment

- The layers below do **not** authenticate people. Anyone with the URL can use
  every allowed operation, within the router's rate limits.
- AI Core consumption is paid by the subaccount; the per-session (90/min) and
  per-router (300/min) ticket budgets limit, but do not prevent, cost.
- All visitors share the identity `public`: a visitor who learns another
  visitor's chat session id or file name (both random/timestamped) can open it.
- Keep the apps stopped when no demo is running:

  ```bash
  cf stop sales-forecast-dashboard-api && cf stop sales-forecast-dashboard-ui
  ```

## How it is protected (three layers, no credential in the browser)

| Layer | File | What it does |
|---|---|---|
| Ticket guard | `approuter/public-guard.js` | Every API call except `GET /api/health` and `GET /api/me` needs a single-use ticket. The UI gets it from `GET /api/me` with `X-CSRF-Token: Fetch` + `X-Operation-Method/-Path`. Tickets are bound to a `__Host-` HttpOnly session cookie, the method and the (URL-decoded) path, last 30 s and are deleted before forwarding (replay = 403). Checks Origin/`Sec-Fetch-Site`; budgets answer 429. |
| Proxy credential | `approuter/public-proxy.js` | Adds `X-Public-Proxy-Token` from the user-provided binding tagged `sales-forecast-dashboard-public-proxy`, only for the HTTPS API destination; browser values are dropped. |
| API allowlist | `api/app/public_access.py` | ASGI middleware, outermost, only with `AUTH_MODE=public`. 403 without exactly one matching token (constant-time compare), header removed before routing; 404 for operations outside `PUBLIC_REQUESTS`; JSON bodies up to 512 KiB (413/415); WebSockets closed; `/docs` and `/openapi.json` off. The app does not start without a valid binding. |

Id path segments (`{dma_name}`, `{store_id}`, `{session_id}`, `{filename}`)
accept Unicode word characters plus space and `. , : ' & ( ) -` (no slash,
no leading dot), because DMA names such as `NEW HAVEN` are path segments.

## Inputs and outputs

| Call | Result |
|---|---|
| Browser on the public URL | the app, no sign-in; `GET /api/me` returns `user_id: "public"`, `sign_in_required: false` |
| Direct call to `https://sales-forecast-dashboard-api.../api/...` | **403** (no proxy credential) |
| Router call without a ticket, or a replayed ticket | **403** |
| Too many tickets | **429** with `Retry-After: 60` |
| Operation not in `PUBLIC_REQUESTS` | **404** |
| `GET /api/health` | 200 (Cloud Foundry health check) |

## Files

| File | Role |
|---|---|
| `manifest-public.yaml` | public apps, `AUTH_MODE: public`, proxy binding on both apps, one router instance |
| `approuter/xs-app.public.json`, `public-guard.js`, `public-proxy.js`, `start.js` | router routes and the two middlewares (selected by `XS_APP_CONFIG`) |
| `api/app/public_access.py` | `PUBLIC_REQUESTS`, `PublicAccess`, `proxy_token()` |
| `api/app/main.py` | docs off and `PublicAccess` added last when `AUTH_MODE=public` |
| `api/app/security.py` | `PUBLIC_USER` for `AUTH_MODE=public` |
| `ui/src/services/api.js` | per-call tickets when built with `VITE_DEPLOY_TARGET=public`; anonymous calls never retried |
| `scripts/setup_local_bindings.py public-proxy [--rotate]` | creates/checks/rotates the proxy credential (never printed, never local) |
| `deploy.sh`, `scripts/deploy_functions.sh` | `parse_deploy_target`, `confirm_public_deployment`, `verify_public_deployment` |
| `services.json` | `xsuaa` scoped to `["private"]`, `public-proxy` to `["public"]` |

## Rollout (you run these)

The apps that currently run under the original names were deployed with the
old API key build. Replace them with the public build, then remove the old
variables (a manifest never removes variables set by an earlier push):

```bash
./deploy.sh public
```

```bash
for v in API_KEY API_BASE_URL AICORE_AUTH_URL AICORE_CLIENT_ID AICORE_CLIENT_SECRET AICORE_BASE_URL HANA_ADDRESS HANA_PORT HANA_USER HANA_PASSWORD HANA_ENCRYPT HANA_SCHEMA; do cf unset-env sales-forecast-dashboard-api "$v"; done
```

```bash
for v in VITE_API_KEY VITE_API_BASE_URL VITE_APP_HOST; do cf unset-env sales-forecast-dashboard-ui "$v"; done
```

```bash
cf restage sales-forecast-dashboard-api && cf restage sales-forecast-dashboard-ui
```

If you do not want the showcase running yet, stop the old apps instead, so
the old key build does not keep serving on the original URL.

Rotate the proxy credential (both public apps restage, short interruption):

```bash
.venv/bin/python scripts/setup_local_bindings.py public-proxy --rotate
```

```bash
cf restage sales-forecast-dashboard-api && cf restage sales-forecast-dashboard-ui
```

## How to test

```bash
cd api && ../.venv/bin/python -m pytest -q tests/test_public_access.py tests/test_deployment.py
```

```bash
cd approuter && node --test tests/*.test.js
```

```bash
cd ui && npm test && VITE_DEPLOY_TARGET=public VITE_API_BASE_URL="" npm run build && grep -rEi "proxy_token|x-public-proxy-token" dist
```

- `tests/test_public_access.py`: parity with the private routes (fails when a
  route is added without a decision), 403/404/413/415, header removal, DMA
  names with spaces, startup failure without the binding.
- `approuter/tests/public-guard.test.js`: tickets bound to session/method/path,
  replay refused, budgets, encoded vs decoded paths.
- `tests/test_deployment.py`: `./deploy.sh public` refuses without
  confirmation and pushes `manifest-public.yaml` with the proxy binding.
- The last grep must print nothing.
