# Public showcase deployment (no sign-in)

## What this is

Two deployments of the same code and service bindings run side by side:

| | Private | Public showcase |
|---|---|---|
| Command | `./deploy.sh` or `./deploy.sh private` | `./deploy.sh public` |
| Manifest | `manifest.yaml` | `manifest-public.yaml` |
| UI (Application Router) | `ecn-impact-analysis-dashboard-private-new` | `ecn-impact-analysis-dashboard-new` |
| API | `ecn-impact-analysis-dashboard-api-private-new` | `ecn-impact-analysis-dashboard-api-new` |
| Sign-in | SAP BTP (XSUAA), Role Collection `ecn-impact-analysis-dashboard_User` | none |
| `AUTH_MODE` | `xsuaa` | `public` (fixed user `public`) |
| Bindings | AI Core, HANA, Cloud Logging, XSUAA | AI Core, HANA, Cloud Logging, public proxy credential |

The private deployment is described in [user-authentication.md](user-authentication.md).
The public one is for external demos of the anonymized data set; it never
replaces the private one.

## Decisions (recorded on 2026-12-22)

| Question | Decision | Consequence |
|---|---|---|
| Which operations may anonymous visitors call? | **Full parity** with the private app | Visitors can upload ECNs, run analyses, reassess, chat, run drawing checks, save reviews, **delete ECNs, reset the history, publish/delete Settings workbooks and change the plant settings**. |
| Which data? | **Same HANA binding** as private (`ecn-impact-analysis-dashboard-hana`) | Everything a visitor does changes the records the private reviewers see. Audit rows and `security_event` lines show the user `public`. |
| Which deployment keeps the existing names and URLs? | **Public** keeps `ecn-impact-analysis-dashboard-new` / `-api-new` | The apps running today under those names become the public apps. Private gets the new `-private-new` names. |
| Public demo notice in the UI? | Not added | Ask for one if visitors should see that the instance is shared. |

These answers are also stated in the warning that `./deploy.sh public` prints
before it asks you to type `public`.

### Risks you accept with this setup

- **Anyone with the URL** can use the app; the layers below stop scripted
  abuse and direct API calls, not people.
- **AI Core cost**: every upload starts analyses; chat and drawing checks call
  models. Rate limits cap tickets, not tokens.
- **Data loss**: history reset and ECN delete are reachable by visitors and act
  on the shared HANA data. Keep a re-import path ready
  (`scripts/publish_reference_datasets.py`, [reference-datasets.md](reference-datasets.md)).
- **Stop the public apps after each demo** (see below).

## Three protection layers (no credential in the browser)

```text
Browser --> ecn-impact-analysis-dashboard-new (Application Router, xs-app.public.json)
              1. public-guard.js: single-use ticket per API call, Origin/Sec-Fetch checks, rate limits
              2. public-proxy.js: adds X-Public-Proxy-Token from the router's own binding
              '-- /api/* --> ecn-impact-analysis-dashboard-api-new (AUTH_MODE=public)
                               3. PublicAccess middleware: token check, allowlist, body bounds
```

| Layer | File | What it does |
|---|---|---|
| Ticket guard | `approuter/public-guard.js` | Every API call except `GET /api/health` and `GET /api/me` needs a ticket. The UI gets it from `GET /api/me` with `X-CSRF-Token: Fetch` + `X-Operation-Method` / `X-Operation-Path`. Tickets are bound to a `__Host-` HttpOnly session cookie, the method and the path, last 30 s and are deleted before forwarding (a replay gets 403). Cross-site requests (`Origin`, `Sec-Fetch-Site`, missing `X-Requested-With`) get 403. Budgets: 90 tickets per session and 300 per router per minute (429). |
| Proxy credential | `approuter/public-proxy.js` | Adds `X-Public-Proxy-Token` from the user-provided service tagged `ecn-impact-analysis-dashboard-public-proxy`, only for the configured HTTPS API destination; values sent by the browser are dropped. Startup fails without a valid binding. |
| API allowlist | `api/app/public_access.py` | Active only with `AUTH_MODE=public`. 403 without exactly one matching token (constant-time compare); the header is removed before routing. 404 for operations not in `PUBLIC_REQUESTS`. WebSockets closed. JSON bodies (POST/PUT/PATCH/DELETE) up to 512 KiB (413/415). `multipart/form-data` only on the three upload routes. API docs (`/docs`, `/openapi.json`) are off. `GET /api/health` stays open. Startup fails without the binding. |

Upload limits in the public API (configured upload limit + 1 MiB form overhead):

| Route | Limit |
|---|---|
| `POST /api/uploads` | `MAX_JSON_UPLOAD_BYTES` (128 MiB) + 1 MiB |
| `POST /api/reference-datasets` | `MAX_WORKBOOK_UPLOAD_BYTES` (100 MiB) + 1 MiB |
| `POST /api/drawing-feasibility/assessments` | `DRAWING_MAX_UPLOAD_BYTES` (20 MiB) + 1 MiB |

The UI client switches to tickets when it is built with
`VITE_DEPLOY_TARGET=public` (`deploy.sh` does this) and never retries an
anonymous call.

Ticket budget: the Inbox, ECN detail and Settings pages poll analysis progress
serially every 3 s (20 tickets per minute per open page). 90 per session
covers one polling page plus normal clicking; several tabs of the same browser
share the budget.

### Key code

```python
# api/app/public_access.py
PUBLIC_REQUESTS = frozenset({("GET", "/api/health"), ("GET", "/api/me"), ("GET", "/api/ecns"), ...,
                             ("DELETE", "/api/history"), ("PUT", "/api/plant-settings")})
```

```python
# api/app/main.py (create_app)
if public:
    # Added last, so it runs first: proxy credential, allowlist, body bounds.
    _install_public_access(application)
```

Exact paths are matched before id patterns, so `POST /api/ecns/delete` is never
read as `/api/ecns/{ecn_row_id}`. Id patterns are generated from the route
templates: one segment of `[A-Za-z0-9_-][A-Za-z0-9._:-]{0,127}`.

## Deploy, stop, rotate (run by you)

Deploy (asks you to type `public`; `--yes` skips the prompt):

```bash
./deploy.sh public
```

The first run creates the proxy credential service with
`scripts/setup_local_bindings.py public-proxy` (random 32 bytes, through a
temporary 0600 file, never printed and never copied to `vcap-local.json`).
After the push, the script checks that a direct call to the API route answers
403 and that the router answers as the user `public`.

The running apps on these names were deployed with the old API key in their
bundle and with credentials in their environment. After the first public
deployment, remove those variables:

```bash
cf unset-env ecn-impact-analysis-dashboard-api-new API_KEY
cf unset-env ecn-impact-analysis-dashboard-api-new API_BASE_URL
cf unset-env ecn-impact-analysis-dashboard-api-new AICORE_AUTH_URL
cf unset-env ecn-impact-analysis-dashboard-api-new AICORE_CLIENT_ID
cf unset-env ecn-impact-analysis-dashboard-api-new AICORE_CLIENT_SECRET
cf unset-env ecn-impact-analysis-dashboard-api-new AICORE_BASE_URL
cf unset-env ecn-impact-analysis-dashboard-api-new HANA_ADDRESS
cf unset-env ecn-impact-analysis-dashboard-api-new HANA_PORT
cf unset-env ecn-impact-analysis-dashboard-api-new HANA_USER
cf unset-env ecn-impact-analysis-dashboard-api-new HANA_PASSWORD
cf unset-env ecn-impact-analysis-dashboard-api-new HANA_ENCRYPT
cf restage ecn-impact-analysis-dashboard-api-new
```

If you do not want a public deployment right away, stop the old apps so the
old bundle with the key stops serving:

```bash
cf stop ecn-impact-analysis-dashboard-api-new && cf stop ecn-impact-analysis-dashboard-new
```

Stop after every demo, start again before the next one:

```bash
cf stop ecn-impact-analysis-dashboard-api-new && cf stop ecn-impact-analysis-dashboard-new
cf start ecn-impact-analysis-dashboard-api-new && cf start ecn-impact-analysis-dashboard-new
```

Rotate the proxy credential (both public apps must be restaged together; a
short interruption):

```bash
.venv/bin/python scripts/setup_local_bindings.py public-proxy --rotate
cf restage ecn-impact-analysis-dashboard-api-new
cf restage ecn-impact-analysis-dashboard-new
```

## Gotchas

- **One router instance.** Tickets and budgets live in memory; scaling the
  public UI app above 1 instance breaks tickets until shared storage exists.
- **Keep the UI and guard lists in sync.** `TICKET_FREE_READS` in
  `ui/src/services/api.js` must match `FREE_READS` in
  `approuter/public-guard.js`.
- **A new API route is not public until reviewed.** The parity test fails
  until it is added to `PUBLIC_REQUESTS` (or the decision changes).

## Related files

| File | Role |
|---|---|
| `manifest-public.yaml` | public apps, bindings, `AUTH_MODE=public`, one router instance |
| `deploy.sh` | `parse_deploy_target`, `confirm_public_deployment`, `verify_public_deployment` |
| `approuter/xs-app.public.json`, `public-guard.js`, `public-proxy.js`, `start.js` | router side |
| `api/app/public_access.py`, `api/app/main.py` | API side |
| `api/app/security.py` | `AUTH_MODE=public` -> fixed user `public` |
| `services.json` | `public-proxy` scoped to `["public"]`, `xsuaa` to `["private"]` |
| `scripts/setup_local_bindings.py` | `public-proxy [--rotate]` |

## How to test

```bash
PYTHONPATH=api .venv/bin/python -m pytest -q tests/unit/test_public_access.py \
    tests/unit/test_deployment_config.py tests/unit/test_setup_local_bindings.py
node --test approuter/tests/*.test.js
npm --prefix ui test -- tests/api-auth.test.js
bash tests/test_deploy_ui_build.sh
VITE_DEPLOY_TARGET=public VITE_API_BASE_URL="" npm run build --prefix ui && \
    grep -rEi "proxy_token|x-public-proxy-token|x-api-key" ui/dist
```

`test_public_access.py` covers: the parity test against the private routes,
403 for a missing/wrong/duplicated token, header removal, 404 for unlisted
operations and API docs, literal `/api/ecns/delete`, JSON and DELETE body
bounds (413/415), multipart only on the upload routes with the configured
limits, closed WebSockets, and startup failure without the binding.

After deployment:

```bash
curl -s -o /dev/null -w '%{http_code}\n' https://ecn-impact-analysis-dashboard-api-new.cfapps.eu10-005.hana.ondemand.com/api/me
```

must print `403`.
