# Customer Service Assistant

This PoC processes customer Gmail or manually entered requests for shipment documents and order status. The API classifies incoming email, retrieves matching order context and shipment documents stored in SAP HANA, creates reviewable drafts with HANA-backed attachments when applicable, and waits for a user to approve or reject each draft in the UI.

- **Frontend:** UI5 Web Components, plain JavaScript, Vite
- **Backend:** FastAPI, Pydantic, SQLAlchemy HANA, LangGraph
- **Runtime stores:** SAP HANA for documents, source emails, extractions, draft rows, fetch state, and history
- **Gmail access:** SAP BTP Destination service with an OAuth2 refresh-token destination

## Project Structure

```text
project-root/
├── api/                  # FastAPI backend application
├── approuter/            # SAP Application Router (sign-in, CSRF, public showcase guard)
├── data/                 # data/anonymized/ holds the demo shipment files read by the HANA setup script
├── scripts/              # setup_local_bindings.py: vcap-local.json, HANA and public-proxy services
├── ui/                   # UI5 Web Components frontend application
├── deploy.sh             # ./deploy.sh [private|public]
├── manifest.yaml         # PRIVATE deployment with SAP BTP sign-in (XSUAA)
├── manifest-public.yaml  # PUBLIC showcase deployment without sign-in
├── services.json         # Service instance names per binding (no secrets)
└── xs-security.json      # XSUAA scope, role template and Role Collection
```

## Security Model

- **Sign-in:** the private deployment puts a SAP Application Router in front of the UI. Users sign in through SAP BTP (XSUAA); the router forwards `/api/*` with the user's JWT, and the API validates it with `sap-xssec` and requires the scope granted by the Role Collection `shipment-document-request-agent_User`. No key or token is compiled into the browser bundle. Every approve/reject stores the reviewer in `decided_by` / `decided_at`, and every write is logged as `security_event action=api_write user=<id>`. See [User Sign-In](#user-sign-in).
- **Credentials:** AI Core, HANA, Destination and XSUAA credentials come only from Cloud Foundry service bindings (`VCAP_SERVICES`). `api/.env` holds non-secret settings only; `api/.cfignore` keeps it and `vcap-local.json` out of the droplet. HANA connections always use TLS with certificate validation. See [Service Bindings](#service-bindings).
- **Public showcase:** `manifest-public.yaml` runs the same code without sign-in for demos. Single-use tickets in the router, a server-side proxy credential and an API allowlist stop direct API calls and scripted abuse, but anyone with the URL can use every operation (including sending emails). Stop the public apps after demos. See [Public Showcase](#public-showcase).

### Service Bindings

The API reads every credential from the `VCAP_SERVICES` variable that Cloud Foundry injects for each service bound in the manifest. Nothing secret lives in `api/.env`, in `cf set-env` variables or in `deploy.sh`. On a laptop, `scripts/setup_local_bindings.py` writes the same JSON structure into `vcap-local.json` at the repository root (mode 0600, gitignored and cfignored) from service keys; the API ignores that file in Cloud Foundry and whenever `APP_ENV=production`.

| Kind | Instance (`services.json`) | Type | Credential keys used |
|---|---|---|---|
| `aicore` | `ai-core-internal-ai4u` | managed, `binding_name: aicore` | `serviceurls.AI_API_URL`, `url`, `clientid`, `clientsecret` |
| `hana` | `shipment-document-request-agent-hana` | user-provided, tag `hana` | `host`, `port`, `user`, `password`, optional `schema` (becomes the connection's `currentSchema` when the tables live in another schema than the login user's) |
| `destination` | `shipment-document-request-destination` | managed `destination` | `uri`, `url`, `clientid`, `clientsecret` |
| `cloud-logging` | `Cloud Logging` | managed | used by the platform log drain |
| `xsuaa` | `shipment-document-request-agent-xsuaa` | managed `xsuaa` `application` (private only) | used by `sap-xssec` |
| `public-proxy` | `shipment-document-request-agent-public-proxy` | user-provided (public only) | `proxy_token` |

`get_service_credentials(kind)` picks a binding whose `binding_name` equals the kind, then user-provided services tagged with the kind, then the managed service label; several matches at one level raise an error instead of guessing. A missing or invalid binding makes the API answer HTTP 503 with a message that contains no credential values. HANA connections use `encrypt=True` and `sslValidateCertificate=True`.

`scripts/setup_local_bindings.py` commands: `local` (default; creates missing service keys and writes `vcap-local.json`), `status`, `hana-ups` (creates or updates the HANA user-provided service from `api/.env`), and `public-proxy` (creates the proxy credential service; `--rotate` replaces its value). Related files: `api/app/integrations/service_bindings.py`, `api/app/integrations/ai_core.py`, `api/app/integrations/hana_db.py`, `services.json`, `api/.cfignore`.

### User Sign-In

```text
Browser --> shipment-document-request-agent-private-ui (SAP Application Router)
              session cookie, XSUAA sign-in, scope check, CSRF on /api/*
              '-- /api/* --> shipment-document-request-agent-private-api (FastAPI)
                               + Authorization: Bearer <user JWT>
                               require_user: sap-xssec validates the JWT and $XSAPPNAME.User
```

`AUTH_MODE` selects how the API identifies callers: `xsuaa` (default, also when unset), `local` (fixed user `local-developer`, refused when `APP_ENV=production`) or `public` (fixed user `public`, see [Public Showcase](#public-showcase)). The API fails closed: without an XSUAA binding every protected call answers 500.

One scope, `$XSAPPNAME.User`, in role template `User`, is granted by the Role Collection `shipment-document-request-agent_User` (`xs-security.json`). Every route except `GET /api/health` requires it.

| Call | Without a session | Valid session, no Role Collection | Valid session with role |
|---|---|---|---|
| Browser page | Redirect to SAP BTP sign-in | 403 from the approuter | UI |
| `/api/*` through the approuter (AJAX) | 401 (UI shows "Your session has expired") | 403 | Response |
| API route called directly, no or invalid JWT | 401 | 403 | Response |

`GET /api/me` returns the signed-in user (`user_id`, `email`, names, `sign_in_required`); the shell bar shows the initials and a **Sign Out** item that opens `/do/logout` and then `/logout.html`. For CSRF, `ui/src/services/api.js` fetches a token from `GET /api/me` with `X-CSRF-Token: Fetch` before the first write, sends it on every write and refreshes it once when the approuter answers 403 with `X-CSRF-Token: Required`. Refused calls are logged as `security_event action=auth_rejected` (never with the token). A 403 right after sign-in usually means the Role Collection is not assigned yet; sign out and in again after assigning it. Related files: `api/app/security.py`, `api/app/routers/user_session.py`, `xs-security.json`, `approuter/start.js`, `approuter/xs-app.json`, `ui/src/modules/userSession.js`, `ui/public/logout.html`.

### Public Showcase

`./deploy.sh public` deploys the same code from `manifest-public.yaml` without sign-in. Visitors can use every operation of the private app on the same bindings: approve sends a real email through the Gmail destination, fetch-new reads the configured mailbox and clear history deletes the shared history. Stop the public apps when no demo is running. None of the protection layers puts a credential in the browser, and none identifies people; they stop direct API calls, replayed or scripted requests and runaway usage.

| Layer | File | What it does |
|---|---|---|
| Ticket guard | `approuter/public-guard.js` | Every API call except `GET /api/health` and `GET /api/me` needs a single-use ticket bound to a `__Host-` HttpOnly session cookie, the method and the path. Tickets live 30 s and are deleted before forwarding, so a replay gets 403. Origin / Sec-Fetch-Site checks; budgets of 90 tickets per session and 300 per router per minute (429). |
| Proxy credential | `approuter/public-proxy.js` | Adds `X-Public-Proxy-Token` from the user-provided service `shipment-document-request-agent-public-proxy`, only for the configured HTTPS API destination; values sent by the browser are dropped. |
| API allowlist | `api/app/public_access.py` | ASGI middleware, active only with `AUTH_MODE=public`. 403 without exactly one matching token (constant-time compare); 404 for operations not in `PUBLIC_REQUESTS`; JSON bodies up to 512 KiB (413), other content types 415; `/docs` and `/openapi.json` off. Startup fails without a valid binding. |
| Fixed identity | `api/app/security.py` | Every request is the user `public`, so `decided_by` and the `security_event` log lines show `public`. |

`tests/test_public_access.py` compares `PUBLIC_REQUESTS` with the private app's routes, so a new route fails the test until someone decides whether to expose it. Keep the public UI at one instance: tickets and budgets live in memory. After a public deploy, a direct call to the public API's `/api/me` must answer 403 (`deploy.sh` checks this). Rotate the proxy credential with `.venv/bin/python scripts/setup_local_bindings.py public-proxy --rotate`, then `cf restage` both public apps.

### Background Email Processing

**Fetch new emails** and **Load scenario emails** start background runs: the API answers `202 Accepted`, processes the emails in parallel (`FETCH_MAX_WORKERS`, default 4) and the UI polls `GET /api/document-requests/emails/fetch-status?source=gmail|scenarios` for live progress. Manual single emails stay synchronous.

- Each email gets its own short transactions (claim, store extraction, create draft); the LLM call runs outside any transaction, and a failed email becomes a `failed` review draft instead of rolling back the batch.
- A conditional `UPDATE` on `document_request_fetch_state` allows one run per source (HTTP 409 for a second click or a second instance); a run still marked "running" after 30 minutes (`RUN_STALE_AFTER` in `api/app/document_requests/processing.py`) is treated as crashed.
- Approve and reject lock the draft row and re-check its status (HTTP 409 when already decided), so a double click cannot send twice.
- The Gmail watermark is kept on failure and set to the run start on success; a run lists at most `FETCH_MAX_MESSAGES` messages (default 200).
- Runs execute in a thread pool inside the API process, so a run is lost if the Cloud Foundry instance restarts mid-run.

## Prerequisites

- Node.js and npm
- Python 3.12 or compatible project virtual environment
- Cloud Foundry CLI (`cf`) logged in to the target org and space
- In that space: an SAP AI Core instance (`ai-core-internal-ai4u`), a Destination service instance (`shipment-document-request-destination`), a Cloud Logging instance (`Cloud Logging`) and an SAP HANA Cloud database user
- SAP BTP CLI (`btp`) or the BTP cockpit to assign Role Collections

Instance names are configured in `services.json`; adjust them and its `target` block for your landscape.

## Local Setup

Create the local settings files (non-secret values only):

```bash
cp api/.env.example api/.env
cp ui/.env.example ui/.env
```

`api/.env` sets `AUTH_MODE=local`, so every local request is the fixed user `local-developer` (the API refuses this mode when `APP_ENV=production`). `ui/.env` only points the Vite dev server at the local API.

Install dependencies:

```bash
source .venv/bin/activate
python -m pip install -r api/requirements.txt
npm install --prefix ui
```

Create the HANA user-provided service once (reads the `HANA_*` values from `api/.env` through a temporary 0600 file and never prints them). The tables live in schema `AICOE` while the login user is another one, so set `HANA_SCHEMA="AICOE"` in `api/.env` and pass `--with-schema`; the binding's `schema` becomes the connection's `currentSchema`:

```bash
.venv/bin/python scripts/setup_local_bindings.py hana-ups --env-file api/.env --with-schema
```

Write `vcap-local.json` (gitignored, mode 0600) from service keys of the bound instances:

```bash
cf login -a https://api.cf.eu10-005.hana.ondemand.com --sso
.venv/bin/python scripts/setup_local_bindings.py
.venv/bin/python scripts/setup_local_bindings.py status
```

Service keys often rotate; run the command again when local calls start failing with 401.

## Gmail Destination And VCAP_SERVICES

The API does not store Google OAuth JSON locally. It expects `VCAP_SERVICES` from a bound SAP BTP Destination service and then resolves the Gmail destination configured by `GMAIL_DESTINATION_NAME`.

Create the Cloud Foundry Destination service instance in the target org and space:

```bash
cf login -a https://api.cf.eu10-005.hana.ondemand.com --sso
cf marketplace -s destination
cf create-service destination lite shipment-document-request-destination
cf services
```

If the `lite` plan is not available in your landscape, use the plan shown by `cf marketplace -s destination`.

The application can reuse the existing subaccount-level destination `GMAIL_API_READONLY` shown in the BTP cockpit. The name is not a technical limitation. What matters is that the `GMAIL_REFRESH_TOKEN` value was authorized with scopes that allow the app to list and read messages, create Gmail drafts with attachments, send drafts, and delete rejected drafts. If the refresh token was minted with read-only scopes only, Gmail will allow inbox reads but return an authorization error when the app tries to create, send, or delete a draft.

Draft creation uses the standard Gmail REST API endpoint `POST /gmail/v1/users/{userId}/drafts`; there is no separate send-mail API for creating the draft. Google requires one of these OAuth scopes for draft creation:

- `https://www.googleapis.com/auth/gmail.compose`
- `https://www.googleapis.com/auth/gmail.modify`
- `https://mail.google.com/`

Current expected destination:

```text
Name: GMAIL_API_READONLY
Type: HTTP
Proxy Type: Internet
URL: https://gmail.googleapis.com/gmail/v1
Authentication: OAuth2RefreshToken
Client ID: <Google OAuth client id>
Client Secret: <Google OAuth client secret>
Token Service URL: https://oauth2.googleapis.com/token
Token Service URL Type: Dedicated
Use default client trust store: enabled
Additional Property: GMAIL_REFRESH_TOKEN=<fresh Google refresh_token>
```

If draft operations fail with `HTTP 403` and an insufficient-scope message, keep the same destination but replace `GMAIL_REFRESH_TOKEN` with a fresh token granted compose/send draft access, or duplicate the destination under a clearer name such as `GMAIL_API_COMPOSE` and update `GMAIL_DESTINATION_NAME`.

Locally, the Destination credentials come from `vcap-local.json` like every other binding. In Cloud Foundry, `VCAP_SERVICES` is supplied by the `services` bindings in the manifests.

## HANA Seeding

The API creates any missing table and column in the binding's schema when it starts (it never drops anything), so a new landscape works without this script. The script is only needed to load the demo data.

The runtime API never reads shipment documents from disk. The script connects with the `hana` binding (`vcap-local.json` locally) and skips symlinks and files over 20 MB. The setup script reads anonymized local scenario files from `data/anonymized/`, clears previously seeded order/document rows by default, stores PDF metadata plus binary content in HANA, parses scenario `.eml` tables, and derives order status from HANA line rows.

```bash
cd api
../.venv/bin/python scripts/setup_hana_document_request_data.py
```

Reset and reload the PoC tables:

```bash
cd api
../.venv/bin/python scripts/setup_hana_document_request_data.py --drop-existing
```

## Run Locally

Backend:

```bash
cd api
../.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Frontend:

```bash
cd ui
npm run dev -- --host 127.0.0.1 --port 5173
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). Use **Fetch new emails** to process Gmail messages, then approve or reject draft responses. Fetches and scenario loads run in the background: the UI shows live progress ("Processing X of Y emails") and refreshes the draft list as drafts appear.

For local testing without Gmail/BTP Destination configured, use the **Manual email** form or **Load scenario emails**. These paths create review rows even when Gmail draft creation is unavailable. **Fetch new emails** remains Gmail-dependent and will return a service error if the Gmail destination is not configured.

## Deployment

Two deployments share the code and the bindings:

| | Private (default) | Public showcase |
|---|---|---|
| Command | `./deploy.sh` or `./deploy.sh private` | `./deploy.sh public` (asks to type `public`, or pass `--yes`) |
| Manifest | `manifest.yaml` | `manifest-public.yaml` |
| UI app / URL | `shipment-document-request-agent-private-ui` / `https://shipment-document-request-agent-private.cfapps.eu10-005.hana.ondemand.com` | `shipment-document-request-agent-ui` / `https://shipment-document-request-agent.cfapps.eu10-005.hana.ondemand.com` |
| API app | `shipment-document-request-agent-private-api` | `shipment-document-request-agent-api` |
| Sign-in | SAP BTP (XSUAA), Role Collection `shipment-document-request-agent_User` | None (`AUTH_MODE=public`) |
| Extra service | `shipment-document-request-agent-xsuaa` (created from `xs-security.json`) | `shipment-document-request-agent-public-proxy` (random proxy credential) |

Before deploying:

1. Confirm every instance in `services.json` exists in the target space (the script checks this and stops otherwise).
2. Confirm the subaccount destination `GMAIL_API_READONLY` exists and has a valid `GMAIL_REFRESH_TOKEN` with draft permissions.
3. Log in to Cloud Foundry:

```bash
cf login -a https://api.cf.eu10-005.hana.ondemand.com --sso
```

Deploy the private version:

```bash
./deploy.sh
```

The script reads only non-secret settings from `api/.env` (parsed, never executed), creates or updates the XSUAA service from `xs-security.json`, builds the UI into `approuter/resources` with same-origin API calls, and runs `cf push --redact-env`. Then grant access:

```bash
btp assign security/role-collection shipment-document-request-agent_User --to-user <user-email> --subaccount <subaccount-id>
```

Deploy or stop the public showcase:

```bash
./deploy.sh public
cf stop shipment-document-request-agent-api && cf stop shipment-document-request-agent-ui
```

Override optional deployment values:

```bash
FETCH_MAX_DAYS=14 ./deploy.sh
DOCUMENT_REQUEST_FROM_EMAIL=documents@example.com ./deploy.sh
```

Optional API settings (manifest `env` or `cf set-env`, non-secret): `FETCH_MAX_MESSAGES` (default 200 messages per fetch run) and `ALLOW_COUNTRY_DOCUMENT_FALLBACK` (default `false`: emails without a sales order get no automatic attachments).

First deployment in a new space: create the Destination service instance (`cf create-service destination lite shipment-document-request-destination`), recreate the subaccount destination `GMAIL_API_READONLY` in that subaccount, create the HANA user-provided service with `setup_local_bindings.py hana-ups`, and check that the AI Core and Cloud Logging instance names in `services.json` exist. If the SAP HANA Cloud instance restricts allowed connections by IP, add the egress IP ranges of the new Cloud Foundry landscape.

The application moved from `eu10-004` to `eu10-005`. The old apps in `eu10-004` still run the build with the shared API key; stop and delete them once the new deployment works:

```bash
cf login -a https://api.cf.eu10-004.hana.ondemand.com --sso
cf delete shipment-document-request-agent-api -r -f
cf delete shipment-document-request-agent-ui -r -f
```

## Tests

Backend, deployment and security tests:

```bash
.venv/bin/python -m pytest tests -v
```

Approuter and frontend tests, and the bundle check (must print nothing):

```bash
node --test approuter/tests/*.test.js
npm --prefix ui test
cd ui && VITE_API_BASE_URL="" npm run build && grep -rEi "x-api-key|api_key|proxy_token" dist
```
