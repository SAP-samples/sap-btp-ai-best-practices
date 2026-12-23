# Email Price Change Review Assistant

This repository contains a working price-change review assistant for supplier emails.
It ingests Gmail messages or manually submitted emails, extracts requested price
changes with SAP GenAI Hub, resolves supplier/material context through HANA and
S/4HANA, and gives reviewers a UI to edit, approve, or reject draft price changes.

Last updated: `2026-12-22`.

## Current state

- `api/`: FastAPI backend. It owns Gmail ingestion, manual email processing,
  attachment handling, HANA persistence, S/4 lookup/write integration, progress
  reporting, and protected JSON APIs.
- `ui/`: Vite SPA using UI5 Web Components. It provides the incoming request
  review queue and the approved/rejected history page.
- `approuter/`: SAP Application Router. Signs users in through SAP BTP
  (XSUAA), serves the built UI and forwards `/api/*` with the user's JWT. See
  [docs/user-authentication.md](docs/user-authentication.md).
- `deploy.sh`: manual Cloud Foundry deployment helper. It creates or updates the
  XSUAA instance from `xs-security.json`, builds the UI into
  `approuter/resources`, and runs `cf push`. Credentials come from service
  bindings only; see [docs/service-bindings.md](docs/service-bindings.md).
- `manifest.yaml`: Cloud Foundry manifest for the API and the approuter (UI)
  apps and their service bindings. The current technical app names and routes
  still use the legacy `email-price-classifier-*` identifiers.

## Repository layout

```text
.
├── api/
│   ├── app/
│   │   ├── main.py
│   │   ├── routers/price_changes.py
│   │   ├── routers/user_session.py
│   │   ├── integrations/        # service bindings, AI Core client
│   │   ├── price_changes/
│   │   ├── models/
│   │   ├── public_access.py     # public deployment allowlist middleware
│   │   └── security.py          # XSUAA JWT validation (require_user)
│   ├── scripts/
│   │   ├── setup_hana_demo_data.py
│   │   ├── encode_google_oauth.py
│   │   └── s4_connectivity_probe.py
│   ├── seed_data/
│   ├── .env.example
│   ├── .cdsrc-private.json
│   └── requirements.txt
├── ui/
│   ├── src/
│   │   ├── main.js
│   │   ├── routes.js
│   │   ├── services/api.js
│   │   └── pages/
│   ├── tests/
│   ├── .env.example
│   └── package.json
├── approuter/                # SAP Application Router (UI app, private and public routes)
├── docs/
├── scripts/
│   └── setup_local_bindings.py  # writes vcap-local.json for local dev
├── tests/
├── deploy.sh
├── manifest.yaml             # private deployment (XSUAA sign-in)
├── manifest-public.yaml      # public showcase deployment (no sign-in)
├── services.json             # service instance names (no secrets)
└── xs-security.json          # XSUAA scope, role template, Role Collection
```

## Backend API

The FastAPI app starts from `api/app/main.py` and mounts
`api/app/routers/price_changes.py` under `/api`. Every route except
`GET /api/health` requires a signed-in SAP BTP user holding the
`email-price-classifier_User` Role Collection: the approuter forwards the
user's JWT and `api/app/security.py` validates it (401 without a valid token,
403 without the role). Edits, approvals and rejections are recorded with the
user's logon name (`last_edited_by`, `reviewed_by`). See
[docs/user-authentication.md](docs/user-authentication.md).

Current endpoints:

- `GET /api/health`
- `GET /api/me`
- `POST /api/emails/fetch-new`
- `POST /api/emails/manual`
- `POST /api/emails/manual-with-attachments`
- `POST /api/processing-runs`
- `GET /api/processing-runs/{processing_run_id}`
- `GET /api/email-attachments/{attachment_id}/download`
- `GET /api/price-change-drafts`
- `GET /api/price-change-history`
- `DELETE /api/price-change-history`
- `PATCH /api/price-change-drafts/{draft_id}`
- `POST /api/price-change-drafts/{draft_id}/approve`
- `POST /api/price-change-drafts/{draft_id}/reject`

Important backend modules:

- `api/app/price_changes/gmail_service.py`: Gmail REST access through BTP
  Destination.
- `api/app/price_changes/btp_destination.py`: Destination service binding and
  runtime destination resolution.
- `api/app/price_changes/extraction_service.py`: email and attachment
  extraction entry point.
- `api/app/price_changes/batch_resolution.py`: batch draft generation flow.
- `api/app/price_changes/repositories.py`: HANA persistence.
- `api/app/price_changes/s4_lookup.py`: S/4 lookup access.
- `api/app/price_changes/s4_price_write.py`: S/4 approval write path.
- `api/app/price_changes/settings.py`: non-secret runtime settings.
- `api/app/integrations/service_bindings.py`: credentials from CF service
  bindings (`VCAP_SERVICES`, or `vcap-local.json` locally).
- `api/app/security.py`: XSUAA user authentication.

## Frontend UI

The UI lives in `ui/` and is a Vite application. `ui/src/services/api.js` reads
only `VITE_API_BASE_URL` (empty in deployed builds, so calls go to the same
origin through the approuter). No credential is compiled into the bundle.

Routes are defined in `ui/src/routes.js`:

- `home`: incoming requests and draft review.
- `past`: approved/rejected history.

Common commands:

```sh
cd ui
npm install
npm run dev
npm run build
```

## Local setup

Create environment files (non-secret settings only):

```sh
cp api/.env.example api/.env
cp ui/.env.example ui/.env
```

Set `AUTH_MODE=local` in `api/.env` (every request is the fixed user
`local-developer`), the `GMAIL_*`/`S4_*` settings, and, for S/4 access from a
laptop, the local-only `S4_BASE_URL`/`S4_USERNAME`/`S4_PASSWORD` values.

Write the local service bindings (AI Core, HANA, Destination) from the CF
space named in `services.json`:

```sh
cf login -a https://api.cf.eu10-005.hana.ondemand.com --sso
.venv/bin/python scripts/setup_local_bindings.py
```

This creates the gitignored `vcap-local.json` (mode 0600). See
[docs/service-bindings.md](docs/service-bindings.md).

Create or refresh the HANA demo schema:

```sh
cd api
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/setup_hana_demo_data.py --seed-dir seed_data
```

Use `--drop-existing` only when you intentionally want to rebuild the demo
tables.

Run the API (it reads `vcap-local.json` automatically):

```sh
cd api
source .venv/bin/activate
uvicorn app.main:app --reload
```

Run the UI:

```sh
cd ui
npm install
npm run dev
```

## Local BTP Destination binding

The Destination service credentials used for Gmail are part of
`vcap-local.json` (see above); `cds bind` is no longer needed. The backend uses
`DESTINATION_SERVICE_NAME`, `GMAIL_DESTINATION_NAME`, `GMAIL_DESTINATION_LEVEL`
and `GMAIL_REFRESH_TOKEN_PROPERTY` to resolve the Gmail runtime destination.

## Cloud Foundry deployment

Do not deploy automatically from an agent session. A developer should run the
deployment manually.

Two deployments share the same code and run side by side:

| Deployment | Command | Manifest | Apps | URL |
|---|---|---|---|---|
| private (XSUAA sign-in) | `./deploy.sh` or `./deploy.sh private` | `manifest.yaml` | `email-price-classifier-private-api`, `email-price-classifier-private-ui` | `https://email-price-classifier-private.cfapps.eu10-005.hana.ondemand.com` |
| public showcase (no sign-in) | `./deploy.sh public` | `manifest-public.yaml` | `email-price-classifier-api`, `email-price-classifier-ui` | `https://email-price-classifier.cfapps.eu10-005.hana.ondemand.com` |

The public showcase uses the default app names and routes; the private
deployment carries `-private`. The public deployment lets anyone with the URL
use every feature, including S/4 price approvals, on the same HANA data. Read
[docs/public-access.md](docs/public-access.md) before deploying it, and stop it
after demos. The rest of this section describes the private deployment.

Current API service bindings (credentials come only from these):

- `ai-core-internal-ai4u` (binding name `aicore`)
- `email-price-classifier-hana` (user-provided, tag `hana`)
- `email-price-classifier-destination`
- `email-price-classifier-connectivity`
- `email-price-classifier-xsuaa` (also bound to the approuter)
- `Cloud Logging`

Private manifest routes:

- `email-price-classifier-private-api.cfapps.eu10-005.hana.ondemand.com`
- `email-price-classifier-private.cfapps.eu10-005.hana.ondemand.com`

Manual helper:

```sh
./deploy.sh
./deploy.sh public
```

Optional overrides:

```sh
FETCH_MAX_DAYS=14 ./deploy.sh
PRICE_CHANGE_AGENT_REASONING_EFFORT=medium ./deploy.sh
CF_TRACE=true ./deploy.sh
```

`deploy.sh` reads only non-secret settings from `api/.env`. It checks that the
active CF API endpoint is `https://api.cf.eu10-005.hana.ondemand.com` and that
every bound service instance exists, creates or updates the XSUAA instance from
`xs-security.json`, builds the UI into `approuter/resources`, and runs
`cf push --redact-env`. After deploying, assign the `email-price-classifier_User`
Role Collection to each reviewer. The one-time migration steps (creating the
HANA user-provided service, removing old `cf set-env` secrets) are in
[docs/service-bindings.md](docs/service-bindings.md).

## Tests

Backend tests:

```sh
.venv/bin/python -m unittest discover -s tests -t .
```

UI and approuter tests:

```sh
npm --prefix ui test
node --test approuter/tests/*.test.js
```

## Known limitations

- The product name is now Email Price Change Review Assistant, but the current
  Cloud Foundry app names, routes, Destination service name, and some older docs
  still use `email-price-classifier`.
- Gmail ingestion depends on a valid BTP Destination with a working Google
  refresh token stored in the configured destination additional property.
- S/4 approval writes require the configured S/4 destination/connectivity path
  or direct S/4 credentials to be available.
- One role (`User`) grants the whole review workflow; the queue is shared by
  all reviewers. Actions are attributed to the signed-in user, but there is no
  per-category or approver-only role yet.
