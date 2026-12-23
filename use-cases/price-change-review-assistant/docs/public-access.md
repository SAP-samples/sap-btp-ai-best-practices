# Public showcase deployment (no sign-in)

## What it is and why

The application has two deployments that run the same code side by side in
the same Cloud Foundry space:

| Deployment | Command | Manifest | Sign-in | URL |
|---|---|---|---|---|
| private | `./deploy.sh` or `./deploy.sh private` | `manifest.yaml` | SAP BTP (XSUAA) and the `email-price-classifier_User` Role Collection | `https://email-price-classifier-private.cfapps.eu10-005.hana.ondemand.com` |
| public | `./deploy.sh public` | `manifest-public.yaml` | none | `https://email-price-classifier.cfapps.eu10-005.hana.ondemand.com` |

The public showcase uses the default app names and routes
(`email-price-classifier-api`, `email-price-classifier-ui`). The private
deployment carries `-private` (`email-price-classifier-private-api`,
`email-price-classifier-private-ui`).

The public deployment is meant to show the application to external audiences
once the data is anonymized. Nobody signs in, and every visitor works as the
fixed user `public`.

**Scope decisions:**
- **Full parity.** The public build allows every operation of the private
  build: fetch emails, manual emails with attachments, edit, approve, reject
  and delete history.
- **Shared data.** Both deployments bind the same HANA service
  (`email-price-classifier-hana`), so they see and change the same records.

## Risks you accept when it runs

Anyone who has the URL can:

- **approve drafts**, which writes prices into S/4 through BTP Connectivity
- **delete the review history**
- **fetch new emails** from the bound mailbox
- **spend AI Core tokens** on extraction and agent calls
- **change the records that private reviewers work on**

The protection below limits *how* the public API can be reached. It cannot
tell a person from software acting like a visitor. `./deploy.sh public` prints
this warning and asks you to type `public` (or pass `--yes`). **Stop the apps
after each demo:**

```bash
cf stop email-price-classifier-api && cf stop email-price-classifier-ui
```

Audit columns record `reviewed_by = public` and `last_edited_by = public` for
public actions. Security log lines show `user=public`, so public changes can
be told apart from changes by private reviewers.

## How it is protected

The public apps have three layers, ported from the repository template. None
of them puts a credential in the browser.

```
Browser --(ticket + session cookie)--> public approuter --(proxy credential)--> public API
          approuter/public-guard.js      approuter/public-proxy.js              api/app/public_access.py
```

### 1. Single-use request tickets (`approuter/public-guard.js`)

Every API call except `GET /api/health` and `GET /api/me` needs a ticket:

1. The UI (`ui/src/services/api.js`, `publicFetch`) calls `GET /api/me` with
   `X-CSRF-Token: Fetch`, `X-Operation-Method` and `X-Operation-Path`.
2. The guard answers `204` with a random ticket in `X-CSRF-Token`. On first
   use it sets the `__Host-public-session` cookie (Secure, HttpOnly,
   SameSite=Strict, 30 minutes).
3. The next call must carry the ticket. It must match the session, the method
   and the path, and it expires after 30 seconds. The guard deletes the ticket
   *before* it forwards the call, so a replay gets `403`. The UI never retries
   anonymous calls automatically.

```js
tickets.delete(value);
delete h["x-csrf-token"];
delete h.cookie;
return next();
```

`X-Requested-With`, `Sec-Fetch-Site` and `Origin` (`PUBLIC_UI_ORIGIN`) block
cross-site use.

**Budgets (rolling minute):**
- 90 tickets per session and 300 per router instance; above that the guard
  answers `429`.
- Why higher than the template's 20/120: the review page polls processing
  progress every 1.5 s (40 calls a minute) while it also loads drafts.

**Single instance:** tickets and counters live in the router's memory, so the
public UI runs as **one instance** (`instances: 1`). Scaling it out needs
shared ticket storage first.

### 2. Proxy credential (`approuter/public-proxy.js`)

The public router binds the user-provided service
`email-price-classifier-public-proxy` (tag
`email-price-classifier-public-proxy`), which holds
`{"proxy_token": "<64 hex chars>"}`. The router:
- adds the token as `X-Public-Proxy-Token`, only for the configured HTTPS API
  destination (`502` for anything else)
- drops any value the browser sends

Startup fails when the binding is missing, ambiguous or malformed.

### 3. API allowlist and body bounds (`api/app/public_access.py`)

With `AUTH_MODE=public`, `api/app/main.py` installs the `PublicAccess`
middleware in front of CORS and routing. It also turns off `/docs`, `/redoc`
and `/openapi.json`.

```python
values = [value for key, value in scope["headers"] if key.lower() == PROXY_HEADER]
if len(values) != 1 or not compare_digest(values[0], self.token):
    await Response(status_code=403)(scope, receive, send)
    return
```

- **403**: the proxy credential is missing, duplicated or wrong. This is what
  a direct call to `email-price-classifier-api...` gets.
- **The header is removed** before routing, so no handler can log or echo it.
- **404**: operations that are not in `PUBLIC_REQUESTS`.
- **WebSockets** are closed.
- **413/415**: JSON writes are capped at 512 KiB. Only
  `POST /api/emails/manual-with-attachments` accepts `multipart/form-data`, up
  to 5 x 10 MiB plus 1 MiB.
- `GET /api/health` is the only call that skips the credential, so the Cloud
  Foundry health check keeps working.
- The API fails to start without a valid proxy binding.

`require_user` (`api/app/security.py`) returns the fixed `PUBLIC_USER` in this
mode. `/api/me` reports `sign_in_required: false`, so the UI hides Sign Out.

**Adding a route:** the parity test in `tests/test_public_access.py` fails
until the new route is reviewed and added to `PUBLIC_REQUESTS`. If a new route
must stay private, add it to the test as an explicit exception and keep it out
of the list.

## Files

| File | Role |
|---|---|
| `manifest-public.yaml` | Public API and UI apps (default names and routes), bindings without XSUAA, `AUTH_MODE: public`, `XS_APP_CONFIG: xs-app.public.json`. |
| `deploy.sh` | `public` target: confirmation, proxy service, public UI build, push, 403 check. |
| `services.json` | `public-proxy` entry; `deployments` scopes `xsuaa` to private and the proxy to public. |
| `scripts/setup_local_bindings.py` | `public-proxy` command: create, check or `--rotate` the proxy credential. |
| `approuter/xs-app.public.json` | Routes without sign-in; static files never match `/api`, `/docs`, `/redoc`, `/openapi.json`. |
| `approuter/public-guard.js`, `approuter/public-proxy.js`, `approuter/start.js` | Ticket guard, proxy credential, route selection. |
| `api/app/public_access.py`, `api/app/main.py`, `api/app/security.py` | Allowlist middleware, public mode, `PUBLIC_USER`. |
| `ui/src/services/api.js` | Per-call tickets. |

## Deploying, verifying, stopping

```bash
./deploy.sh public
```

**On the first run**, the script:
1. creates `email-price-classifier-public-proxy` with a random value (never
   printed)
2. builds the UI with `VITE_DEPLOY_TARGET=public VITE_API_BASE_URL=""`
3. pushes both public apps

**After the push**, it checks that a direct call to the API answers `403` and
that the router's `/api/me` answers as `public`.

Inputs: the same non-secret `api/.env` settings as the private deployment, and
`cf login` to the target in `services.json`.

Output: the public URL and the `cf stop` command.

**Rotating the proxy credential** (expect a short interruption):

```bash
.venv/bin/python scripts/setup_local_bindings.py public-proxy --rotate
cf restage email-price-classifier-api
cf restage email-price-classifier-ui
```

**Removing the public deployment:**

```bash
cf delete email-price-classifier-api -r
cf delete email-price-classifier-ui -r
cf delete-service email-price-classifier-public-proxy
```

## How to test

Automated:

```bash
.venv/bin/python -m unittest tests.test_public_access tests.test_security tests.test_deployment_configuration tests.test_setup_local_bindings -v
node --test approuter/tests/*.test.js
npm --prefix ui test
VITE_DEPLOY_TARGET=public VITE_API_BASE_URL="" npm --prefix ui run build
grep -rEi "proxy_token|x-public-proxy-token|x-api-key" ui/dist   # must print nothing
```

What they cover:
- route parity between `PUBLIC_REQUESTS` and the private app
- 403, 404, 413 and 415 answers, header removal and WebSocket close
- startup failure without a binding
- ticket binding, replay, expiry, quotas and origin checks
- proxy header injection
- the UI ticket flow
- manifest separation and `deploy.sh` targets

After a manual deploy:
1. Open the public URL without signing in. The app opens without a sign-in page and without Sign Out.
2. Edit a draft. `last_edited_by` in HANA is `public`.
3. In the browser network tab, each data call is preceded by a `204` ticket
   call, and the proxy credential never appears.
4. `curl -i https://email-price-classifier-api.cfapps.eu10-005.hana.ondemand.com/api/price-change-drafts` answers `403`.
