# User authentication (SAP BTP sign-in with XSUAA)

## What it is

The shared API key between the UI and the FastAPI backend is gone. Users sign
in with SAP BTP (XSUAA) through the **SAP Application Router**, and the API
validates each user's JWT. Access is granted by the Role Collection
`sales-forecast-dashboard_User`.

```
Browser --> sales-forecast-dashboard-private-ui (SAP Application Router)
              session cookie, BTP sign-in, scope check, CSRF on /api/*
              '-- /api/* --> sales-forecast-dashboard-private-api (FastAPI)
                               + Authorization: Bearer <user JWT>
                               require_user: sap-xssec validates JWT + $XSAPPNAME.User
```

## What it is for

- The former key (`VITE_API_KEY`) was compiled into the public JavaScript
  bundle: anyone who opened the UI could read it and call every API route
  directly (finding F22-02425). Now the browser holds no credential at all.
- Every call has a real user identity: chat sessions and agent files are bound
  to their owner (F22-02434, F22-02408), and state-changing calls are written
  to the audit log (F22-02421).
- The API fails closed: an unset `AUTH_MODE` means `xsuaa`; without an XSUAA
  binding every protected call answers 500.

## Role model

One scope and one Role Collection (`xs-security.json`):

| Scope | Role template | Role Collection | Grants |
|---|---|---|---|
| `$XSAPPNAME.User` | `User` | `sales-forecast-dashboard_User` | every route of the app (dashboard, scenario maker, chatbot, regressor and admin routes) |

Admin and regressor routes are not restricted further (decision: single User
role). To add an Admin role later, add a scope/role template/Role Collection
to `xs-security.json` and use `Depends(require_scope("Admin"))` on those
routers.

## Inputs and outputs

| Call | Result |
|---|---|
| `GET /api/health` | 200 without sign-in (Cloud Foundry health check) |
| any other `/api/*` without a token | **401** `Sign-in required` |
| invalid/expired/foreign token, or the old `X-API-Key` header | **401** |
| valid token without the Role Collection | **403** |
| missing XSUAA binding, unknown `AUTH_MODE`, `AUTH_MODE=local` in production | **500** |
| `GET /api/me` | `{user_id, email, given_name, family_name, display_name, sign_in_required}` |
| another user's chat session id | **404** (same as an unknown id) |
| `GET /api/chatbot/files/{name}` of a file not returned to the caller | **404** |

`AUTH_MODE` values (`api/app/security.py`):

- `xsuaa` (default): validate the forwarded JWT.
- `local`: laptop development without BTP sign-in; every request is the fixed
  user `local-developer`. Refused (500) when `APP_ENV=production`.
- `public`: the open showcase (`docs/public-access.md`); every request is the
  fixed user `public`, guarded by the proxy credential and allowlist.

### CSRF

The approuter protects state-changing `/api/*` calls (`csrfProtection: true`).
`ui/src/services/api.js` fetches the token from `GET /api/me` with
`X-CSRF-Token: Fetch` before the first POST/PUT/PATCH/DELETE, sends it on
every write and refreshes it once when the approuter answers
`403` + `X-CSRF-Token: Required`. Every call sends
`X-Requested-With: XMLHttpRequest`, so an expired session answers 401 (banner
"Your session has expired") instead of an HTML login redirect.

## Files

| File | Role |
|---|---|
| `api/app/security.py` | `require_user`, `require_scope`, `AuthenticatedUser`, `AUTH_MODE`, `security_event` log lines on 401/403 |
| `api/app/routers/user_session.py` | `GET /api/me` (identity + CSRF token fetch) |
| `api/app/routers/*.py` | every router uses `dependencies=[Depends(require_user)]` |
| `api/app/agent/session_store.py` | `owner_id` on sessions, `attachment_files`, owner-scoped `get/get_or_create/delete/list_sessions/owns_file` |
| `api/app/routers/chatbot.py` | owner checks; the file route is now protected (the former `public_router` is gone) |
| `api/app/main.py` | mounts `/api/me`, `audit_writes` middleware (`security_event action=api_write user=...`), 503 for binding errors |
| `xs-security.json` | scope, role template, Role Collection, redirect URIs `https://*.__CF_APPS_DOMAIN__/**`, filled in by `deploy.sh` from `CF_APPS_DOMAIN` |
| `approuter/` | `@sap/approuter` app: `xs-app.json` (sign-in + scope on every route except `/logout.html`, CSRF on `/api/*`, logout at `/do/logout`, start page `/dashboard`), `start.js` (SPA history fallback, routes file from `XS_APP_CONFIG`) |
| `ui/public/logout.html` | page after Sign Out (the only route without sign-in) |
| `ui/src/services/api.js` | API client without key: same-origin calls, CSRF, session-expiry listeners, `requestBlob` for attachments |
| `ui/src/modules/user-session.js` | user initials/name on the shellbar, Sign Out item, session-expired banner |
| `manifest.yaml` | private apps `sales-forecast-dashboard-private-api` / `-private-ui`, XSUAA binding, `AUTH_MODE: xsuaa`, approuter destination with `forwardAuthToken: true` |
| `deploy.sh` | `sync_xsuaa_service`, `build_ui_into_approuter`, bundle check; no key generation |

Key snippet (`api/app/routers/dma.py`, the same in every router):

```python
from ..security import require_user

router = APIRouter(prefix="/dma", tags=["dma"], dependencies=[Depends(require_user)])
```

Key snippet (`api/app/routers/chatbot.py`):

```python
session = session_store.get_or_create(session_id, owner_id=user.user_id)  # 404 for other users
...
if not get_session_store().owns_file(filename, owner_id=user.user_id):
    raise HTTPException(status_code=404, detail="File not found")
```

## Local development

1. `api/.env`: set `AUTH_MODE=local` (and keep `APP_ENV=development`).
2. Start the API and the Vite dev server; the UI calls the API directly at
   `http://127.0.0.1:8000`, so there is no approuter and no CSRF:

   ```bash
   cd api && AUTH_MODE=local ../.venv/bin/uvicorn app.main:app --reload --port 8000
   ```

   ```bash
   cd ui && npm run dev
   ```

3. Delete the old `VITE_API_KEY` line from your local `ui/.env` and `API_KEY`
   from `api/.env`; nothing reads them any more.

Troubleshooting: every call answers **500** and the API log shows
`security_event action=auth_misconfigured reason=no_xsuaa_binding` -> your
`api/.env` has no `AUTH_MODE`, so the default `xsuaa` applies on the laptop.
Add `AUTH_MODE=local`. The chatbot then answers **503** "AI Core binding
missing" until you create `vcap-local.json` with
`.venv/bin/python scripts/setup_local_bindings.py` (see
[service-bindings.md](service-bindings.md)); the dashboard works without it.

## Rollout (you run these)

```bash
./deploy.sh
```

```bash
btp assign security/role-collection sales-forecast-dashboard_User --to-user <user-email> --subaccount <subaccount-id>
```

A 403 right after sign-in usually means the Role Collection is not assigned
yet, or the user signed in before the assignment (the token lasts up to 1 h):
sign out and in again.

## How to test

```bash
cd api && ../.venv/bin/python -m pytest -q tests/test_security.py tests/test_chat_session_ownership.py
```

```bash
cd ui && npm test
```

```bash
cd approuter && node --test tests/*.test.js
```

- `tests/test_security.py`: real RS256 JWTs validated by `sap-xssec` (200 with
  identity; 401 missing/bad/expired/garbage/`X-API-Key`; 403 without scope;
  500 misconfiguration; local and public modes) and a sweep asserting that all
  22 protected `/api` operations answer 401 anonymously.
- `tests/test_chat_session_ownership.py`: sessions and files of one user are
  invisible to another.
- Bundle check: `cd ui && VITE_API_BASE_URL="" npm run build && grep -rEi "x-api-key|api_key" dist`
  must print nothing (`deploy.sh` runs the same check).
