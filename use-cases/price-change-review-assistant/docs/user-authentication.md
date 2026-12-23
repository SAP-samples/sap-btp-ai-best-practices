# User authentication and authorization (SAP BTP XSUAA)

## What it is and why

Users sign in through SAP BTP before they can open the UI or call the API. Every
API call carries the signed-in user's token, and the backend validates it. This
replaces the shared `X-API-Key` and fixes two security findings:

| Finding | Severity | Fix |
|---|---|---|
| Backend's shared API key compiled into the public browser bundle (CWE-798/200/522) | CRITICAL | The key is gone. The browser holds no credential: the SAP Application Router keeps a session cookie and adds the user's JWT to `/api/*` calls server-side. |
| Single shared API key provides no identity, roles, or record-level authorization (CWE-639/862/284) | HIGH | Every call has a validated user identity. Access needs the `email-price-classifier_User` Role Collection. Edits, approvals and rejections are stored with the user (`last_edited_by`, `reviewed_by`), and sensitive actions are logged as `security_event` lines. |

The design follows the team template (`template-react-fastapi-minimal-`):
approuter + XSUAA + `sap-xssec` JWT validation in FastAPI.

This page describes the **private** deployment (`./deploy.sh private`,
`manifest.yaml`). The **public** showcase deployment without sign-in
(`./deploy.sh public`, `manifest-public.yaml`) is described in
[public-access.md](public-access.md).

### Authentication modes (`AUTH_MODE`)

| Mode | Used by | Identity | Production |
|---|---|---|---|
| `xsuaa` (default) | `manifest.yaml` | validated user JWT | yes; fails closed without an XSUAA binding |
| `local` | laptops (`api/.env`) | fixed `local-developer` | refused with `500` |
| `public` | `manifest-public.yaml` | fixed `public`, after the `PublicAccess` proxy credential check | yes, as an explicit deployment choice |

## How it works

```
Browser --> email-price-classifier-private-ui  (SAP Application Router, approuter/)
              | 1. No session: redirect to SAP BTP sign-in (XSUAA / corporate IdP)
              | 2. After sign-in: session cookie; checks scope $XSAPPNAME.User (else 403)
              |-- /api/*        --> email-price-classifier-private-api  (+ Authorization: Bearer <user JWT>)
              |                       require_user: validates JWT with sap-xssec,
              |                       checks scope "User" -> 401 / 403 otherwise
              |-- /logout.html  --> public "You have signed out" page
              |-- /do/logout    --> ends the approuter session
              '-- everything else -> built UI (approuter/resources, SPA fallback to /index.html)
```

1. Opening `https://email-price-classifier-private.cfapps.eu10-005.hana.ondemand.com`
   without a session redirects to SAP BTP sign-in.
2. The approuter requires `$XSAPPNAME.User` on every route except
   `/logout.html`. Users without the Role Collection get `403`.
3. The UI calls `/api/...` on the same origin (`VITE_API_BASE_URL=""`). The
   approuter forwards the call to the API with `forwardAuthToken: true`.
4. FastAPI (`api/app/security.py`, `require_user`) validates signature, expiry,
   zone, audience and scope with `sap-xssec`. A direct call to the API route
   without a valid token gets `401`; a former `X-API-Key` header is ignored.
5. The side navigation shows the signed-in user from `GET /api/me`, plus
   **Sign Out** (`/do/logout`).
6. After `SESSION_TIMEOUT` (30 min) of inactivity, API calls return `401`
   (the client sends `X-Requested-With: XMLHttpRequest`) and the UI shows a
   "session expired" banner.

### Authorization model

- One scope/role: `$XSAPPNAME.User` (role template `User`, Role Collection
  `email-price-classifier_User`). It grants the whole review workflow.
- The review queue is shared by design: every reviewer sees every draft.
  Record-level accountability comes from attribution, not from ownership:

| Column on `price_change_drafts` | Set by |
|---|---|
| `LAST_EDITED_BY`, `LAST_EDITED_AT` | `PATCH /api/price-change-drafts/{id}` |
| `REVIEWED_BY`, `REVIEWED_AT` | `POST .../approve`, `POST .../reject` |

  The API adds missing columns automatically (`ensure_price_change_draft_audit_columns`
  in `api/app/price_changes/schema.py`, `ALTER TABLE ... ADD`, once per process).
  The Past Requests page shows "Approved by / Rejected by".
- Security events (logger `api.app.security_events` and `api.app.security`):

```
security_event action=approve_draft user=jane.doe@example.com draft_id=...
security_event action=reject_draft user=... draft_id=...
security_event action=edit_draft user=... draft_id=... fields=[...]
security_event action=delete_history user=... deleted={...}
security_event action=auth_rejected status=401 reason=missing_token method=GET path=/api/...
```

  Tokens, prices and request bodies are never logged.
- LLM usage logging (`llm_usage_logging.py`) takes the user only from the
  validated `request.state.user`; client headers such as `X-User-Id` are ignored.

To add a second role later (for example approver-only), add a scope and role
template in `xs-security.json` and protect the route with
`Depends(require_scope("Approver"))`.

### CSRF protection

The approuter session uses a cookie, so `csrfProtection: true` is on for
`/api/*`. `ui/src/services/api.js` (`csrfFetch`) fetches a token from
`GET /api/me` with `X-CSRF-Token: Fetch` before the first POST/PATCH/DELETE,
sends it on every write, and refreshes it once on `403` + `X-CSRF-Token: Required`.

### Status codes

| Status | Source | Meaning |
|---|---|---|
| `401` | Approuter (AJAX without session) or API | Not signed in, or the token is invalid or expired. |
| `403` | Approuter or API | Signed in, but without the `email-price-classifier_User` Role Collection. |
| `403` + `X-CSRF-Token: Required` | Approuter | Missing/stale CSRF token; the UI refreshes and retries once. |
| `500` | API | Misconfiguration: no XSUAA binding, unknown `AUTH_MODE`, or `AUTH_MODE=local` with `APP_ENV=production` (fails closed). |

## Files

| File | Role |
|---|---|
| `xs-security.json` | XSUAA app: scope `$XSAPPNAME.User`, role template, Role Collection, redirect URIs. |
| `approuter/start.js`, `approuter/xs-app.json`, `approuter/package.json` | Application Router, routes (`XS_APP_CONFIG`, default `xs-app.json`), SPA fallback. |
| `api/app/security.py` | `require_user`, `require_scope`, `AuthenticatedUser`, `AUTH_MODE`. |
| `api/app/routers/user_session.py` | `GET /api/me`. |
| `api/app/routers/price_changes.py` | Router-level `Depends(require_user)`, attribution, `log_security_event`. |
| `api/app/price_changes/schema.py`, `repositories.py` | Audit columns and recording. |
| `ui/src/services/api.js` | Same-origin client, CSRF handling, 401 listener. |
| `ui/src/main.js`, `ui/index.html` | Signed-in user, Sign Out, session-expired banner. |
| `ui/public/logout.html` | Public signed-out page. |
| `manifest.yaml`, `deploy.sh` | Approuter app, XSUAA binding, XSUAA create/update. |

Key snippet (router-level enforcement):

```python
from ..security import AuthenticatedUser, require_user

router = APIRouter(dependencies=[Depends(require_user)])

@router.post("/price-change-drafts/{draft_id}/reject")
async def reject_price_change_draft(draft_id: str, connection=Depends(get_connection),
                                    user: AuthenticatedUser = Depends(require_user)):
    rejected = PriceChangeRepository(connection).reject_price_change_draft(draft_id, actor_id=user.user_id)
    log_security_event("reject_draft", user, draft_id=draft_id)
    return rejected
```

## Granting access

After deploying, assign the Role Collection to each reviewer:

- BTP Cockpit: subaccount > Security > Role Collections >
  `email-price-classifier_User` > Edit > add users (or map an IdP group under
  Trust Configuration > Role Collection Mappings).
- BTP CLI:

```bash
btp assign security/role-collection email-price-classifier_User --to-user <user-email> --subaccount <subaccount-id>
```

Changes apply on the user's next sign-in (at most one token lifetime, 1 h).

## Local development

There is no BTP sign-in on a laptop. Set `AUTH_MODE=local` in `api/.env`:
every request is the fixed user `local-developer`, and `GET /api/me` returns
`sign_in_required: false` (Sign Out hidden). `AUTH_MODE=local` is refused with
`500` when `APP_ENV=production`. The UI dev server calls
`http://127.0.0.1:8000` directly, so CSRF is not involved.

To test real XSUAA tokens locally, include the XSUAA binding in
`vcap-local.json` (`scripts/setup_local_bindings.py local --include xsuaa`)
after the XSUAA instance exists, and run the API without `AUTH_MODE=local`.

## How to test

```bash
.venv/bin/python -m unittest tests.test_security -v
npm --prefix ui test
node --test approuter/tests/*.test.js
```

`tests/test_security.py` signs real RS256 JWTs with a throwaway key and checks
200 with identity, 401 for missing/bad/expired tokens and for an `X-API-Key`,
403 without the scope, 500 for misconfiguration, and that every `/api` route of
the real app (except health) rejects anonymous calls.

Bundle check (no key in the browser build):

```bash
cd ui && VITE_API_BASE_URL="" npm run build && grep -rEi "x-api-key|api_key" dist || echo "clean"
```

After deploying:

```bash
curl -i https://email-price-classifier-private-api.cfapps.eu10-005.hana.ondemand.com/api/price-change-drafts
```

The call should return `401`. Then open the UI: you should be redirected to
sign-in, get `403` without the Role Collection, and see your name in the side
navigation with it.
