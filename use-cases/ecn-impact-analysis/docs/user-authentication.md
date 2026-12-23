# User authentication (SAP BTP sign-in with XSUAA)

## What this is

The private deployment no longer uses a shared API key. The key used to be
compiled into the public UI bundle (`VITE_API_KEY`), so anyone who opened the
UI could read it and call every API route, and no action could be attributed
to a person.

Users now sign in with their SAP BTP identity:

```text
Browser --> ecn-impact-analysis-dashboard-private-new   (SAP Application Router)
              |  session cookie, sign-in (XSUAA), Role Collection check, CSRF
              '-- /api/* --> ecn-impact-analysis-dashboard-api-private-new   (FastAPI)
                               + Authorization: Bearer <user JWT>
                               require_user: sap-xssec validates the JWT + $XSAPPNAME.User
```

The browser never holds a credential. The API fails closed: an unset
`AUTH_MODE` means `xsuaa`, and without an XSUAA binding every protected call
answers 500.

The public showcase deployment (no sign-in) is described in
[public-access.md](public-access.md).

## Roles

One scope, one role template, one Role Collection (`xs-security.json`):

| Item | Name |
|---|---|
| Scope | `$XSAPPNAME.User` (access the application) |
| Role template | `User` |
| Role Collection | `ecn-impact-analysis-dashboard_User` |

Every signed-in user with the Role Collection can do everything the UI offers.
More roles (for example an `Admin` for history reset or Settings writes) would
be added as scopes/templates/collections in `xs-security.json` and enforced
with `Depends(require_scope("Admin"))`.

## Inputs and outputs

- Input: the user's XSUAA access token, forwarded by the Application Router.
- `GET /api/me` returns the caller:

  ```json
  {"user_id": "jane.doe@example.com", "email": "jane.doe@example.com",
   "given_name": "Jane", "family_name": "Doe", "display_name": "Jane Doe",
   "sign_in_required": true}
  ```

- Status codes of every protected route:

  | Status | `code` | Meaning |
  |---|---|---|
  | 401 | `AUTH_REQUIRED` | no token, or invalid/expired token: sign in again |
  | 403 | `FORBIDDEN` | valid token, but the user lacks the Role Collection |
  | 500 | `HTTP_ERROR` | server misconfigured (no XSUAA binding, unknown `AUTH_MODE`, `local` in production) |

  `GET /api/health` stays open for the Cloud Foundry health check.

### Who did what

| Record | Column | Value |
|---|---|---|
| Engineering review (card or chat) | `ECN_IMPACT_REVIEW.ACTOR_ID` (NVARCHAR(256)) | validated `user_id` |
| ECN upload | upload `CREATED_BY` | validated `user_id` |
| Settings workbook | reference dataset `CREATED_BY` | validated `user_id` |

`ACTOR_ID` used to hold a SHA-256 of the shared key in NVARCHAR(64). On
startup, `ensure_schema` validates the rest of the review table and then widens
the column in place (`ALTER TABLE ... ALTER ("ACTOR_ID" NVARCHAR(256) NOT NULL)`);
rows written before keep their hash. No other length is accepted.

Every POST/PUT/PATCH/DELETE is logged once by the API:

```text
security_event action=api_write user=jane.doe@example.com method=POST path=/api/ecns/<id>/reviews status=201
```

Rejected calls log `security_event action=auth_rejected status=401 reason=...`.
Bodies, file contents and tokens are never logged. The identity always comes
from the validated token (`request.state.user`), never from a client header.

## Authentication modes (`AUTH_MODE`)

| Mode | Where | Caller |
|---|---|---|
| `xsuaa` (default) | private deployment | validated JWT |
| `local` | laptop only; refused when `APP_ENV=production` | fixed user `local-developer` |
| `public` | public showcase (`manifest-public.yaml`) | fixed user `public` |

## CSRF and session expiry

The Application Router protects state-changing `/api/*` calls with CSRF
tokens. The UI client (`ui/src/services/api.js`) fetches a token from
`GET /api/me` with `X-CSRF-Token: Fetch` before the first write, sends it on
every write, and refreshes it once when the router answers
`403` + `X-CSRF-Token: Required`.

Every call carries `X-Requested-With: XMLHttpRequest`, so an expired session
answers 401 instead of an HTML login redirect. The UI then shows a banner
("Your session has expired. Reload the page to sign in again.") above the page
content.

The shell bar shows the signed-in user (avatar with initials); its popover
holds the name, email and **Sign Out**, which opens `/do/logout`. The router
ends the session and shows `/logout.html`.

## Key code

```python
# api/app/main.py
application.include_router(user_session.router)          # GET /api/me
protected = [Depends(require_user)]
application.include_router(ecns.router, prefix="/api", dependencies=protected)
```

```python
# api/app/routers/workspace_actions.py
async def save_review(..., user: Annotated[AuthenticatedUser, Depends(require_user)]):
    return await run_blocking(record_review, ..., actor=user.user_id, ...)
```

```json
// approuter/xs-app.json (API route)
{"source": "^/api/(.*)$", "target": "/api/$1", "destination": "ecn-impact-analysis-dashboard-api",
 "authenticationType": "xsuaa", "scope": "$XSAPPNAME.User", "csrfProtection": true}
```

## Related files

| File | Role |
|---|---|
| `api/app/security.py` | `require_user`, `require_scope`, `AuthenticatedUser`, `AUTH_MODE` |
| `api/app/routers/user_session.py` | `GET /api/me` |
| `api/app/main.py` | router wiring, 401/403 envelope, write-audit middleware |
| `api/app/persistence/schema.py` | in-place `ACTOR_ID` widening |
| `xs-security.json` | scope, role template, Role Collection, redirect URIs |
| `approuter/` | `package.json`, `start.js` (SPA fallback, config selection), `xs-app.json` |
| `ui/src/services/api.js` | same-origin calls, CSRF, 401 listeners |
| `ui/src/modules/user-session.js` | profile menu, Sign Out, session banner |
| `ui/public/logout.html` | page after Sign Out |
| `manifest.yaml`, `deploy.sh` | private deployment |

## Local development

`api/.env` sets `AUTH_MODE=local`; the API answers as `local-developer` and
the Vite dev server calls it directly (`VITE_API_BASE_URL=http://127.0.0.1:8000`),
so there is no CSRF token and no profile menu. `scripts/publish_reference_datasets.py`
works against this local API without a credential; for an API that validates
tokens pass `--bearer-token`.

## How to test

```bash
PYTHONPATH=api .venv/bin/python -m pytest -q tests/unit/test_security.py \
    tests/unit/test_actor_attribution.py tests/unit/test_deployment_config.py
npm --prefix ui test -- tests/api.test.js tests/api-auth.test.js tests/user-session.test.js
node --test approuter/tests/*.test.js
VITE_API_BASE_URL="" npm run build --prefix ui && grep -rEi "x-api-key|api_key" ui/dist
```

`test_security.py` signs real RS256 JWTs and validates them through
`sap-xssec`: 200 with identity; 401 for missing, bad-signature, expired and
garbage tokens and for the old `X-API-Key`; 403 without the scope; 500 on
misconfiguration; and a sweep that every `/api` route except health answers 401.

After deployment (run by you):

1. Open `https://ecn-impact-analysis-dashboard-private-new.cfapps.eu10-005.hana.ondemand.com`:
   the BTP sign-in page appears.
2. Without the Role Collection the router answers 403; assign it and sign in
   again (a token lasts up to 1 hour):

   ```bash
   btp assign security/role-collection ecn-impact-analysis-dashboard_User --to-user <user-email> --subaccount <subaccount-id>
   ```

3. A direct call to the API route without a token answers 401:

   ```bash
   curl -s -o /dev/null -w '%{http_code}\n' https://ecn-impact-analysis-dashboard-api-private-new.cfapps.eu10-005.hana.ondemand.com/api/ecns
   ```

## Rollout notes

- Removing a variable from the manifest does not unset it on a running app:
  run `cf unset-env <api-app> API_KEY` on any API app that was deployed with
  the old key, then `cf restage <api-app>`.
- Delete `API_KEY` from your local `api/.env` and `VITE_API_KEY` from
  `ui/.env`.
- 403 right after sign-in usually means the Role Collection is not assigned
  yet, or the user signed in before the assignment.
