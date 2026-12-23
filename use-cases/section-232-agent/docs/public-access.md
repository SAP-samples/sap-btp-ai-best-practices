# Public showcase deployment (no sign-in)

## What and why

Next to the private deployment (SAP BTP sign-in, [user-authentication.md](user-authentication.md))
there is an open showcase for external audiences, deployed with
`./deploy.sh public` from [`manifest-public.yaml`](../manifest-public.yaml). It
runs the same code with `AUTH_MODE=public`: nobody signs in and every request
is the fixed user `public` (audit columns and `security_event` logs show `public`).

## Decisions (recorded 2026-12-23)

| Question | Decision |
|---|---|
| Which operations may anonymous visitors call? | **Full parity** with the private app: every route, including destructive and admin operations |
| Which data? | **Same HANA binding** (`section-232-agent-hana`) and AI Core binding as the private deployment |
| Which deployment keeps the original names/URLs? | **Public** keeps `section-232-agent-api` / `section-232-agent-ui`; private moves to `section-232-agent-private-*` |
| Public notice in the UI | None |

## Accepted risks

Anyone with the public URL can:

- reset all classifications and Section 232 data (`POST .../classifications/reset`, `POST .../section-232/reset`),
- replace or delete the HTS catalog sources, publish or delete Section 232 rules,
- refresh the Material Master in HANA from an uploaded workbook,
- upload PDFs and start LLM analyses (AI Core cost).

Because the HANA data is shared, these changes are immediately visible to the
reviewers using the private app. The layers below do **not** authenticate
people; they make sure only the public UI can call the public API, bound the
size and rate of requests, and keep every credential out of the browser.
**Stop the public apps after demos:**

```bash
cf stop section-232-agent-api && cf stop section-232-agent-ui
```

## Layers

| Layer | File | What it does |
|---|---|---|
| Ticket guard | [`approuter/public-guard.js`](../approuter/public-guard.js) | Every API call except `GET /api/health` and `GET /api/me` needs a single-use ticket fetched from `GET /api/me` with `X-CSRF-Token: Fetch`, `X-Operation-Method`, `X-Operation-Path`. Tickets are bound to a `__Host-` HttpOnly session cookie, the method and the path, live 30 s and are deleted before forwarding. Origin / Sec-Fetch-Site checks block cross-site use. Budgets: 90 tickets per session and 300 per router per minute (429); the job polling every 2 s uses 30 per minute |
| Proxy credential | [`approuter/public-proxy.js`](../approuter/public-proxy.js) | Adds `X-Public-Proxy-Token` from the user-provided binding tagged `section-232-agent-public-proxy`, only for the configured HTTPS API destination, and drops browser values |
| API allowlist | [`api/app/public_access.py`](../api/app/public_access.py) | ASGI middleware (outermost, only with `AUTH_MODE=public`): 403 without exactly one matching token (constant-time compare, header removed before routing); 404 for operations outside `PUBLIC_REQUESTS`; JSON bodies up to 512 KiB on POST/PUT/PATCH/DELETE (413/415); multipart only on the five upload routes, limited by `public_upload_limits()` computed from the same `ResourceLimits` the handlers enforce; WebSockets closed; API docs off; startup fails without the binding |
| Rate limits | [`api/app/rate_limit.py`](../api/app/rate_limit.py) | Per-user limits on LLM and upload routes (all visitors share the user `public`, so the limit caps the whole showcase) |

Key snippet (`api/app/main.py`):

```python
if PUBLIC_DEPLOYMENT:
    app.add_middleware(PublicAccess, token=proxy_token(), upload_limits=public_upload_limits())
```

## Deploy, stop, rotate (you run these)

```bash
./deploy.sh public          # confirms the risk, creates the proxy credential, builds with
                            # VITE_DEPLOY_TARGET=public, pushes, checks the direct API answers 403
cf stop section-232-agent-api && cf stop section-232-agent-ui      # after the demo
python scripts/setup_local_bindings.py public-proxy --rotate       # new proxy credential
cf restage section-232-agent-api && cf restage section-232-agent-ui
```

The public apps reuse the names of the former key-based apps. If those ever had
variables set with `cf set-env` (for example `API_KEY`, `VITE_API_KEY`,
`AICORE_*`, `HANA_*`), remove them: `cf unset-env section-232-agent-api API_KEY`
(repeat per variable), then restage.

## Gotchas

- Keep the public UI at **one instance**: tickets and budgets live in memory.
- The ticket-free reads in the UI client (`TICKET_FREE_READS` in
  `ui/src/services/api.js`) must match `FREE_READS` in `public-guard.js`.
- A new API route fails `tests/test_public_access.py` until it is added to (or
  deliberately left out of) `PUBLIC_REQUESTS`.
- Rotating the proxy credential needs a restage of both public apps (short interruption).

## How to test

```bash
cd api && python -m pytest tests/test_public_access.py -v   # parity, 403/404/413/415, header removal, startup failure
node --test approuter/tests/                                 # ticket guard, proxy credential, routes
npm --prefix ui test                                         # UI ticket flow
python -m pytest tests/test_deploy_script.py -v              # deploy.sh with fake cf/npm/curl
VITE_DEPLOY_TARGET=public VITE_API_BASE_URL="" npm --prefix ui run build \
  && grep -rEi "proxy_token|x-public-proxy-token" ui/dist    # must print nothing
```
