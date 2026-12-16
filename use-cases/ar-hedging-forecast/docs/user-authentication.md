# User Authentication & Role-Based Access Control (SAP BTP XSUAA)

## What it is

The workbench enforces role-based authentication and company-code scoping across the **SAP Application Router (`approuter/`)**, the **FastAPI backend (`api/app/security.py`, `api/app/authz.py`)**, and the **React shell (`ui/src/state/UserSessionContext.tsx`)**.

Three business roles map to SAP BTP XSUAA scopes and Role Collections defined in `xs-security.json`:

| Role (`AppRole`) | XSUAA Scope | Role Template | Role Collection | Scope & Capabilities |
|---|---|---|---|---|
| `business_partner` | `$XSAPPNAME.BusinessPartner` | `BusinessPartner` (carries `CompanyCode` attribute) | `ar-cash-forecast_BP_<COMPANY_CODE>` | Entity-scoped submission, editing, Excel import/export, and monitoring for assigned company codes only |
| `hedge_manager` | `$XSAPPNAME.HedgeManager` | `HedgeManager` | `ar-cash-forecast_HedgeManager` | Portfolio-wide monitoring, risk alerts, consolidation, approvals, reminders, and forecast recalculation |
| `auditor` | `$XSAPPNAME.Auditor` | `Auditor` | `ar-cash-forecast_Auditor` | Read-only portfolio oversight, accuracy tracking, model run history, and immutable audit trail |

All three role templates also include the base `$XSAPPNAME.User` scope so the Application Router admits signed-in users to the SPA while FastAPI enforces per-role access (`require_roles`) and company-code scoping (`app/authz.py`).

Business Partners are limited to the company codes in their XSUAA `CompanyCode` attribute: one role `BP_<COMPANY_CODE>` and one role collection `ar-cash-forecast_BP_<COMPANY_CODE>` per company code (`./setup-btp-roles.sh create-bp-company <COMPANY_CODE>`). Hedge Managers and Auditors keep the global view. A Hedge Manager reminder for a company code reaches all its Business Partners; read status and replies are kept per user (`ARCF_NOTIFICATION_READS`).

---

## Authentication Modes (`AUTH_MODE`)

Configured via `AUTH_MODE` in `api/.env` locally or in `manifest.yaml` / `manifest-public.yaml` on Cloud Foundry (`api/app/security.py::auth_mode`):

| Mode | Where Used | Behavior |
|---|---|---|
| `xsuaa` (default) | Private Cloud Foundry (`manifest.yaml`, `./deploy.sh private`) | Validates the `Bearer` JWT forwarded by `approuter/` using `sap-xssec` against the bound XSUAA instance (`VCAP_SERVICES`). Fails closed if XSUAA is unbound or if the token lacks `$XSAPPNAME.User`, a business role scope, or (for Business Partners) a `CompanyCode` attribute. Multi-role users can switch active persona via `X-Active-Role` (validated against their JWT scopes). |
| `local` | Laptop development (`api/.env.example`) | No sign-in required. Refused with HTTP 500 when `APP_ENV=production`. Grants all three demo personas and reads `X-Demo-Role` / `X-Active-Role` from the ShellBar Role Switcher, plus `DEFAULT_COMPANY_CODES` (or `*` when unset) for Business Partner company scope. |
| `public` | Open demo showcase (`manifest-public.yaml`, `./deploy.sh public`) | No sign-in (`xs-app.public.json`). Grants all three demo personas and reads `X-Demo-Role` / `X-Active-Role` so demos can showcase all views without BTP credentials. |

---

## Reset Demo switch (`DEMO_RESET_ENABLED`)

The **Reset Demo** button in the context toolbar calls `POST /api/demo/reset`. For the selected cycle and company code it deletes the submission lines, approvals, submissions and notification read marks, then creates a clean v1 DRAFT from the latest AI run. The audit log is kept.

| Auth mode | `DEMO_RESET_ENABLED` | Reset Demo |
|---|---|---|
| `local`, `public` | any | on |
| `xsuaa` | unset / `false` (code default) | off: button hidden, endpoint answers `403` |
| `xsuaa` | `true` (also `1`, `yes`, `on`) | on for every signed-in role, limited to the caller's company codes |

- Set in `manifest.yaml` (API app, `env:` block). Set it to `"true"` only on a demo landscape. Change it to `"false"` and redeploy to turn the reset off; never leave it on where real forecasts are entered.
- Without a redeploy: `cf set-env ar-cash-forecast-api DEMO_RESET_ENABLED false` then `cf restart ar-cash-forecast-api` (the next `cf push` applies the manifest value again).
- Code: `api/app/security.py::demo_reset_allowed` (one rule for the endpoint in `api/app/routers/predictions.py` and the `can_reset_demo` flag of `GET /api/me`); the UI shows the button when `can_reset_demo` is true (`ui/src/App.tsx`).
- Tests: `tests/unit/test_demo_reset_switch.py` (helper values, `/api/me` flag, `403` without the switch and a full reset with it, using signed XSUAA tokens).

---

## Request & Session Flow

### 1. Private Cloud Foundry (`approuter/` + XSUAA)

1. `approuter/start.js` loads `xs-app.json` (default when `XS_APP_CONFIG` is unset, failing closed to sign-in) and registers `createSpaFallbackMiddleware` in `beforeRequestHandler` (after XSUAA authentication and scope checks, rewriting extensionless GET/HEAD SPA routes to `/index.html`).
2. Unauthenticated browser requests redirect to the SAP BTP XSUAA / corporate IdP login flow (`oauth2-configuration.redirect-uris` in `xs-security.json`).
3. Requests matching `/api/*` are proxied to the `ar-cash-forecast-api` destination with `forwardAuthToken: true` and `csrfProtection: true`.
4. The frontend (`ui/src/services/api.ts`) detects same-origin approuter mode (`VITE_API_BASE_URL === ""`), fetches a CSRF token via `GET /api/me` with `X-CSRF-Token: Fetch` before mutating requests (`POST`, `PUT`, `PATCH`, `DELETE`), and redirects to `/do/logout` if an expired session returns `401`.
5. `GET /api/me` (`api/app/routers/user_session.py`) returns `user_id`, `display_name`, `email`, `roles`, `active_role`, `company_codes`, `sign_in_required`, `can_switch_role`, `auth_mode`, `reporting_currency`, and `can_reset_demo` (see [Reset Demo switch](#reset-demo-switch-demo_reset_enabled)).

### 2. Business Partner Company-Code Scoping

- `xs-security.json` declares the `CompanyCode` user attribute on `BusinessPartner` (`valueRequired: false` only because XSUAA disallows adding required attributes without defaults to existing templates).
- `api/app/security.py::validate_token` enforces it strictly: a Business Partner JWT without at least one `CompanyCode` value raises `MissingCompanyCodeError` (HTTP `403`).
- When a Business Partner holds multiple company-code role collections, the UI sends the chosen code in `X-Company-Code`, which `api/app/authz.py` validates against `AuthenticatedUser.company_codes`.

---

## Deploying & Provisioning Roles on SAP BTP

`./deploy.sh private` calls `./setup-btp-roles.sh sync` automatically before pushing `manifest.yaml`. You can also manage XSUAA and Role Collections directly with `setup-btp-roles.sh`:

```bash
# 1. Login to Cloud Foundry and SAP BTP CLI
cf login -a https://api.cf.eu10-005.hana.ondemand.com --sso
btp login

# 2. Create or update the XSUAA instance (ar-cash-forecast-xsuaa) from xs-security.json
./setup-btp-roles.sh sync
./setup-btp-roles.sh status

# 3. Create one BP role + role collection per SAP company code
./setup-btp-roles.sh create-bp-company <COMPANY_CODE> --subaccount <subaccount-id>

# 4. Assign Role Collections to users (add --idp <origin> for a custom corporate IdP)
./setup-btp-roles.sh assign jane.doe@example.com --role-collection ar-cash-forecast_BP_<COMPANY_CODE> --subaccount <subaccount-id>
./setup-btp-roles.sh assign john.roe@example.com --role-collection ar-cash-forecast_HedgeManager --subaccount <subaccount-id>
./setup-btp-roles.sh assign alex.auditor@example.com --role-collection ar-cash-forecast_Auditor --subaccount <subaccount-id>
```

> **Important:** Never assign the bare template role `BusinessPartner` (without a `CompanyCode` value) alongside a `BP_<COMPANY_CODE>` role, as XSUAA may omit `CompanyCode` from the token and the backend will reject requests with `403`.

---

## Related Files

| File | Role |
|---|---|
| `xs-security.json` | XSUAA scopes, `CompanyCode` attribute, role templates, default role collections, OAuth2 redirect URIs |
| `setup-btp-roles.sh` | CLI wrapper (`sync`, `status`, `create-bp-company`, `create-collection`, `assign`, `unassign`) |
| `approuter/start.js` | Loads `xs-app.json` or `xs-app.public.json` (`XS_APP_CONFIG`) and SPA history fallback |
| `approuter/xs-app.json`, `xs-app.public.json` | Private (XSUAA + CSRF) and public (no auth) route configs |
| `api/app/security.py` | `AUTH_MODE` handling, `sap-xssec` JWT validation, role & `CompanyCode` extraction, `require_user` / `require_roles` |
| `api/app/authz.py` | Request & AI-agent company-code enforcement (`require_company_scope`, `assert_company_access`) |
| `api/app/routers/user_session.py` | `GET /api/me` session & UI capability metadata |
| `ui/src/services/api.ts`, `ui/src/state/UserSessionContext.tsx` | Approuter CSRF fetch/retry, `X-Active-Role` / `X-Demo-Role` / `X-Company-Code` headers, 401 expiry handling |
| `manifest.yaml`, `manifest-public.yaml`, `deploy.sh` | Private and public Cloud Foundry deployment definitions |

---

## How to Test

```bash
# Backend security, company-code scoping, and API auth tests
PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_security.py tests/unit/test_authz.py tests/unit/test_company_scope_api.py -q

# Approuter route selection and SPA fallback tests
cd approuter && npm test

# Frontend CSRF, role header, and 401 handling tests
cd ui && npm test
```
