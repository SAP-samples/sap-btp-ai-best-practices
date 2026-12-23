# Service credentials from Cloud Foundry bindings

## What it is and why

The API reads every credential from Cloud Foundry service bindings
(`VCAP_SERVICES`) instead of `.env` files and `cf set-env` variables. This is
the model of the team template (`template-react-fastapi-minimal-`):

- No secret is copied by `deploy.sh`, printed in `cf push` diffs, or kept in
  `api/.env` for deployments.
- Rotating a credential means updating or rebinding the service, not editing
  scripts.
- HANA always uses TLS with certificate validation (a binding that sets
  `encrypt` or `sslValidateCertificate` to `false` is refused).

## Bindings

| Kind | CF service instance | Binding | Replaces env vars |
|---|---|---|---|
| `aicore` | `ai-core-internal-ai4u` | managed, `binding_name: aicore` in `manifest.yaml` | `AICORE_AUTH_URL/CLIENT_ID/CLIENT_SECRET/BASE_URL` (`AICORE_RESOURCE_GROUP` stays a plain setting) |
| `hana` | `email-price-classifier-hana` | user-provided, tag `hana`, holds `host`, `port`, `user`, `password`, optional `schema` | `HANA_ADDRESS/PORT/USER/PASSWORD/ENCRYPT/SCHEMA` |
| `destination` | `email-price-classifier-destination` | managed (Gmail + S/4 destinations) | `DESTINATION_SERVICE_URI/TOKEN_BASE_URL/CLIENT_ID/CLIENT_SECRET` |
| `connectivity` | `email-price-classifier-connectivity` | managed (`lite`) | `CONNECTIVITY_PROXY_HOST/PORT/TOKEN_BASE_URL/CLIENT_ID/CLIENT_SECRET` |
| `xsuaa` | `email-price-classifier-xsuaa` | managed, created by `deploy.sh` | (new, user sign-in) |
| `cloud-logging` | `Cloud Logging` | managed | (was `cf bind-service` in deploy.sh) |
| `public-proxy` | `email-price-classifier-public-proxy` | user-provided, tag `email-price-classifier-public-proxy`, holds `proxy_token`; created by `./deploy.sh public` | (new, public deployment only) |

**Per-deployment services:** an entry in `services.json` without
`"deployments"` is bound by both manifests. `xsuaa` has
`"deployments": ["private"]` and is bound only by `manifest.yaml`.
`public-proxy` has `"deployments": ["public"]` and is bound only by
`manifest-public.yaml`, on both public apps. `deploy.sh` checks only the
instances that the chosen deployment binds.

**The public proxy credential is never local:** `setup_local_bindings.py
local` refuses to copy it into `vcap-local.json`. Create, check or rotate it
with `setup_local_bindings.py public-proxy [--rotate]`. See
[public-access.md](public-access.md).

The instance names live in the committed `services.json` (names only). Confirm
that `ai-core-internal-ai4u` is the AI Core instance (and resource group) the
app should use; change `services.json` and `manifest.yaml` together if not.

Non-secret settings stay plain environment variables in `manifest.yaml`:
models, `GMAIL_*`, `DESTINATION_SERVICE_NAME`, `S4_DESTINATION_NAME`,
`S4_CLIENT`, `S4_VERIFY`, `S4_CONNECTIVITY_MODE=btp`, `FETCH_MAX_DAYS`,
`AICORE_RESOURCE_GROUP`. `deploy.sh` reads them from `api/.env` (an allowlist)
and passes them as manifest variables.

### How the API selects a binding

`api/app/integrations/service_bindings.py`, `get_service_credentials(kind)`,
uses the first level that matches:

1. a binding whose CF `binding_name` equals the kind (`aicore`),
2. a user-provided service whose `tags` contain the kind (`hana`),
3. a managed service whose label equals the kind (`destination`, `connectivity`, `xsuaa`).

Several matches at one level raise a `BindingConfigurationError` instead of
guessing (for Destination, `DESTINATION_SERVICE_NAME` picks the instance). A
missing or malformed binding makes the API answer `503` with a message that
names the service and key only, never a value.

Consumers:

| Module | Uses |
|---|---|
| `api/app/integrations/ai_core.py` | `get_genai_proxy_client()`: one Gen AI Hub proxy client with explicit SDK kwargs (these win over any `AICORE_*` env var). Used by `model_clients.py`, `extraction_service.py`, `completion_model.py`. |
| `api/app/price_changes/db.py` | `create_hana_engine()` / `get_hana_engine()`: TLS, `currentSchema` from the binding's `schema`. |
| `api/app/price_changes/s4_btp_connectivity.py` | `load_s4_btp_connectivity_config()`: Destination + Connectivity credentials. |
| `api/app/price_changes/btp_destination.py` | Gmail destination via the Destination binding. |
| `api/app/security.py` | XSUAA credentials for JWT validation. |

S/4 direct mode (`S4_BASE_URL`, `S4_USERNAME`, `S4_PASSWORD` from `api/.env`) is
for laptops and CLI scripts only: with `APP_ENV=production`, direct mode is
refused and `auto` resolves to BTP.

## Local development

`scripts/setup_local_bindings.py` writes the same structure into the
gitignored `vcap-local.json` (mode 0600) at the repository root. The API reads
it only when `VCAP_SERVICES` is unset, outside Cloud Foundry, and never with
`APP_ENV=production`.

```bash
cf login -a https://api.cf.eu10-005.hana.ondemand.com --sso
.venv/bin/python scripts/setup_local_bindings.py
.venv/bin/python scripts/setup_local_bindings.py status
```

- Managed services (AI Core, Destination): the script reads, or creates, the
  service key named in `services.json` through the CF v3 API.
- User-provided HANA: it reads the instance credentials.
- Connectivity is skipped: its proxy only works inside Cloud Foundry. Locally,
  S/4 calls use direct mode from `api/.env`.
- XSUAA is skipped unless you pass `--include xsuaa` (local mode needs no
  XSUAA).
- No value is printed. Developer service keys may rotate weekly: if calls start
  failing with 401 from AI Core or the Destination service, run the script again.

Then start the API with `AUTH_MODE=local` in `api/.env`:

```bash
cd api && ../.venv/bin/uvicorn app.main:app --reload
```

## One-time migration (existing deployment)

1. Create the HANA user-provided service from the current `HANA_*` values in
   `api/.env` (uses a temporary 0600 file that is deleted afterwards):

   ```bash
   .venv/bin/python scripts/setup_local_bindings.py hana-ups
   ```

   Alternative by hand (`hana-ups.json` holds `host`, `port`, `user`,
   `password`, `schema`; delete it afterwards):

   ```bash
   cf create-user-provided-service email-price-classifier-hana -p hana-ups.json -t hana
   ```

2. Deploy the private apps (creates XSUAA, binds every service, pushes
   `email-price-classifier-private-api` and `email-price-classifier-private-ui`):

   ```bash
   ./deploy.sh
   ```

   The apps that already run under the default names
   (`email-price-classifier-api`, `email-price-classifier-ui`) still serve the
   old build with the shared API key in its bundle. Those names now belong to
   the public showcase (docs/public-access.md). Replace them with
   `./deploy.sh public`, or stop them until then:

   ```bash
   cf stop email-price-classifier-api && cf stop email-price-classifier-ui
   ```

3. Removing old credentials. Variables set earlier with `cf set-env` on the
   existing default-name apps survive a new manifest and must be removed once:

   ```bash
   for v in API_KEY HANA_ADDRESS HANA_PORT HANA_USER HANA_PASSWORD HANA_ENCRYPT HANA_SCHEMA AICORE_AUTH_URL AICORE_CLIENT_ID AICORE_CLIENT_SECRET AICORE_BASE_URL S4_BASE_URL S4_USERNAME S4_PASSWORD DESTINATION_SERVICE_URI DESTINATION_TOKEN_BASE_URL DESTINATION_CLIENT_ID DESTINATION_CLIENT_SECRET CONNECTIVITY_PROXY_HOST CONNECTIVITY_PROXY_PORT CONNECTIVITY_TOKEN_BASE_URL CONNECTIVITY_CLIENT_ID CONNECTIVITY_CLIENT_SECRET; do cf unset-env email-price-classifier-api "$v"; done
   ```

   ```bash
   cf unset-env email-price-classifier-ui VITE_API_KEY
   ```

   Then restage the API if it runs (after `./deploy.sh public`):

   ```bash
   cf restage email-price-classifier-api
   ```

4. Remove the secret values from your local `api/.env` once
   `vcap-local.json` works (keep only the keys in `api/.env.example`).

## How to test

```bash
.venv/bin/python -m unittest tests.test_service_bindings tests.test_s4_btp_connectivity tests.test_s4_lookup tests.test_deployment_configuration -v
```

The binding tests cover the selection order, ambiguity, safe error messages,
URL validation, HANA TLS enforcement and schema, the Connectivity key
variants, and hidden secrets. The deployment tests check that no credential
name appears in `deploy.sh` or `manifest.yaml`, and that the manifest binds
every instance in `services.json`.

After deploying, `cf env email-price-classifier-private-api` (and
`cf env email-price-classifier-api` for the public deployment) should list the
bindings under `VCAP_SERVICES` and none of the old secret variables.
