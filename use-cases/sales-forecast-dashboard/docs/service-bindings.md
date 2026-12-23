# Credentials from Cloud Foundry service bindings

## What it is

The API no longer reads any credential from `api/.env`, `cf set-env` or
`cf push --var`. Every credential comes from a Cloud Foundry **service
binding**: Cloud Foundry injects the `VCAP_SERVICES` environment variable for
each service instance bound to the app, and the API reads it at runtime.

On a laptop there is no `VCAP_SERVICES`. `scripts/setup_local_bindings.py`
writes the same JSON structure into the gitignored file
`sales-forecast-dashboard/vcap-local.json` (mode 0600, readable only by you),
which the API reads only outside Cloud Foundry and never with
`APP_ENV=production`.

## What it is for

- Secrets no longer sit in shells, `cf env` output, `cf push` variable diffs or
  laptops' `.env` files.
- Rotating a credential means updating the service instance (or its key) and
  restaging, without editing scripts.
- The HANA admin CLIs of the data-preparation project (`hana_tables/`, outside
  this folder and not needed to run the app) use exactly the same credentials and
  schema as the API.

## Bindings used by this app

| Kind (`binding_name` / tag) | Instance (from `services.json`) | Type | Bound to | Credentials used |
|---|---|---|---|---|
| `aicore` | `__AICORE_INSTANCE__` (set to your AI Core instance) | managed `aicore` | API (private + public) | `serviceurls.AI_API_URL`, `url`, `clientid`, `clientsecret` |
| `hana` | `sales-forecast-dashboard-hana` | user-provided, tag `hana` | API (private + public) | `host`, `port`, `user`, `password`, optional `schema`, optional `certificate` |
| `xsuaa` | `sales-forecast-dashboard-xsuaa` | managed `xsuaa` `application` | private API + private UI | used by `sap-xssec` (see `docs/user-authentication.md`) |
| `sales-forecast-dashboard-public-proxy` | `sales-forecast-dashboard-public-proxy` | user-provided | public API + public UI | `proxy_token` (see `docs/public-access.md`) |

The app does not use the BTP Destination or Connectivity services, so neither
is bound. The loader (`get_destination_credentials`,
`get_connectivity_credentials`) supports them if that changes.

Non-secret settings stay plain environment variables: `AICORE_RESOURCE_GROUP`
(manifest variable filled by `deploy.sh` from `api/.env`, default `default`),
agent model settings, cache and memory flags.

### Selection order

`get_service_credentials(kind)` in `api/app/integrations/service_bindings.py`
picks, first match wins:

1. a binding whose CF `binding_name` equals `kind` (the manifest sets
   `binding_name: aicore`, so several AI Core instances in a space are fine),
2. user-provided services whose `tags` contain `kind` (HANA, public proxy),
3. managed services whose `label` equals `kind`.

Several matches at the winning level raise `BindingConfigurationError` instead
of guessing. Its messages never contain credential values; the API maps it to
HTTP **503**.

### HANA schema

The binding's optional `schema` becomes the connection's `currentSchema` and
the schema used by every schema-qualified query (`hana_loader.get_hana_schema()`).
It replaces the former `HANA_SCHEMA` environment variable. Without it, the
login user's own schema (upper-cased user) is used. TLS with certificate
validation is always on (`encrypt=True`, `sslValidateCertificate=True`); a
binding that tries to switch either off is refused.

## Files

| File | Role |
|---|---|
| `api/app/integrations/service_bindings.py` | Reads `VCAP_SERVICES` / `vcap-local.json`; typed getters `get_aicore_credentials`, `get_hana_credentials`, `get_service_credentials`; URL and TLS validation |
| `api/app/integrations/ai_core.py` | `get_genai_proxy_client()`: one Gen AI Hub proxy client per process, built with explicit binding credentials |
| `api/app/integrations/hana_db.py` | `hana_connection_kwargs()`, `hana_connect_args()`, `hana_schema()` for `hana_ml.ConnectionContext` |
| `api/app/agent/common.py` | `make_llm()` passes `proxy_client=` to `ChatOpenAI`, `init_llm` (Bedrock) and `ChatVertexAI`/`GenerativeModel` |
| `api/app/agent/hana_loader.py` | `get_hana_connection()` / `get_hana_schema()` from the binding |
| `hana_tables/hana_env.py` (data-preparation project, outside this folder) | The same loader for the HANA admin CLIs |
| `services.json` | Instance **names** only (committed). Empty `target` values = current `cf target` |
| `scripts/setup_local_bindings.py` | `local`, `hana-ups`, `public-proxy`, `status` commands (tqdm progress) |
| `manifest.yaml`, `manifest-public.yaml` | `services:` lists; instance names come from `deploy.sh` `--var`s |
| `deploy.sh` | Checks the instances exist, reads only non-secret `AICORE_RESOURCE_GROUP` from `api/.env`, `cf push --redact-env` |
| `api/tests/test_service_bindings.py`, `api/tests/test_setup_local_bindings.py`, `api/conftest.py` | Tests and isolation (`VCAP_SERVICES=""` in every test) |

Key snippet (`api/app/agent/hana_loader.py`):

```python
from app.integrations.hana_db import hana_connection_kwargs, hana_schema
from app.integrations.service_bindings import get_hana_credentials

def get_hana_schema() -> str:
    return hana_schema(get_hana_credentials())

_connection = ConnectionContext(**hana_connection_kwargs())  # TLS + cert validation
```

Key snippet (`api/app/agent/common.py`):

```python
proxy_client = get_genai_proxy_client()      # from the aicore binding
ChatOpenAI(proxy_model_name=model_name, proxy_client=proxy_client, ...)
```

## Setup and migration (you run these)

1. Set the AI Core instance name: `AICORE_SERVICE_NAME=<instance>` in
   `api/.env` (`cf services` lists it). `deploy.sh` and
   `setup_local_bindings.py` use it instead of the `__AICORE_INSTANCE__`
   placeholder in `services.json` (replacing the placeholder there works too).
   Optionally set `CF_APPS_DOMAIN` (for example `cfapps.eu10.hana.ondemand.com`);
   when it is empty, `deploy.sh` detects the shared domain of your landscape.
2. Create the HANA user-provided service once from the values still in your
   `api/.env`. The current code reads `HANA_SCHEMA`, and it differs from
   `HANA_USER`, so copy it with `--with-schema` (otherwise the app would move
   to the login user's schema and look empty):

   ```bash
   cf login -a <cf-api-endpoint> --sso
   ```

   ```bash
   .venv/bin/python scripts/setup_local_bindings.py hana-ups --with-schema
   ```

3. Write `vcap-local.json` for local development (creates the AI Core service
   key `sales-forecast-dashboard-local-aicore` when missing):

   ```bash
   .venv/bin/python scripts/setup_local_bindings.py
   ```

4. Deploy (`./deploy.sh` or `./deploy.sh public`), then remove the old plain
   variables from the running apps. A manifest change never removes variables
   set earlier:

   ```bash
   for v in AICORE_AUTH_URL AICORE_CLIENT_ID AICORE_CLIENT_SECRET AICORE_BASE_URL HANA_ADDRESS HANA_PORT HANA_USER HANA_PASSWORD HANA_ENCRYPT HANA_SCHEMA; do cf unset-env sales-forecast-dashboard-api "$v"; done
   ```

5. Delete the `AICORE_*` secrets and `HANA_*` values from your local `api/.env`
   (keep only what `api/.env.example` lists).

`setup_local_bindings.py status` shows which services `vcap-local.json`
contains and how old it is (service keys may rotate).

## How to test

```bash
cd api && ../.venv/bin/python -m pytest -q tests app/services/test_hana_loader_scope.py
```

- `tests/test_service_bindings.py`: selection order, ambiguity, value-free
  errors, URL validation, HANA TLS and schema.
- `tests/test_setup_local_bindings.py`: `hana-ups` (schema only with
  `--with-schema`, TLS flags true) and `public-proxy` with a fake cf CLI.
- `app/services/test_hana_loader_scope.py`: schema from the binding, `HANA_*`
  variables ignored.
