# Credentials from Cloud Foundry service bindings

## What this is

The API no longer reads any credential from `api/.env`, `cf set-env` or the
manifest `env:` block. Every secret (SAP AI Core, SAP HANA, and from
[user authentication](user-authentication.md) on also XSUAA) comes from the
Cloud Foundry service bindings that CF injects as `VCAP_SERVICES`. On a laptop
the same JSON structure lives in the gitignored `vcap-local.json` at the
repository root.

Why: secrets copied with `cf set-env` leak into shells, `cf env` output,
`cf push` variable diffs and laptops, and rotating them meant editing scripts.
With bindings, rotation is a `cf update-service` / new service key plus a
restage, and the deploy script never touches a secret.

## Bindings

| Kind | CF instance (see `services.json`) | Type | Used by | Credential keys read |
|---|---|---|---|---|
| `aicore` | `ai-core-internal-ai4u`, bound with `binding_name: aicore` | managed `aicore` | Gen AI Hub proxy client (analysis, drawing feasibility, assistant, discovery), provider preflight | `serviceurls.AI_API_URL`, `url`, `clientid`, `clientsecret` |
| `hana` | `ecn-impact-analysis-dashboard-hana` | user-provided, tag `hana` | SQLAlchemy engine (`app/persistence/hana.py`) | `host`, `port`, `user`, `password`, optional `schema`, `certificate` |
| `cloud-logging` | `Cloud Logging` | managed | CF log drain (no code reads it) | none |
| `xsuaa` | `ecn-impact-analysis-dashboard-xsuaa` (private deployment only) | managed `xsuaa` `application` | JWT validation, see [user-authentication.md](user-authentication.md) | read by `sap-xssec` |
| `public-proxy` | `ecn-impact-analysis-dashboard-public-proxy` (public deployment only) | user-provided, tag `ecn-impact-analysis-dashboard-public-proxy` | see [public-access.md](public-access.md) | `proxy_token` |

Not configured: the Destination and Connectivity services. No code of this
application calls them today; the loader still provides
`get_destination_credentials` / `get_connectivity_credentials` for a future
write-back integration.

Non-secret settings stay plain environment variables in the manifest (and in
`api/.env` locally): `AICORE_RESOURCE_GROUP`, `LLM_MODEL`, the upload limits,
`APP_ENV`, `AUTH_MODE`.

### HANA schema

The binding's optional `schema` becomes the connection's `currentSchema`.
Without it, unqualified table names resolve to the login user's own schema.
**This application has always used the login user's own schema**, so the HANA
user-provided service is created without `schema` by default. Adding a
`schema` that differs from the login user points the API at other (possibly
empty) tables; `ensure_schema` would then create a fresh, empty workspace there.

TLS and certificate validation are always on; a binding with
`"encrypt": false` or `"sslValidateCertificate": false` is refused.

## How a binding is selected

`get_service_credentials(kind)` in
[`api/app/integrations/service_bindings.py`](../api/app/integrations/service_bindings.py),
first match wins:

1. a binding whose CF `binding_name` equals `kind`,
2. a user-provided service whose `tags` contain `kind`,
3. a managed service whose `label` equals `kind`.

Several matches at the winning level raise `BindingConfigurationError` instead
of guessing. Error messages name the service and the missing key, never a
value. The API answers such errors on a request with
`503 SERVICE_BINDING_UNAVAILABLE`; a missing HANA binding stops startup.

`vcap-local.json` is read only when `VCAP_SERVICES` is absent, the process is
not inside Cloud Foundry (`VCAP_APPLICATION` unset) and `APP_ENV` is not
`production`.

Key code:

```python
# api/app/integrations/ai_core.py
@lru_cache(maxsize=1)
def get_genai_proxy_client():
    credentials = get_aicore_credentials()
    return get_proxy_client("gen-ai-hub", **credentials.sdk_kwargs())

def create_async_openai_client(**kwargs):
    return AsyncOpenAI(proxy_client=get_genai_proxy_client(), **kwargs)
```

```python
# api/app/persistence/hana.py
def create_hana_engine(credentials=None):
    resolved = credentials or get_hana_credentials()
    return create_engine(URL.create("hana", ...), pool_pre_ping=True,
                         hide_parameters=True, connect_args=hana_connect_args(resolved))
```

## Local development

`services.json` (committed, names only) lists the CF target and the instances.
`scripts/setup_local_bindings.py` fetches the credentials through the CF v3 API
(`cf curl`) without printing any value:

```bash
cf login -a https://api.cf.eu10-005.hana.ondemand.com
.venv/bin/python scripts/setup_local_bindings.py          # writes vcap-local.json (0600)
.venv/bin/python scripts/setup_local_bindings.py status   # services and age of the file
```

- AI Core: a service key `ecn-impact-analysis-dashboard-local-aicore` is
  created on first use (`cf create-service-key --wait`).
- HANA: the user-provided service credentials are read directly.
- XSUAA, Cloud Logging and the public proxy credential are not copied;
  locally the API runs with `AUTH_MODE=local`. `public-proxy` can never be
  written locally.
- Service keys are rotated regularly in many subaccounts; `status` warns when
  the file is older than 7 days.

Then start the API as before (`cd api && uvicorn app.main:app --reload`). The
CLI scripts (`import_conditional_rules.py`, `cleanup_legacy_make_buy_tables.py`,
...) and the opt-in live tests use the same `vcap-local.json`. Unit tests never
see it: `tests/unit/conftest.py` sets an empty `VCAP_SERVICES`.

## Migration from api/.env (one time, run by you)

1. Create the HANA user-provided service from the old `HANA_*` values in
   `api/.env` (through a temporary 0600 file; nothing is printed):

   ```bash
   .venv/bin/python scripts/setup_local_bindings.py hana-ups
   ```

   Add `--with-schema` only if the API must use `HANA_SCHEMA` instead of the
   login user's schema (see "HANA schema" above).

2. Deploy (`./deploy.sh`, see [public-access.md](public-access.md) for the two
   targets). The manifest binds every service.
3. Remove the variables that earlier deployments set on the running API app;
   manifest changes do not unset them:

   ```bash
   cf unset-env <api-app> AICORE_AUTH_URL
   cf unset-env <api-app> AICORE_CLIENT_ID
   cf unset-env <api-app> AICORE_CLIENT_SECRET
   cf unset-env <api-app> AICORE_BASE_URL
   cf unset-env <api-app> HANA_ADDRESS
   cf unset-env <api-app> HANA_PORT
   cf unset-env <api-app> HANA_USER
   cf unset-env <api-app> HANA_PASSWORD
   cf unset-env <api-app> HANA_ENCRYPT
   cf restage <api-app>
   ```

4. Delete the `AICORE_*` (except `AICORE_RESOURCE_GROUP`) and `HANA_*` lines
   from your local `api/.env`.

## Related files

| File | Role |
|---|---|
| `api/app/integrations/service_bindings.py` | `VCAP_SERVICES` / `vcap-local.json` loader and typed getters |
| `api/app/integrations/ai_core.py` | cached Gen AI Hub proxy client, `create_async_openai_client` |
| `api/app/persistence/hana.py` | HANA engine from the binding |
| `api/app/ecn/llm/preflight.py` | `AiCorePreflightConfig.from_binding()` |
| `services.json` | CF target and instance names per kind and deployment |
| `scripts/setup_local_bindings.py` | `local`, `hana-ups`, `public-proxy`, `status` |
| `tests/unit/test_service_bindings.py` | selection order, ambiguity, value-free errors, URL and TLS validation |
| `tests/unit/test_setup_local_bindings.py` | `public-proxy` and `hana-ups` with a faked cf CLI |
| `tests/unit/test_deployment_config.py` | no credential names in deploy files; manifest bindings |

## How to test

```bash
PYTHONPATH=api .venv/bin/python -m pytest -q tests/unit/test_service_bindings.py \
    tests/unit/test_setup_local_bindings.py tests/unit/test_deployment_config.py \
    tests/unit/test_hana_table_contracts.py tests/unit/test_provider_status.py
```

Locally, with `vcap-local.json` present, `GET /api/provider-status` reports
`AVAILABLE` for OAuth and the model when the AI Core binding works.
