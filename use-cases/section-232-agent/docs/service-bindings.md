# Credentials from Cloud Foundry service bindings

## What and why

The API used to read SAP AI Core and SAP HANA credentials from `api/.env`
(`AICORE_*`, `HANA_*`), which were copied by hand into the Cloud Foundry apps
with `cf set-env`. Those values ended up in shells, `cf env` output and
laptops, and rotating them meant editing several places.

Now every credential comes from a **Cloud Foundry service binding**: CF injects
`VCAP_SERVICES` into the app at runtime and the API reads it through one loader,
[`api/app/integrations/service_bindings.py`](../api/app/integrations/service_bindings.py).
Only non-secret settings (model names, resource group, table names, limits)
remain plain environment variables.

## Bindings

| Kind | CF service instance | Type | Used by | Keys read |
|---|---|---|---|---|
| `aicore` | `ai-core-internal-ai4u` (`binding_name: aicore` in the manifests) | managed `aicore` | private + public API | `serviceurls.AI_API_URL`, `url`, `clientid`, `clientsecret` |
| `hana` | `section-232-agent-hana` | user-provided, tag `hana` | private + public API | `host`, `port`, `user`, `password`, optional `certificate` |
| `xsuaa` | `section-232-agent-xsuaa` | managed `xsuaa` `application` | private API + private approuter | read by `sap-xssec` (see [user-authentication.md](user-authentication.md)) |
| `section-232-agent-public-proxy` | `section-232-agent-public-proxy` | user-provided, same tag | public API + public approuter | `proxy_token` (see [public-access.md](public-access.md)) |

`AICORE_RESOURCE_GROUP` stays a plain environment variable (default `default`).

The HANA binding deliberately has **no `schema` key**. The app never read the
old `HANA_SCHEMA` variable: unqualified tables resolve to the login user's own
schema, and the optional `METAL_COMPOSITION_*_HANA_SCHEMA` settings qualify
tables explicitly. Adding a `schema` to the binding would set `currentSchema`
and silently point the app at other (possibly empty) tables.

Selection order in `get_service_credentials(kind)`: an entry whose
`binding_name` equals the kind, then user-provided services tagged with the
kind, then the managed service label. Several matches at one level raise
`BindingConfigurationError` instead of guessing.

## How the API uses them

| Consumer | File | Behaviour |
|---|---|---|
| AI Core | [`api/app/integrations/ai_core.py`](../api/app/integrations/ai_core.py) | One cached Gen AI Hub proxy client per process, created with explicit credentials, so the SDK never falls back to `AICORE_*` variables or `~/.aicore/config.json` |
| LLM calls | [`workflow/llm.py`](../api/app/services/metal_composition/workflow/llm.py), [`utils/langgraph/common.py`](../api/app/utils/langgraph/common.py) | LangChain `ChatOpenAI`, native OpenAI chat, Google GenAI and Bedrock clients all receive `proxy_client=get_genai_proxy_client()` |
| HANA | [`api/app/utils/hana.py`](../api/app/utils/hana.py) | `HANAConnection` reads the binding on first connect and always uses `encrypt=True` and `sslValidateCertificate=True`. A binding that sets either to `false` is rejected |
| Errors | [`api/app/main.py`](../api/app/main.py) | `BindingConfigurationError` becomes HTTP 503 with a message that names the service and key, never a value |

Key snippet (HANA):

```python
def connect_kwargs(self) -> Dict[str, Any]:
    credentials = self._credentials or get_hana_credentials()
    kwargs = {
        "address": credentials.host, "port": credentials.port,
        "user": credentials.user, "password": credentials.password,
        "encrypt": True, "sslValidateCertificate": True,
    }
```

## Local development

`vcap-local.json` (repo root, gitignored, mode 0600) holds the same structure
as `VCAP_SERVICES`. The loader reads it only when `VCAP_SERVICES` is absent and
never with `APP_ENV=production`. It is generated from service keys by
[`scripts/setup_local_bindings.py`](../scripts/setup_local_bindings.py), using
the instance names in the committed [`services.json`](../services.json)
(names only, no secrets).

```bash
cf login -a https://api.cf.eu10-005.hana.ondemand.com --sso
python scripts/setup_local_bindings.py local     # writes vcap-local.json (aicore, hana)
python scripts/setup_local_bindings.py status    # shows content and age (service keys may rotate)
```

The public proxy credential is never copied to a laptop.

## Migration (run once, by you)

```bash
# 1. Create the HANA user-provided service from the current api/.env values
#    (temporary 0600 file, nothing printed; HANA_SCHEMA is intentionally not copied).
python scripts/setup_local_bindings.py hana-ups

# 2. Deploy (the manifests bind aicore + hana)
./deploy.sh private
./deploy.sh public

# 3. Remove old variables from apps that had them set with cf set-env
cf unset-env section-232-agent-api AICORE_CLIENT_SECRET   # repeat for every AICORE_* / HANA_* variable
cf restage section-232-agent-api

# 4. Local files
python scripts/setup_local_bindings.py local
```

Then delete the `AICORE_*` (except `AICORE_RESOURCE_GROUP`) and `HANA_*` lines
from your local `api/.env`.

Moving to a new HANA instance or schema without the app's tables? See
`docs/hana-fresh-start.md` (`hana-ups --with-schema`, then the population
scripts).

## Tests

```bash
cd api && python -m pytest tests/test_service_bindings.py tests/test_hana_utils.py -v
python -m pytest tests/test_setup_local_bindings.py -v      # from the repo root
```

`api/tests/conftest.py` sets `VCAP_SERVICES=""` for every test, so results do
not depend on whether `vcap-local.json` exists on the machine.
