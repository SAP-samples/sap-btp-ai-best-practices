# SAP AI Core through a Cloud Foundry service binding

## What it is

The API no longer reads SAP AI Core secrets (`AICORE_CLIENT_ID`, `AICORE_CLIENT_SECRET`,
`AICORE_AUTH_URL`, `AICORE_BASE_URL`) from `api/.env` or from `cf push --var` flags.
It reads them only from a **service binding**:

| Where the API runs | Where the credentials come from |
|---|---|
| Cloud Foundry | The AI Core service instance bound to the API app. CF injects its credentials into `VCAP_SERVICES`. |
| Laptop | `<repo>/vcap-local.json`, a file in the same format, written by `api/scripts/setup_local_bindings.py` from a dedicated service key. Gitignored, mode 0600. |

## Why

Copying secrets by hand from a service key into `api/.env`, and again into the app's env with
`deploy.sh`, goes stale when the key is rotated or deleted. The UI then shows
`503 ... invalid_client / Bad credentials` on the AI Risk & Action Assistant.

With a binding, Cloud Foundry delivers the current credentials to the app directly. Locally, one
command creates or repairs the key, and nobody copies secrets.

The approach follows the standard SAP BTP service-binding pattern. It is limited to AI Core; HANA
still uses the `HANA_*` settings.

## How binding discovery works

`api/app/integrations/service_bindings.py` picks exactly one AI Core binding from `VCAP_SERVICES`:

1. **Role match.** An entry with label `aicore` or `user-provided` whose `binding_name` (or `name`)
   is `aicore`, or a user-provided service tagged `aicore`.
2. **Label match.** Otherwise, the single entry with label `aicore`. This is the normal case: a
   managed instance such as `ai-core-internal` bound by its name.
3. **Ambiguity fails.** Two or more candidates raise `BindingConfigurationError`.

The binding fields map to SDK settings like this:

| Binding field | Used as |
|---|---|
| `credentials.serviceurls.AI_API_URL` | `base_url` (with `/v2` added) |
| `credentials.url` | `auth_url` (with `/oauth/token` added) |
| `credentials.clientid` / `clientsecret` | OAuth client credentials |
| env `AICORE_RESOURCE_GROUP` (non-secret, default `default`) | `resource_group` |

There is **no fallback** to `AICORE_*` secret env vars. If no binding is found, the error says what
to do:

```
No AI Core binding found. On Cloud Foundry, bind the aicore service instance to the API app;
locally, run 'python api/scripts/setup_local_bindings.py'.
```

### Key code

```python
# api/app/integrations/ai_core.py
@lru_cache(maxsize=1)
def get_ai_proxy_client():
    credentials = get_aicore_credentials()          # from VCAP_SERVICES
    return get_proxy_client("gen-ai-hub", **credentials.sdk_kwargs())

# api/app/agent/providers.py  (every Gen AI Hub wrapper gets the client)
common: dict[str, object] = {"proxy_client": get_ai_proxy_client()}
```

```python
# api/app/main.py: local runs only; does nothing on CF
load_dotenv()
load_local_bindings()   # vcap-local.json -> VCAP_SERVICES
```

## Inputs and outputs

- **Inputs:**
  - On CF: the AI Core binding (`VCAP_SERVICES`).
  - Locally: `vcap-local.json`.
  - Plus the non-secret settings `AICORE_RESOURCE_GROUP`, `AICORE_SERVICE_INSTANCE` and
    `AICORE_LOCAL_KEY_NAME` from `api/.env`.
- **Outputs:**
  - One cached Gen AI Hub proxy client, used by the AI guidance agent (`create_chat_model`) and
    `make_llm`.
  - `AICoreCredentials`, used by the SAP-RPT REST client (`SAPRPTClient`).
  - `is_aicore_bound()`, which switches AI precomputation and the RPT model on or off.

## Local workflow

```bash
cf login -a https://api.cf.eu10-005.hana.ondemand.com   # target the org/space with the AI Core instance
.venv/bin/python api/scripts/setup_local_bindings.py     # create/reuse key, write vcap-local.json, test it
# then start the API as usual (uvicorn app.main:app --reload from api/)
```

The script:
1. Checks the cf login.
2. Finds the instance and confirms it is `aicore`.
3. Creates or reuses the key `ar-cash-forecast-local-aicore`.
4. Writes `vcap-local.json` in binding format.
5. Verifies it by requesting an OAuth token and listing the RUNNING deployments.

It never prints secrets.

| Problem | Fix |
|---|---|
| `invalid_client` / `Bad credentials` | `.venv/bin/python api/scripts/setup_local_bindings.py --rotate` (deletes and recreates the key) |
| `No AI Core binding found` | Run the script; then restart the API |
| `Instance '...' not found` | `cf target` the right org/space, or set `AICORE_SERVICE_INSTANCE` in `api/.env` |

After the switch, the old `AICORE_AUTH_URL`, `AICORE_CLIENT_ID`, `AICORE_CLIENT_SECRET` and
`AICORE_BASE_URL` lines in `api/.env` are unused and can be deleted.

## Deployment workflow

`deploy.sh` (run by you, never automatically):
- Reads `AICORE_SERVICE_INSTANCE` (default `ai-core-internal`) and `AICORE_RESOURCE_GROUP` from
  `api/.env`, and checks that the instance exists (`cf service`).
- Pushes with `--var aicore_service_instance=...`. Both manifests list it under the API's
  `services:`, so CF binds it.
- Runs `cf unset-env` for the four legacy AI Core secret vars. `cf push` keeps env vars that the
  manifest no longer lists, so they would otherwise stay on the app.

After deploying, check:
- `cf env <api-app>` lists `aicore` under `VCAP_SERVICES`.
- The user-provided env section no longer has `AICORE_CLIENT_SECRET`.

## Related files

| File | Role |
|---|---|
| `api/app/integrations/service_bindings.py` | Binding selection, `AICoreCredentials`, `is_aicore_bound()` |
| `api/app/integrations/local_bindings.py` | Loads `vcap-local.json` locally |
| `api/app/integrations/ai_core.py` | Cached Gen AI Hub proxy client |
| `api/app/agent/providers.py` | Pass `proxy_client` to the model wrappers |
| `api/app/forecasting/rpt_client.py` | SAP-RPT REST client using the binding |
| `api/app/services/ai_guidance_service.py` | `is_ai_precompute_enabled()` checks the binding |
| `api/scripts/setup_local_bindings.py` | Local key and `vcap-local.json` generator |
| `manifest.yaml`, `manifest-public.yaml`, `deploy.sh` | Bind the instance on CF |
| `tests/unit/test_service_bindings.py` | Unit tests |

## How to test

```bash
PYTHONPATH=api .venv/bin/python -m pytest tests/unit/test_service_bindings.py -q
.venv/bin/python api/scripts/setup_local_bindings.py   # prints "token: OK" and the RUNNING deployments
```

Then start the API, open a currency's Forecast Derivation, and press **Retry** on the AI Risk &
Action Assistant. `POST /api/cycles/<cycle>/lines/<ccy>/ai-guidance` should return 200.
