# Data-source settings and landscape settings

## What it is

The code uses only generic names. Values that depend on a particular data
provider or Cloud Foundry landscape are configuration and are read at runtime:

| Setting | Where | Default | Used by |
|---|---|---|---|
| Master tables workbook file name | `source_settings.local.json` → `master_tables_file` | `master_tables.xlsx` | `regressor/io_utils.py`, `agent/paths.py`, `agent/tools/budget.py` |
| Awareness company label | `source_settings.local.json` → `awareness_company` | `Sample Retailer` | `agent/tools/budget.py` (filters AWARENESS_CONSIDERATION) |
| Raw "own stores within 20 miles" column | `source_settings.local.json` → `own_store_count_column` | `Own Store within 20 Miles` | `regressor/io_utils.py` (demographics → `own_stores_nearby`) |
| Budget → awareness market aliases | `source_settings.local.json` → `budget_market_aliases` | `{}` | `agent/tools/budget.py` |
| Budget DMA → market_city special cases | `source_settings.local.json` → `budget_dma_market_city` | `{}` | `regressor/io_utils.py` (`_extract_market_city`) |
| SAP AI Core instance name | `api/.env` → `AICORE_SERVICE_NAME` | placeholder `__AICORE_INSTANCE__` in `services.json` | `deploy.sh`, `scripts/setup_local_bindings.py` |
| Cloud Foundry apps domain | `api/.env` → `CF_APPS_DOMAIN` | detected from `cf curl /v3/domains` (first shared domain) | `deploy.sh` → `((apps_domain))` in both manifests, `__CF_APPS_DOMAIN__` in `xs-security.json` |

## What it is for

- Customer-specific file names, column headers, company labels and market
  spellings stay out of the code base (anonymization).
- The same code deploys to any SAP BTP landscape without editing manifests.

## Inputs and outputs

- Input: optional `api/app/config/source_settings.local.json` (git-ignored and
  cf-ignored) or the file named by `SOURCE_SETTINGS_FILE`; optional
  `AICORE_SERVICE_NAME` and `CF_APPS_DOMAIN` in `api/.env` or the shell.
- Output: `get_source_settings()` returns a frozen `SourceSettings` dataclass;
  `deploy.sh` passes `--var apps_domain=...` to `cf push` and renders a
  temporary `xs-security.json` with the domain.

Example settings file (`api/app/config/source_settings.example.json`):

```json
{
  "master_tables_file": "master_tables.xlsx",
  "awareness_company": "Sample Retailer",
  "budget_market_aliases": {"MUENCHEN-SUED": "MUENCHEN SUED"},
  "budget_dma_market_city": {"National": null}
}
```

Reading a setting:

```python
from app.source_settings import get_source_settings

company = get_source_settings().awareness_company
```

## Files

- `api/app/source_settings.py`: loader and defaults
- `api/app/config/source_settings.example.json`: file format
- `scripts/deploy_functions.sh`: `resolve_cf_apps_domain`, `set_deploy_routes`,
  `service_name`, `sync_xsuaa_service`
- `scripts/setup_local_bindings.py`: `apply_service_name_overrides`
- `manifest.yaml`, `manifest-public.yaml`, `xs-security.json`: domain placeholders

## How to test

```bash
cd api && ../.venv/bin/python -m pytest tests/test_source_settings.py tests/test_deployment.py -v
```
