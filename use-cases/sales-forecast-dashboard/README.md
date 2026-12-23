# Sales Forecast Dashboard

A sales forecast dashboard built with UI5 Web Components and FastAPI, featuring an interactive map, time series charts, SHAP feature importance visualization and an AI agent for what-if scenario analysis.

## Features

- **Interactive Map**: Visualize DMAs and individual stores with Leaflet
- **Dynamic Marker Sizing**: Markers sized based on predicted sales
- **Zoom-dependent Views**: DMA aggregation at low zoom, individual stores at high zoom
- **Time Series Charts**: Plotly charts with p50/p90 confidence bands
- **SHAP Analysis**: Feature importance visualization for sales predictions
- **AI Agent**: LangGraph forecasting agent on SAP Generative AI Hub (SAP AI Core) for what-if scenarios, diagnostics and reports
- **SAP BTP Sign-in**: SAP Application Router + XSUAA; optional public showcase deployment without sign-in
- **SAP Fiori Design**: UI5 Web Components for consistent SAP look and feel

## Project Structure

```
sales-forecast-dashboard/
├── api/                    # FastAPI backend
│   ├── app/
│   │   ├── main.py        # FastAPI entry point
│   │   ├── security.py    # XSUAA user authentication (require_user)
│   │   ├── source_settings.py  # Data-source specific names (optional local file)
│   │   ├── agent/         # LangGraph forecasting agent and tools
│   │   ├── regressor/     # CatBoost training/inference pipelines
│   │   ├── integrations/  # Service bindings: SAP AI Core, SAP HANA
│   │   ├── models/        # Pydantic models
│   │   ├── routers/       # API endpoints
│   │   ├── services/      # Business logic
│   │   └── data/          # Generated dashboard JSON files (not committed)
│   ├── tests/
│   └── requirements.txt
├── ui/                     # Vite + UI5 frontend
│   ├── index.html         # Main shell
│   ├── package.json
│   └── src/
│       ├── main.js        # App initialization
│       ├── config/        # Route configuration
│       ├── modules/       # Router, navigation and user session
│       ├── services/      # API service layer
│       └── pages/         # Page components
├── approuter/              # SAP Application Router (sign-in, serves the built UI)
├── scripts/                # setup_local_bindings.py, deploy_functions.sh
├── docs/                   # Authentication, service bindings, public access
├── services.json           # Service instance NAMES (no secrets)
├── xs-security.json        # XSUAA scope and Role Collection
├── manifest.yaml           # Cloud Foundry: private deployment (sign-in)
├── manifest-public.yaml    # Cloud Foundry: public showcase (no sign-in)
└── deploy.sh               # Deployment script
```

## Prerequisites

- Python 3.9+
- Node.js 18+ and npm
- Cloud Foundry CLI (`cf`) logged in to a space with:
  - an SAP AI Core instance (Generative AI Hub)
  - SAP HANA Cloud with the tables listed in [Expected HANA Tables](#expected-hana-tables)

## Local Development

Credentials are never kept in `.env` files. SAP AI Core and SAP HANA
credentials come from Cloud Foundry service bindings; on a laptop
`scripts/setup_local_bindings.py` copies them into the git-ignored
`vcap-local.json` (see [docs/service-bindings.md](docs/service-bindings.md)).

### Backend Setup

```bash
# Virtual environment at the project root (deploy.sh and the scripts use it)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r api/requirements.txt

# Non-secret settings (AUTH_MODE=local, AICORE_SERVICE_NAME, ...)
cp api/.env.example api/.env
# Edit api/.env: set AICORE_SERVICE_NAME to your AI Core instance (cf services)

# One-time: create the HANA user-provided service (docs/service-bindings.md),
# then write vcap-local.json with the AI Core and HANA bindings (needs cf login)
.venv/bin/python scripts/setup_local_bindings.py

# Run the server
cd api
uvicorn app.main:app --reload --port 8000
```

Key settings in `api/.env` (all non-secret):

| Variable | Meaning |
|----------|---------|
| `AUTH_MODE` | `local` for development, `xsuaa` (default) in Cloud Foundry, `public` for the showcase |
| `AICORE_SERVICE_NAME` | Name of your SAP AI Core instance; replaces the placeholder in `services.json` |
| `AICORE_RESOURCE_GROUP` | SAP AI Core resource group (default `default`) |
| `CF_APPS_DOMAIN` | Apps domain of your landscape for the routes; empty = detected by `deploy.sh` |
| `SOURCE_SETTINGS_FILE` | Optional JSON with data-source specific names (see below) |

### Frontend Setup

```bash
cd ui

# Install dependencies
npm install

# Create .env file (no key or credential needed; the API runs with AUTH_MODE=local)
cp .env.example .env

# Run development server
npm run dev
```

The frontend will be available at http://localhost:5173

## Dashboard Data

The dashboard JSON files are generated artifacts and are not committed:

- `api/app/data/stores.json`
- `api/app/data/dma_summary.json`
- `api/app/data/timeseries/*.json`

Generate them from your SAP HANA tables before running the dashboard.

### Expected HANA Tables

The dashboard data generator requires these tables in the schema of the HANA binding:

| Table | Required For | Notes |
|-------|--------------|-------|
| `PREDICTIONS_BM` | Dashboard summaries, B&M store time series, DMA time series | Must contain 2024 and 2025 prediction rows. |
| `PREDICTIONS_WEB` | WEB store time series and WEB AUV fields | Must contain 2024 and 2025 prediction rows. |
| `PROFIT_CENTER` | Store names, locations, metadata, and DMA/store joins | Must include latitude and longitude for mapped stores. |
| `CALENDAR` | Runtime fiscal week/month/quarter labels in API responses | Used by the API when serving time-series data. |

The agent and scenario workflows also use:

| Table | Purpose |
|-------|---------|
| `MODEL_B` | Historical feature matrix for scenario planning and what-if forecasts. |
| `AWARENESS_CONSIDERATION` | Brand awareness and consideration signals. |
| `YOUGOV_DMA_MAP` | Market-to-DMA mapping for awareness data. |
| `BUDGET_MARKETING` | Marketing budget inputs. |
| `GA_DMA` | Geographic/DMA mapping support. |

### Generate the JSON Files

With `vcap-local.json` in place (see Backend Setup):

```bash
cd api
python -m app.scripts.regenerate_dashboard_data --dry-run   # validate the HANA connection
python -m app.scripts.regenerate_dashboard_data --verbose   # write the files
```

The script writes `stores.json`, `dma_summary.json`, and the `timeseries/` JSON files under `api/app/data/`. Use `--skip-timeseries` to refresh only `stores.json` and `dma_summary.json`.

### Data-source Specific Names

The code uses generic names. When your raw source files use other names (master
tables workbook, awareness company label, market spellings that differ between
budget and awareness data), copy
`api/app/config/source_settings.example.json` to
`api/app/config/source_settings.local.json` (git-ignored) and adjust it. The
defaults match the anonymized demo data. See `api/app/source_settings.py`.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/dma` | GET | Get all DMAs summary |
| `/api/dma/{name}` | GET | Get specific DMA |
| `/api/stores` | GET | Get all stores |
| `/api/stores?dma={name}` | GET | Get stores by DMA |
| `/api/stores/{id}` | GET | Get specific store |
| `/api/timeseries/store/{id}` | GET | Store timeseries + SHAP |
| `/api/timeseries/dma/{name}` | GET | DMA timeseries |
| `/api/chatbot/chat` | POST | Send a message to the AI agent |

All endpoints except `/api/health` require a signed-in user: in Cloud Foundry
the SAP Application Router signs users in with SAP BTP (XSUAA) and forwards
their token; locally `AUTH_MODE=local` uses a fixed developer identity. See
[docs/user-authentication.md](docs/user-authentication.md).

## Deployment to Cloud Foundry

1. Login to Cloud Foundry:
   ```bash
   cf login -a <api-endpoint>
   ```

2. One-time: create the HANA user-provided service and set
   `AICORE_SERVICE_NAME` in `api/.env` (see
   [docs/service-bindings.md](docs/service-bindings.md)).

3. Run the deployment script:
   ```bash
   ./deploy.sh            # private: SAP BTP sign-in (manifest.yaml)
   ./deploy.sh public     # public showcase without sign-in (manifest-public.yaml)
   ```

The script will:
- Check that the AI Core and HANA service instances exist
- Detect the apps domain of your landscape (or use `CF_APPS_DOMAIN`)
- Create or update the XSUAA instance from `xs-security.json`
- Build the UI into the Application Router and push both apps (`--redact-env`)

Then assign the Role Collection `sales-forecast-dashboard_User` to each user
of the private deployment. The public showcase keeps the original app names
and URL; read [docs/public-access.md](docs/public-access.md) (risks, how to
stop it after demos) before deploying it.

## Tests

```bash
cd api && ../.venv/bin/python -m pytest tests -q
```

```bash
cd approuter && node --test tests/
```

## Technology Stack

### Backend
- **FastAPI**: Modern Python web framework
- **Pydantic**: Data validation
- **uvicorn**: ASGI server
- **LangGraph** + **SAP Generative AI Hub SDK**: AI agent
- **CatBoost** + **SHAP**: Forecasting models and explainability

### Frontend
- **UI5 Web Components**: SAP Fiori design components
- **Vite**: Build tool and dev server
- **page.js**: Client-side routing
- **Leaflet**: Interactive maps
- **Plotly**: Data visualization
