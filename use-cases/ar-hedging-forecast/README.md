# AR Cash Forecast & FX Hedging Workbench

Full-stack Treasury & Accounts Receivable (AR) cash-flow forecasting workbench built for **SAP Business Technology Platform (SAP BTP)** using **SAP-RPT-1.6** (tabular foundation model on SAP AI Core), **SAP HANA Cloud**, **SAP Generative AI Hub**, **FastAPI**, and **UI5 Web Components for React**.

It generates multi-horizon (`H+1` to `H+4`) document-currency cash-inflow forecasts (`A + F(B + C) + U`) with out-of-sample calibrated uncertainty bands (`P10 / P33 / P50 / P90`), supports collaborative Business Partner review and Hedge Manager approval workflows, and includes a role-scoped AI assistant.

---

## Architecture Overview

The repository is organized around three core components plus deployment/routing support:

```mermaid
flowchart LR
    RAW["data/<CC>/\nRaw SAP ECC / BW Extracts\n(FI, Bank, SD, CDPOS, FX, Plan)"]
    ETL["bdc_etl_reference/\nStandalone Reference ETL\n(SAP BDC / Datasphere in Prod)"]
    DP["SAP HANA Cloud (or SQLite)\n12 Canonical ARCF_DP_* Tables\n+ ARCF_FX_RATE_MONTHLY"]
    API["api/\nFastAPI Backend + Forecasting Engine\n(ML Features, SAP-RPT-1.6, AI Agent)"]
    ARCF["SAP HANA Cloud (or SQLite)\nWorkbench & Audit Tables\n(ARCF_FORECAST_*, ARCF_SUBMISSIONS, ...)"]
    UI["ui/\nReact 19 + UI5 Web Components\n(BP, Hedge Manager, Auditor + AI Chat)"]

    RAW --> ETL --> DP --> API --> ARCF
    API <--> UI
```

### Core Folders

| Folder | Role | Key Contents |
|---|---|---|
| **`api/`** | Runtime backend & ML engine | FastAPI REST API (`app/routers/`), SAP HANA/SQLite repository & schema (`app/db/`), multi-horizon SAP-RPT-1.6 forecasting engine (`app/forecasting/`: Layers A, B, C, Model F, Unlinked U, Goodman uncertainty & band calibration), FX rate book (`app/fx/`), LangGraph AI assistant (`app/agent/`, `app/routers/assistant.py`, `app/services/assistant_service.py`, `app/services/ai_guidance_service.py`), XSUAA/RBAC security (`app/security.py`), compact synthetic demo bundle (`sample_data/`), and seeding script (`scripts/seed_hana.py`). **Reads only canonical `ARCF_DP_*` + `ARCF_FX_RATE_MONTHLY` tables — never raw ERP staging tables.** |
| **`ui/`** | Treasury workbench frontend | React 19 + TypeScript + Vite + [UI5 Web Components for React](https://ui5.github.io/webcomponents-react/v2/). Role-dedicated views for **Business Partner**, **Hedge Manager**, and **Auditor**, interactive forecast vs. actual charts, Excel import/export, forecast run launcher, and a role-scoped AI chat assistant panel (`src/assistant/`). |
| **`bdc_etl_reference/`** | Raw ERP → Data Product ETL | Standalone, zero-dependency reference ETL that transforms raw SAP ECC / BW CSV/TXT extracts in `data/` into **all 13 contract tables (10 core modeling `ARCF_DP_*` tables, `ARCF_DP_CUSTOMER_MASTER`, `ARCF_DP_LOAD_LOG`, and `ARCF_FX_RATE_MONTHLY`)**. Includes full FI/Bank preparation (`fi_bank/`), SD + `CDHDR`/`CDPOS` point-in-time open-order rollback (`sd_orders.py`), SAP BW demand plan parser (`demand_plan.py`), dual-source FX loader (`fx_loader.py`), cycle calendar builder (`calendar_builder.py`), unified CLI (`build_data_products.py`), and a production SAP Databricks SQL blueprint (`databricks/monthly_ecc_snapshot.sql`). In production, SAP Business Data Cloud (Datasphere / SAP Databricks) owns this layer. |
| **`approuter/`** | SAP Application Router | Serves built `ui/` static assets, proxies `/api/*`, handles SAP BTP XSUAA sign-in (`xs-app.json`) or open public showcase mode (`xs-app.public.json`), and SPA fallback (`start.js`). |
| **`tests/`** | Automated verification | Unit and end-to-end test suites covering forecasting math, empty-DB raw-extract ETL → forecast pipeline, XSUAA security, RBAC scoping, AI assistant tools, and white-label invariants. |
| **`docs/`** | Architecture & feature guides | [BDC Data Products & Forecasting](docs/bdc-data-products-and-forecasting.md), [User Authentication](docs/user-authentication.md), [Frontend React + UI5](docs/frontend-react-ui5.md), [AI Chat Assistant](docs/ai-chat-assistant.md), [AI Core Service Binding](docs/ai-core-service-binding.md). |

---

## Multi-Horizon Forecasting Pipeline (`A + F(B + C) + U`)

Executed by `api/app/forecasting/engine.py::run_forecast_cycle` (via CLI or Hedge Manager UI):

1. **Layer A (`layer_a.py`)** — Open third-party AR invoices at cut-off (`ARCF_DP_INVOICE`, `ARCF_DP_PAYMENT_EVENT`, `ARCF_DP_CREDIT_ALLOCATION`) → monthly bank cash receipts (`h = 1..4`) via 5-seed open-EUR-weighted SAP-RPT-1.6 regression, plus top-10 per-currency account drill-downs.
2. **Layer B (`layer_b.py`)** — Open third-party sales orders (`ARCF_DP_OPEN_ORDER_SNAPSHOT`, `ARCF_DP_INVOICE_ORDER_LINK`) → future monthly gross billing (`k = 0..4` in cut mode, `1..4` in EOM mode) via 5-seed SAP-RPT-1.6.
3. **Layer C (`layer_c.py`)** — Unordered future sales (`ARCF_DP_DEMAND_PLAN`) using either `PLAN_ORG` (Bühlmann credibility shrinkage `alpha` per sales organization) or baseline `C0`.
4. **Model F (`model_f.py`)** — Converts future `B + C` invoice cohorts into monthly bank cash receipts (`j = 0..5`) via 5-seed SAP-RPT-1.6 with cut-day `k = 0` tail history and `T052` payment terms (`ARCF_DP_PAYMENT_TERMS`, `ARCF_DP_CUSTOMER_TERMS`).
5. **Unlinked Cash U (`unlinked.py`)** — Trailing 12-month bank receipts (`ARCF_DP_BANK_ACTUALS_MONTHLY`) not traceable to root invoices.
6. **Uncertainty & Band Calibration (`uncertainty.py`)** — Propagates rate and volume variance via Goodman (1960) quadrature and calibrates `P10 / P33 / P50 / P90` strictly out-of-sample (`rms_student_t`, `rms_normal`, or `conformal_abs_z`).

---

## Prerequisites

- **Python 3.10+** (3.12 recommended)
- **Node.js 22+** (includes `npm`)
- **Database**: **SAP HANA Cloud** (SQLite is only used by the automated tests)
- **SAP AI Core / Gen AI Hub** (required for live SAP-RPT-1.6 forecasting and the AI chat assistant; see [docs/ai-core-service-binding.md](docs/ai-core-service-binding.md))
- **Cloud Foundry CLI (`cf`)** & **SAP BTP CLI (`btp`)** (only needed for BTP deployment and role assignment)

---

## Setup from Scratch

### Step 1 — Install Dependencies & Configure Environment

```bash
# 1. Create Python virtual environment and install backend + ETL dependencies
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r api/requirements.txt

# 2. Install frontend dependencies
cd ui && npm install && cd ..

# 3. Create environment files from templates
cp api/.env.example api/.env
cp ui/.env.example ui/.env
```

Edit `api/.env`:
- **Database (SAP HANA Cloud)**: set `HANA_ADDRESS`, `HANA_PORT`, `HANA_USER`, `HANA_PASSWORD`, `HANA_ENCRYPT="True"`, and optional `HANA_SCHEMA`.
- **SAP AI Core (local development)**: AI Core secrets are not stored in `.env`. After `cf login`, run:
  ```bash
  .venv/bin/python api/scripts/setup_local_bindings.py
  ```
  This creates the gitignored `vcap-local.json` binding. For offline RPT cache replay without live AI Core calls, set `RPT_OFFLINE="1"`.
- **Reporting currency**: `REPORTING_CURRENCY="EUR"` (default) is the currency of the "Show in EUR" switches on the edit dialogs and the Receipt Tracking charts; see [docs/reporting-currency.md](docs/reporting-currency.md).
- **Authentication**: Keep `AUTH_MODE="local"` for laptop development (automatically blocked when `APP_ENV=production`).
- **Frontend (`ui/.env`)**: Keep `VITE_API_BASE_URL="http://127.0.0.1:8000"`.

---

### Step 2 — Populate the Database (Choose Path A or Path B)

#### Path A: Quick Start with Synthetic Sample Data (Recommended for Demos & Local Dev)

No raw ERP files are needed. The repository ships a self-contained synthetic bundle in `api/sample_data/` containing the 10 core modeling `ARCF_DP_*` Data Products, `ARCF_DP_LOAD_LOG`, `ARCF_FX_RATE_MONTHLY`, and 8 pre-seeded Workbench cycles:

```bash
PYTHONPATH=api .venv/bin/python api/scripts/seed_hana.py --replace
```

You can immediately launch the UI and explore historical cycles, edit/submit BP forecasts, approve as Hedge Manager, and trigger live SAP-RPT-1.6 forecasts against the synthetic Data Products.

---

#### Path B: Full Setup from Scratch Using Raw SAP ERP Extracts (`data/` Folder)

Use this path when starting from an **empty HANA (or SQLite) schema** and raw SAP ECC / BW files exported into `data/`.

##### 1. Required & Optional Files in `data/`

Organize raw extracts under a company-code folder (e.g. `data/<COMPANY_CODE>/`):

```text
data/<COMPANY_CODE>/
├── actuals/                           # Passed to --extract-dir
│   ├── BSID/BSID.csv                  # [Required - fi] Open AR customer line items
│   ├── BSAD/BSAD.csv                  # [Required - fi] Cleared AR customer line items
│   ├── BKPF/BKPF.csv                  # [Required - fi,sd,fx] Accounting doc headers (CPUDT, STBLG, AWKEY, KURSF, USNAM)
│   ├── FEBKO/FEBKO.csv                # [Required - fi] Electronic bank statement headers
│   ├── FEBEP/FEBEP.csv                # [Required - fi] Electronic bank statement line items (VALUT, NBBLN, KWBTR, VGINT, EPVOZ)
│   ├── KNA1/KNA1.csv                  # [Required - fi,sd] Customer master (KUNNR, LAND1, VBUND third-party filter)
│   ├── KNB1/KNB1.csv                  # [Recommended - fi] Customer company-code payment terms (ZTERM)
│   ├── T052/T052.csv                  # [Recommended - fi] Payment terms master rules
│   ├── VBRK/VBRK.csv                  # [Recommended - sd] Billing headers (VKORG/SALES_ORG, VTWEG, SPART, KUNAG)
│   ├── VBRP/VBRP.csv                  # [Recommended - sd] Billing items (AUBEL, AUPOS, NETWR, MWSBP -> invoice-order links)
│   ├── VBAK/VBAK.csv                  # [Recommended - sd] Sales order headers (VBTYP='C', AUART, VKORG, WAERK, VDATU)
│   ├── VBAP/VBAP.csv                  # [Recommended - sd] Sales order items (KWMENG, NETWR, MWSBP, ABGRU, FAKSP)
│   ├── VBEP/VBEP.csv                  # [Recommended - sd] Schedule lines (EDATU, WMENG, BMENG, LIFSP)
│   ├── VBFA/VBFA.csv                  # [Recommended - sd] Document flow (C->M/N billing, C->J deliveries)
│   ├── VBKD/VBKD.csv                  # [Optional - sd] Sales order payment terms (POSNR='000000', ZTERM)
│   ├── VBPA/VBPA.csv                  # [Optional - sd] Sales order partners (PARVW='RG' Payer)
│   ├── LIKP/LIKP.csv                  # [Optional - sd] Delivery headers (WADAT_IST actual goods issue date)
│   ├── CDHDR/CDHDR.csv                # [Optional - sd] Change document headers (point-in-time SD rollback)
│   ├── CDPOS/CDPOS.csv                # [Optional - sd] Change document items (OBJECTCLAS='VERKBELEG')
│   └── fx_rates/                      # Auto-detected (or pass --fx-dir; files can also live directly in actuals/)
│       ├── TCURR/TCURR.csv            # [Required - fx] SAP exchange rates (KURST, FCURR, TCURR, GDATU, UKURS)
│       ├── TCURF/TCURF.csv            # [Required - fx] Translation factors & ABWCT redirects
│       └── TCURV/TCURV.csv            # [Optional - fx] Rate-type inversion flags (XINVR)
├── forecast/                          # Passed to --forecast-dir (auto-detected if sibling of actuals/)
│   └── .../*.csv or *.txt             # [Recommended - plan] SAP BW Dynamic List Display (.txt/.csv) or canonical plan CSV
└── calendar.csv                       # [Optional] Cycle cut-off dates (ORIGIN_CYCLE, CUTOFF_DATE, DOWNLOAD_DATE, CUTOFF_MODE)
```

> **File format notes:**
> - Every table file can be `.csv` or `.csv.gz`, placed either as `<TABLE>/<TABLE>.csv` or `<TABLE>.csv`.
> - Spark-exported CSVs with backslash-escaped quotes (`\"`) are supported natively.
> - Demand plan files support raw SAP BW Dynamic List Display exports (2-line wrapped pipe `|` or tab `.txt`), converted BW `.csv` exports, and canonical flat `.csv` files (`SNAPSHOT_DATE, PLAN_VERSION, SALES_ORG, PLAN_MONTH, PLAN_LC, CURRENCY`).
> - If `calendar.csv` is omitted, `build_data_products.py` auto-generates one monthly cut-off per month across the invoice window (`--cutoff-mode cut --cutoff-day 24` or `--cutoff-mode eom`).

##### 2. Run the Standalone BDC ETL to Populate All 13 Contract Tables (`ARCF_DP_*` + FX)

```bash
PYTHONPATH=api:. .venv/bin/python bdc_etl_reference/build_data_products.py \
  --company-code <COMPANY_CODE> \
  --extract-dir data/<COMPANY_CODE>/actuals \
  --forecast-dir data/<COMPANY_CODE>/forecast \
  --period-start 2024-10-01 \
  --cutoff-mode cut \
  --order-types <TYPE1>,<TYPE2> \
  --replace
```

Common optional flags (see [bdc_etl_reference/README.md](bdc_etl_reference/README.md) for the complete reference):
- `--calendar-csv data/<COMPANY_CODE>/calendar.csv` — exact historical cut-off and download dates.
- `--residual-posting-keys 06,04` — SAP `BSCHL` residual item posting keys (defaults to `06,04`).
- `--auto-clearing-users <USNAM1,USNAM2>` — `BKPF.USNAM` IDs of automatic cash-application runs (`AUTO_CLEARING`).
- `--plan-providers <PROV1,PROV2> --plan-key-prefix S4_ --plan-version 900` — filter BW InfoProviders, strip source-system prefixes, and choose a plan version.
- `--steps fi,customers,sd,plan,fx` — run all 5 stages (default) or re-run a single stage (e.g. `--steps plan,fx`). `customers` loads the customer names for display only ([docs/customer-names.md](docs/customer-names.md)).
- `--no-strict` — load even if an FI/Bank data control fails. By default a failed control stops the load before anything is written.

This automatically creates the data-product tables (contract file `bdc_etl_reference/arcf_dp_contract.json`), streams large CSVs (`BSAD`, `BKPF`, `VBFA`, `VBRP`, `CDPOS`) with DuckDB when installed (pandas fallback otherwise), runs the FI/Bank data controls, records the load in `ARCF_DP_LOAD_LOG` (the forecast does not run while a load is not finished), and writes in blocks into all 13 contract tables:
`ARCF_DP_INVOICE`, `ARCF_DP_PAYMENT_EVENT`, `ARCF_DP_CREDIT_ALLOCATION`, `ARCF_DP_OPEN_ORDER_SNAPSHOT`, `ARCF_DP_INVOICE_ORDER_LINK`, `ARCF_DP_DEMAND_PLAN`, `ARCF_DP_BANK_ACTUALS_MONTHLY`, `ARCF_DP_CUSTOMER_TERMS`, `ARCF_DP_CUSTOMER_MASTER`, `ARCF_DP_PAYMENT_TERMS`, `ARCF_DP_CYCLE_CALENDAR`, `ARCF_DP_LOAD_LOG`, and `ARCF_FX_RATE_MONTHLY`.

##### 3. Run a Multi-Horizon SAP-RPT-1.6 Forecast Cycle

```bash
PYTHONPATH=api .venv/bin/python -m app.forecasting.run_cycle \
  --origin 2026-08 \
  --company-code <COMPANY_CODE> \
  --variant PLAN_ORG \
  --band-method rms_student_t
```

This runs Layers A, B, C, Model F, Unlinked U, and band calibration against the populated `ARCF_DP_*` tables and persists an immutable run into `ARCF_FORECAST_RUNS`, `ARCF_FORECAST_LINES`, `ARCF_ORG_DETAIL`, `ARCF_DRILLDOWN_ITEMS`, and `ARCF_SUBMISSIONS` (creating an open `DRAFT` submission for the Business Partner).

##### 4. Backfill Historical Cycles (Monitoring Trends & Out-of-Sample Band Calibration)

If you started from an empty `ARCF_FORECAST_RUNS` table, check which cycles are currently stored:

```bash
PYTHONPATH=api .venv/bin/python -c '
from dotenv import load_dotenv; load_dotenv("api/.env")
from app.db import repository as repo
for c in repo.list_cycles():
    print(c["company_code"], c["origin_cycle"], c.get("cutoff_date"), c.get("variant"))
'
```

To populate historical AI-vs-Actual trend charts in Monitoring/Oversight and calibrate the active cycle's `P10 / P33 / P50 / P90` uncertainty bands strictly out-of-sample, run prior cycles from `ARCF_DP_CYCLE_CALENDAR` in **chronological order**, finishing with your active cycle (re-running an already-executed active cycle hits `ARCF_RPT_CACHE` with **0** additional RPT API calls and refreshes its calibrated bands):

```bash
for cycle in 2026-01 2026-02 2026-03 2026-04 2026-05 2026-06 2026-08; do
  echo "=== Running cycle $cycle ==="
  PYTHONPATH=api .venv/bin/python -m app.forecasting.run_cycle \
    --origin "$cycle" \
    --company-code <COMPANY_CODE> \
    --variant PLAN_ORG \
    --band-method rms_student_t
done
```

*(The first cycle is the first one with a published sales plan. A new cycle without a row in `ARCF_DP_CYCLE_CALENDAR` uses the default cut-off rule and stores a warning; a past one is an error unless `--cutoff-date YYYY-MM-DD` is given.)*

---

### Step 3 — Start the Backend & Frontend Locally

Open two terminals from the repository root:

**Terminal 1 — FastAPI Backend (`api/`):**
```bash
source .venv/bin/activate
cd api
uvicorn app.main:app --reload
```
- API root: `http://127.0.0.1:8000`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

**Terminal 2 — React + UI5 Frontend (`ui/`):**
```bash
cd ui
npm run dev
```
- Workbench UI: `http://127.0.0.1:5173`

In local development mode (`AUTH_MODE=local`), use the **Role Switcher** in the top ShellBar to switch freely between **Business Partner**, **Hedge Manager**, and **Auditor**.

---

## How to Use the Application

The workbench enforces role-dedicated workflows across three personas:

### 1. Business Partner (`/bp/submission`, `/bp/monitoring`)
- **Forecast Submission**: Review the AI-generated cash-inflow and invoice-postings forecast by currency and horizon (`H+1`..`H+4`) along with uncertainty bands (`P10`–`P90`), top-10 customer open-AR drill-downs, and sales-org demand plan breakdown.
- **Adjust & Submit**: Override individual currency-horizon cells inline (or bulk-update via **Export / Import Excel**), provide mandatory business commentary for material deviations, and click **Submit for Approval**.
- **My Monitoring**: Track historical accuracy (AI vs. BP vs. actual bank receipts) and review notifications or revision requests from the Hedge Manager.

### 2. Hedge Manager (`/hm/monitoring`, `/hm/consolidation`)
- **Monitoring & Alerts**: Inspect portfolio-wide cash forecasts, drift alerts, AI-generated treasury guidance, and model accuracy across company codes and currencies.
- **Run New AI Forecast**: Click **Run New AI Forecast** to launch either:
  - **Quick Recalibration** — fast synchronous recomputation of `PLAN_ORG` / `C0`, unlinked toggle, and calibration bands on an existing cycle.
  - **Run RPT Forecast from Derived Tables (SAP BDC Data Products → SAP-RPT-1.6)** — launches a full async background job (`ARCF_RECALC_JOBS`) reading `ARCF_DP_*` + `ARCF_FX_RATE_MONTHLY`, with optional cut-off date override and `ARCF_RPT_CACHE` toggle.
- **Consolidation & Approval**: Review submitted Business Partner forecasts by entity, request revisions with inline feedback, approve final figures, and export consolidated FX hedging exposures to Excel.

### 3. Auditor (`/auditor/oversight`, `/auditor/audit`)
- **Oversight & Accuracy**: Read-only performance evaluation of AI vs. BP forecast accuracy against realized bank receipts (`ARCF_DP_BANK_ACTUALS_MONTHLY`) and band coverage.
- **Audit Trail & Runs**: Immutable ledger of every forecast run, parameter change, BP override reason, and Hedge Manager approval (`ARCF_AUDIT_LOG`, `ARCF_FORECAST_RUNS`).

### 4. Role-Scoped AI Assistant (ShellBar Joule Button)
- Click the **Assistant** icon in the ShellBar on any page to open the chat panel (`/api/assistant`).
- Answers questions using live HANA tools strictly scoped to the signed-in user's role and assigned company codes (forecast breakdowns, customer payment history, open AR drill-downs, drift alerts) and proposes workflow actions through explicit confirmation cards.
- Default model: `gpt-6-luna` via the OpenAI Responses API on SAP Gen AI Hub (configurable via `LLM_MODEL` and `LLM_REASONING_EFFORT` in `api/.env`). See [docs/ai-chat-assistant.md](docs/ai-chat-assistant.md).

---

## Deployment to SAP BTP (Cloud Foundry)

The repository supports **private** (XSUAA sign-in + Role Collections) and **public** (open showcase) deployments via [`deploy.sh`](deploy.sh):

| Mode | Command | Manifest | Apps | Security |
|---|---|---|---|---|
| **Private** (recommended) | `./deploy.sh private` | `manifest.yaml` | `ar-cash-forecast-api`, `ar-cash-forecast-ui` | SAP BTP XSUAA sign-in, CSRF, RBAC Role Collections |
| **Public** (open demo) | `./deploy.sh public` | `manifest-public.yaml` | `ar-cash-forecast-public-api`, `ar-cash-forecast-public-ui` | No sign-in (`AUTH_MODE=public`) — stop after demos |

> **Region.** The routes in `manifest.yaml` and `manifest-public.yaml`, the redirect URIs in `xs-security.json` and the `cf login` endpoint below use the `eu10-005` region (`cfapps.eu10-005.hana.ondemand.com`). If your Cloud Foundry space is in another region, replace that domain in these three files with your own apps domain (shown by `cf domains`) and use your region's API endpoint. Route host names must be unique in the region, so change `ar-cash-forecast` in the routes if it is already taken.

```bash
# 1. Login to Cloud Foundry
cf login -a https://api.cf.eu10-005.hana.ondemand.com --sso

# 2. Build UI, sync XSUAA Role Collections, push API (8G memory, 2G disk) + AppRouter, bind Cloud Logging
chmod +x deploy.sh setup-btp-roles.sh
./deploy.sh private

# 3. Assign company-scoped Business Partner and Hedge Manager / Auditor roles (requires btp login)
./setup-btp-roles.sh create-bp-company <COMPANY_CODE> --subaccount <subaccount-id>
./setup-btp-roles.sh assign jane.doe@example.com --role-collection ar-cash-forecast_BP_<COMPANY_CODE> --subaccount <subaccount-id>
./setup-btp-roles.sh assign john.roe@example.com --role-collection ar-cash-forecast_HedgeManager --subaccount <subaccount-id>
./setup-btp-roles.sh assign alex.auditor@example.com --role-collection ar-cash-forecast_Auditor --subaccount <subaccount-id>
```

For full authentication and corporate IdP instructions, see [docs/user-authentication.md](docs/user-authentication.md).

---

## Running Tests

```bash
# Backend unit tests + empty-DB raw-extract-to-forecast E2E test
PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit -q

# Frontend TypeScript check, unit tests, and production bundle
cd ui && npm test && npm run build

# SAP Application Router route & SPA fallback tests
cd approuter && npm test
```
