# SAP BDC Data Products & Multi-Horizon AR Cash Forecasting Architecture

## 1. Architectural Boundary: SAP BDC vs. `api/`

This application cleanly separates **enterprise ERP data preparation** from **ML forecasting and Treasury workbench execution**:

```mermaid
flowchart LR
    ERP["SAP ECC / S/4HANA\n(Raw FI, Bank, SD, FX, Demand Plan)"]
    BDC["SAP Business Data Cloud\n(Datasphere / SAP Databricks)\nPoC Reference: bdc_etl_reference/"]
    DP["SAP HANA Cloud\nCanonical ERP-Fact Data Products\n(ARCF_DP_* + ARCF_FX_RATE_MONTHLY)"]
    API["api/ (FastAPI + Forecasting Engine)\nML Feature Engineering + SAP-RPT-1.6\n(Layers A, B, C, Model F, Unlinked U, Bands)"]
    ARCF["SAP HANA Cloud\nWorkbench & Audit Tables\n(ARCF_*)"]

    ERP --> BDC --> DP --> API --> ARCF
```

- **Why raw ERP tables stay outside `api/`**: Raw ECC extracts (`BSID`, `BSAD`, `BKPF`, `FEBEP`, `FEBKO`, `FEBRE`, `VBAK`, `VBAP`, `VBEP`, `VBFA`, `VBRK`, `VBRP`, `LIKP`, `LIPS`, `CDHDR`, `CDPOS`, `TCURR`, Demand Plan) can reach many GB and depend on ERP-specific table layouts (ECC vs. S/4HANA `ACDOCA`). In production, SAP BDC (Datasphere / SAP Databricks) transforms those raw tables into compact, governed **ERP-fact Data Products** (`ARCF_DP_*`).
- **Why `api/` owns all ML feature engineering**: Thresholds and model choices (e.g., `100,000 EUR` small-customer pooling (`SMALL_CUSTOMERS`), due-date aging buckets, Layer B/C `IN_B` splits, Bühlmann credibility shrinkage `alpha`, `k = 0` cut-day tail histories, and 5-seed SAP-RPT-1.6 inference) live exclusively inside `api/app/forecasting/`. Tuning the model never requires changing BDC Data Products.
- **ECC → S/4HANA Invariant**: Migrating the source ERP from ECC to S/4HANA only modifies the BDC ETL layer (`bdc_etl_reference/`). Neither the `ARCF_DP_*` schema nor `api/`/`ui/` changes.

---

## 2. Canonical HANA Data Product Contract (`ARCF_DP_*`)

The contract is the file `api/app/db/arcf_dp_contract.json`, which the application validates on startup (`api/app/db/schema.py`). The reference ETL has its own copy (`bdc_etl_reference/arcf_dp_contract.json`); a test checks that they are equal.

| Table | Granularity & Purpose | Key Columns |
|---|---|---|
| `ARCF_DP_INVOICE` | Cleaned third-party AR root & residual invoices enriched with `SALES_ORG` | `ITEM_KEY`, `ROOT_INVOICE_KEY`, `COMPANY_CODE`, `CUSTOMER_ID`, `CURRENCY`, `POSTING_DATE`, `ENTRY_DATE`, `DOCUMENT_DATE`, `CLEARING_DATE`, `NET_DUE_DATE`, `PAYMENT_TERMS`, `AMOUNT_DC`, `AMOUNT_LC`, `ITEM_ROLE`, `IS_REVERSED`, `IN_WINDOW`, `SALES_ORG` |
| `ARCF_DP_PAYMENT_EVENT` | Bank-dated `FULL`/`PARTIAL` receipts plus `CENSOR`/`REVERSED` events with strict `KNOWN_DATE` | `EVENT_ID`, `COMPANY_CODE`, `ROOT_INVOICE_KEY`, `EVENT_TYPE`, `LABEL_SOURCE` (`DIRECT`/`INDIRECT`/`CHAIN`), `EVENT_DATE`, `KNOWN_DATE`, `PAID_AMOUNT_DC`, `PAID_AMOUNT_LC` |
| `ARCF_DP_CREDIT_ALLOCATION` | Credit notes of each root invoice, one row per invoice and `KNOWN_DATE` | `ALLOC_ID`, `COMPANY_CODE`, `ROOT_INVOICE_KEY`, `KNOWN_DATE`, `CREDIT_AMOUNT_DC`, `CREDIT_AMOUNT_LC` |
| `ARCF_DP_OPEN_ORDER_SNAPSHOT` | Recurring monthly cut-off snapshots of open third-party SD order items | `SNAPSHOT_ID`, `COMPANY_CODE`, `SNAPSHOT_DATE`, `ORDER_ID`, `ITEM_NO`, `PAYER_ID`, `CURRENCY`, `SALES_ORG`, `ORDER_TYPE`, `PAYMENT_TERMS`, `STATUS`, `OPEN_DC`, `OPEN_LC`, `ORDER_DATE`, `REQ_DELIVERY_DATE`, `IS_DELIVERED`, `IS_CONFIRMED`, `DELIVERED_SHARE` (delivered part of the quantity still to invoice, 0 to 1), `CONFIRMED_SHARE` (confirmed part of the ordered quantity, 0 to 1) |
| `ARCF_DP_INVOICE_ORDER_LINK` | Proportional link between posted invoices and source sales order items (enables exact `IN_B` split) | `LINK_ID`, `COMPANY_CODE`, `ROOT_INVOICE_KEY`, `ORDER_ID`, `ITEM_NO`, `ALLOC_SHARE` |
| `ARCF_DP_DEMAND_PLAN` | Sales / demand plan snapshots (main version set by `demand_plan_version` in the forecast config) by sales org and target month | `PLAN_ID`, `COMPANY_CODE`, `SNAPSHOT_DATE`, `PLAN_VERSION`, `SALES_ORG`, `PLAN_MONTH`, `PLAN_LC`, `CURRENCY` |
| `ARCF_DP_BANK_ACTUALS_MONTHLY` | Monthly third-party customer bank receipts (`AB01` credits with customer document reference) | `COMPANY_CODE`, `VALUE_MONTH`, `CURRENCY`, `ACTUAL_BANK_DC`, `LINE_COUNT` |
| `ARCF_DP_CUSTOMER_TERMS` | Customer default payment terms (`KNB1.ZTERM`) | `COMPANY_CODE`, `CUSTOMER_ID`, `PAYMENT_TERMS` |
| `ARCF_DP_PAYMENT_TERMS` | Payment terms master (`T052`) | `COMPANY_CODE`, `PAYMENT_TERMS`, `DAY_LIMIT`, `BASELINE_RULE`, `FIXED_DAY`, `ADD_MONTHS`, `DAYS_1..3`, `FIXED_DAY_1`, `ADD_MONTHS_1` |
| `ARCF_DP_CYCLE_CALENDAR` | Historical & planned cycle cut-off dates (`cut` vs. `eom` mode) | `COMPANY_CODE`, `ORIGIN_CYCLE`, `CUTOFF_DATE`, `DOWNLOAD_DATE`, `CUTOFF_MODE` |
| `ARCF_DP_LOAD_LOG` | One row per step of a data load: status, start, end and last day the data covers | `COMPANY_CODE`, `LOAD_ID`, `STEP`, `STATUS` (`PENDING`, `RUNNING`, `COMPLETED`, `FAILED`, `NOT_RUN`, `REJECTED`), `STARTED_AT`, `FINISHED_AT`, `DATA_UNTIL`, `ROWS_WRITTEN`, `CONTROLS` |
| `ARCF_FX_RATE_MONTHLY` | Monthly resolved FX rates (`SAP_RATE_TABLE` preferred over `DOCUMENT_RATE`) | `COMPANY_CODE`, `CCY`, `LOCAL_CCY`, `MONTH`, `SOURCE`, `LOCAL_PER_UNIT` |
| `ARCF_RPT_CACHE` | Optional SHA-256 keyed cache of SAP-RPT-1.6 JSON responses | `REQUEST_HASH`, `MODEL_NAME`, `RESPONSE_JSON`, `CREATED_AT` |

---

## 3. Forecasting Pipeline Execution (`A + F(B + C) + U`)

The shared engine in `api/app/forecasting/engine.py::run_forecast_cycle` executes 6 stages:
1. **Validate & Load**: Verifies the last data load, the company parameters (`ARCF_COMPANY_CONFIG`), the input tables, the exchange rates and the AI Core binding, and stops with a message that says what is missing (`preflight.py`).
2. **Layer A (`layer_a.py`)**: Builds zero-leakage open-invoice snapshots at cut-off, runs 5-seed SAP-RPT-1.6 (`h = 1..4`), and produces top-10 per-currency `ARCF_DRILLDOWN_ITEMS`.
3. **Layer B (`layer_b.py`)**: Pools `ARCF_DP_OPEN_ORDER_SNAPSHOT` (`100k EUR` small-customer threshold), computes realized billing via `ARCF_DP_INVOICE_ORDER_LINK`, and runs 5-seed SAP-RPT-1.6 (`k = 0..4` in cut mode, `1..4` in EOM mode).
4. **Layer C (`layer_c.py`) + Model F (`model_f.py`) + Unlinked U (`unlinked.py`)**: Computes `PLAN_ORG` (Bühlmann credibility `alpha`) or `C0`, converts `B + C` invoice cohorts into cash via 5-seed SAP-RPT-1.6 with cut-day `k = 0` tail history, and estimates trailing 12-month unlinked receipts `U`.
5. **Uncertainty & Band Calibration (`uncertainty.py`)**: Propagates rate and volume variance via Goodman (1960) quadrature and calibrates `P10 / P33 / P50 / P90` strictly out-of-sample against closed prior cycles (`rms_student_t`, `rms_normal`, or `conformal_abs_z`).
6. **Atomic Persistence**: Writes an immutable run into `ARCF_FORECAST_RUNS`, `ARCF_FORECAST_LINES`, `ARCF_ORG_DETAIL`, and `ARCF_DRILLDOWN_ITEMS`, syncing any open `DRAFT` BP submission without overwriting BP edits.

### Running via CLI / Scheduled Batch (CF Task or SAP BTP Job Scheduler)

```bash
PYTHONPATH=api python3 -m app.forecasting.run_cycle \
  --origin 2026-08 \
  --company-code <COMPANY_CODE> \
  --variant PLAN_ORG \
  --band-method rms_student_t
```

### Bootstrapping from Scratch with Raw ERP Extracts (`bdc_etl_reference/`)

Starting from an empty HANA schema and raw SAP CSV/BW files on disk (no pre-seeded data):

```bash
# 1. Populate all 13 contract tables (12 ARCF_DP_* tables + ARCF_FX_RATE_MONTHLY: FI, Customers, Bank, SD+CDPOS, Demand Plan, FX)
PYTHONPATH=. python3 bdc_etl_reference/build_data_products.py \
  --company-code <COMPANY_CODE> \
  --extract-dir /path/to/actuals \
  --forecast-dir /path/to/forecast \
  --replace

# 2. Run the SAP-RPT-1.6 forecasting cycle against the populated Data Products
PYTHONPATH=api python3 -m app.forecasting.run_cycle \
  --origin 2026-08 \
  --company-code <COMPANY_CODE> \
  --variant PLAN_ORG \
  --band-method rms_student_t
```

### Running via UI (Hedge Manager)

Open **Hedge Manager → Monitoring → Run New AI Forecast** and choose:
- **Quick Recalibration**: fast synchronous recomputation of `PLAN_ORG` / `C0`, unlinked toggle, and bands on an existing cycle.
- **Run RPT Forecast from Derived Tables (SAP BDC Data Products → SAP-RPT-1.6)**: launches an async background job tracked in `ARCF_RECALC_JOBS`, with optional cut-off date override and `ARCF_RPT_CACHE` toggle.

---

## 4. Seeding a New Environment

### Bootstrapping Any New Environment (No Raw ERP Extract Required)

```bash
PYTHONPATH=api python3 api/scripts/seed_hana.py --replace
```

This loads the compact 100% synthetic bundle in `api/sample_data/` containing both:
- The 10 core modeling `ARCF_DP_*` tables, `ARCF_DP_LOAD_LOG`, and `ARCF_FX_RATE_MONTHLY` (demonstrating the SAP BDC Data Product output so the RPT forecast pipeline works live end-to-end).
- Pre-seeded historical and active `ARCF_*` cycles so the Workbench UI boots immediately.
