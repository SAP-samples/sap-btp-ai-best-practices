# SAP BDC Reference ETL (`bdc_etl_reference/`)

Complete, standalone reference implementation of the **raw SAP ERP → canonical `ARCF_DP_*` + `ARCF_FX_RATE_MONTHLY`** ETL pipeline.

Starting from an **empty SAP HANA Cloud schema (or SQLite database)** and raw SAP ECC / BW extract files on disk (`BSID`, `BSAD`, `BKPF`, `FEBKO`, `FEBEP`, `KNA1`, `KNB1`, `T052`, `VBAK`, `VBAP`, `VBEP`, `VBFA`, `VBKD`, `VBPA`, `VBRK`, `VBRP`, `LIKP`, `CDHDR`, `CDPOS`, `TCURR`, `TCURF`, `TCURV`, and Demand Plan exports), this package builds and populates **all 13 contract tables (10 core modeling `ARCF_DP_*` tables, `ARCF_DP_CUSTOMER_MASTER`, `ARCF_DP_LOAD_LOG`, and `ARCF_FX_RATE_MONTHLY`)** in blocks of rows.

> **Production Ownership**: This folder stays **outside `api/`**. In a production landscape, an SAP BDC / SAP Datasphere / SAP Databricks data engineering team owns these transformations and publishes the `ARCF_DP_*` and `ARCF_FX_RATE_MONTHLY` Data Products directly into SAP HANA Cloud. The runtime `api/` backend never imports `bdc_etl_reference/` or reads raw ERP tables, and this package never imports `api/`: they share the table contract (`arcf_dp_contract.json`, two equal copies) and the HANA credentials.

---

## Modules

| Module | Stage | Responsibility | Target HANA Tables |
|---|---|---|---|
| `config.py` | Shared | `EtlConfig` dataclass (company code, order types, auto-clearing users, demand plan filters, control thresholds) | — |
| `csv_io.py`, `row_filters.py` | Shared | Spark-escaped SAP CSV reading with DuckDB, or with pandas and the same filters (the reason is logged), zero-padding | All |
| `contract.py`, `database.py`, `table_writer.py` | Shared | Table contract, connection and table creation, bulk writing | All |
| `steps.py`, `load_log.py` | Shared | The four steps, and the record of each load | `ARCF_DP_LOAD_LOG` |
| `fi_bank/` | `fi` | Full FI/AR & Bank preparation: third-party `VBUND` filter, multi-level residual chains (`REBZG` / `ZUONR` / `XBLNR`), `DIRECT` / `INDIRECT` / multi-hop `CHAIN` bank links, `AUTO_CLEARING`, `split_untraced_cash` (`CLEARING_REST` / `NONCASH`), `REFERENCE` + `CLEARING_GROUP` backward-walk credit allocation, reconciliation controls, monthly bank actuals, `KNB1`, `T052` | `ARCF_DP_INVOICE`, `ARCF_DP_PAYMENT_EVENT`, `ARCF_DP_CREDIT_ALLOCATION`, `ARCF_DP_BANK_ACTUALS_MONTHLY`, `ARCF_DP_CUSTOMER_TERMS`, `ARCF_DP_PAYMENT_TERMS` |
| `calendar_builder.py` | `fi` | Cycle cut-off calendar from `--calendar-csv` or auto-generated monthly cut-offs | `ARCF_DP_CYCLE_CALENDAR` |
| `sd_orders.py` | `sd` | `BKPF.AWKEY -> VBRK` sales-org enrichment on invoices, `CDHDR`/`CDPOS` point-in-time open-order snapshot rollback across all calendar cut-offs, `VBFA` Layer-A billing subtraction, `LIKP` delivered-not-invoiced detection, `VBRP(AUBEL, AUPOS)` proportional invoice-order links | `ARCF_DP_INVOICE` (enriched), `ARCF_DP_OPEN_ORDER_SNAPSHOT`, `ARCF_DP_INVOICE_ORDER_LINK` |
| `demand_plan.py` | `plan` | SAP BW Dynamic List Display (`.txt` pipe/tab 2-line wrapped and `.csv`) + canonical CSV parser, prefix stripping, InfoProvider filtering | `ARCF_DP_DEMAND_PLAN` |
| `fx_loader.py` | `fx` | Dual-source monthly FX resolution: `SAP_RATE_TABLE` (`TCURR`/`TCURF`/`TCURV`) + `DOCUMENT_RATE` (`BKPF.KURSF`) | `ARCF_FX_RATE_MONTHLY` |
| `build_data_products.py` | CLI | Unified end-to-end driver (`--steps fi,customers,sd,plan,fx`) with `--replace` and control gating (`--no-strict` disables it) | All 13 contract tables (`ARCF_DP_*` + `ARCF_FX_RATE_MONTHLY`) |
| `databricks/monthly_ecc_snapshot.sql` | Reference | Production SAP Databricks / Datasphere SQL blueprint for recurring monthly cut-off snapshots (no `CDPOS` rollback needed in production) | All `ARCF_DP_*` |

---

## End-to-End Setup from Scratch (Empty HANA Schema + Raw `data/` Folder)

### 1. Ensure HANA Connection Is Configured
The credentials are read from the environment, from the file named by `ETL_ENV_FILE`, from `bdc_etl_reference/.env` or from `api/.env` (`HANA_ADDRESS`, `HANA_PORT`, `HANA_USER`, `HANA_PASSWORD`, optional `HANA_SCHEMA`).

### 2. Populate All 13 Contract Tables (`ARCF_DP_*` + `ARCF_FX_RATE_MONTHLY`)
```bash
PYTHONPATH=. python3 bdc_etl_reference/build_data_products.py \
  --company-code <COMPANY_CODE> \
  --extract-dir /path/to/data/<COMPANY_CODE>/actuals \
  --forecast-dir /path/to/data/<COMPANY_CODE>/forecast \
  --period-start 2024-10-01 \
  --cutoff-mode cut \
  --order-types <TYPE1>,<TYPE2> \
  --replace
```

Useful optional flags:
- `--calendar-csv /path/to/cycle_calendar.csv` — supply exact historical cut-off & download dates (`ORIGIN_CYCLE`, `CUTOFF_DATE`, `DOWNLOAD_DATE`, `CUTOFF_MODE`). If omitted, one monthly cut-off is auto-generated for every month in the invoice window.
- `--fx-dir /path/to/fx_rates` — override FX extract folder (auto-checks `<extract-dir>/fx_rates` then `<extract-dir>`).
- `--auto-clearing-users USER1,USER2` — `BKPF.USNAM` IDs for automated cash-application runs (`AUTO_CLEARING`).
- `--plan-providers PROV1,PROV2 --plan-key-prefix S4_ --plan-version 900` — filter SAP BW InfoProviders, strip source-system prefixes, and select a plan version.
- `--steps fi,customers,sd,plan,fx` — run all five stages (default) or re-run individual stages (e.g. `--steps plan,fx`). `customers` writes `ARCF_DP_CUSTOMER_MASTER` (KNA1.NAME1, display only) and can run alone.
- `--no-strict` — load even if an FI/Bank data control fails. By default a failed control stops the load before anything is written (exit code `1`).
- `--chunk-rows 5000` — rows per insert block.

### Controls
Three controls can fail: "cash vs bank" (more cash than the bank lines), "link fields" (residual items whose parent is in the data but was not found) and "cash without bank line". The others inform: cash below the bank (more than 5 % in a month and currency), payments cut to zero and money moved by the bank split, cross-currency payments and credit allocation. The results are printed and kept in `ARCF_DP_LOAD_LOG.CONTROLS`.

### Known limit: amounts use the final state
A credit that arrives after a payment lowers the amount of that earlier payment, because the payment is the invoice minus all its credits. Past cut-offs therefore see slightly lower payments than SAP showed on that day: about 0.1 % to 0.2 % of the linked cash. The validated research data has the same rule, so it was left as it is.

### 3. Run the Multi-Horizon SAP-RPT-1.6 Forecast Cycle
Once `ARCF_DP_*` and `ARCF_FX_RATE_MONTHLY` are populated, run a forecast cycle from the CLI (or click **Run New AI Forecast → Run RPT Forecast from Derived Tables** in the Hedge Manager UI):

```bash
PYTHONPATH=api python3 -m app.forecasting.run_cycle \
  --origin 2026-08 \
  --company-code <COMPANY_CODE> \
  --variant PLAN_ORG \
  --band-method rms_student_t
```

This writes the forecast outputs into `ARCF_FORECAST_RUNS`, `ARCF_FORECAST_LINES`, `ARCF_ORG_DETAIL`, `ARCF_DRILLDOWN_ITEMS`, and syncs the active `DRAFT` BP submission in `ARCF_SUBMISSIONS`.
