# Customer names next to customer accounts

## 1. What this feature is for

Two places on screen used to show only the customer account number (SAP `KUNNR`, e.g. `0100000001`):
- the "Open Invoices — Top Accounts" tab of the forecast explanation dialog;
- the AI guidance text ("Confirmed root causes", "Recommended decisions & next steps").

A Business Partner then had to look up each account in SAP. Both places now show the customer name next to the number. The name comes from SAP `KNA1.NAME1`.

**The names are for display only.**
- They are never a model input. SAP-RPT-1 still sees the account id only.
- They are never sent to the language model. The AI agent keeps writing account numbers, and the screen adds the names afterwards.

## 2. Data

### Table `ARCF_DP_CUSTOMER_MASTER`

Defined in both contract files (`bdc_etl_reference/arcf_dp_contract.json`, `api/app/db/arcf_dp_contract.json`). The app creates it at start-up, like every contract table.

| Column | Type | Meaning |
|---|---|---|
| `COMPANY_CODE` | NVARCHAR(10) | SAP company code |
| `CUSTOMER_ID` | NVARCHAR(30) | `KUNNR`, 10 digits with leading zeros |
| `CUSTOMER_NAME` | NVARCHAR(200), may be NULL | `KNA1.NAME1`, trimmed; a blank name is NULL |

Rules (`bdc_etl_reference/customer_master.py`, `build_customer_master`):
- Only the customers that `KNB1` lists for the company code are kept. Without KNB1 rows, every KNA1 customer is kept.
- The table is a snapshot of the master data. Each load replaces the rows of the company code.

The table is **not** in `DP_TABLE_NAMES`, so the forecast never requires it. Without it, the screens show the numbers alone, as before.

### ETL step `customers`

- A new step of `bdc_etl_reference/build_data_products.py` (`steps.run_customers`).
- It is part of the default `--steps fi,customers,sd,plan,fx`.
- It reads only KNA1 and KNB1, so it can run alone in a few seconds:

```bash
PYTHONPATH=. .venv/bin/python bdc_etl_reference/build_data_products.py --company-code <CC> --extract-dir <actuals folder> --steps customers
```

A failed or interrupted `customers` load never blocks a forecast.
- `api/app/forecasting/preflight.py` lists the step in `DISPLAY_ONLY_STEPS`.
- Its state gives a warning, not an error.
- Its load is not recorded as the data load a forecast run was made with.

## 3. API

- `repository.get_customer_names(company_code, ids) -> {customer_id: name}`: one `IN` query; accounts without a name are left out.
- `GET /api/cycles/{cycle}/lines/{ccy}/drilldown` (`monitoring_service.build_drilldown_payload`) now returns:
  - `open_item_accounts[].account_name`: the name, or null;
  - `account_names`: a map with the name of every top account of the currency.
- The AI agent tools do not get names:
  - `get_currency_drilldown` calls `build_drilldown_payload(..., include_customer_names=False)`;
  - `analyze_payer_concentration` and the customer tools read `ARCF_DRILLDOWN_ITEMS`, which has no name.

## 4. UI

- **Top Accounts tab** (`ui/src/components/CurrencyDrilldownDialog.tsx`): the column is "Customer (Account / Name)". The name is shown under the number in grey.
- **AI guidance card** (`ui/src/components/AiGuidanceCard.tsx`): receives `accountNames` and passes every text through `withCustomerNames` (`ui/src/utils/customerNames.ts`).

The helper finds 6 to 10 digit numbers. It pads them to 10 digits and looks them up in the map. A known number gets its name in brackets. Example:

```
before: Confirm receipt timing for accounts 0100000001 (CHF 1.0M open), ...
after:  Confirm receipt timing for accounts 0100000001 (<name>) (CHF 1.0M open), ...
```

The helper leaves alone:
- numbers that are not in the map;
- amounts such as "1.17M";
- numbers that already have their name after them.

Guidance cards already stored in HANA (`ARCF_AI_GUIDANCE`) show the names at once, with no regeneration.

## 5. Notes

- Some customer accounts are collective accounts. Their `NAME1` is a group label rather than a company name. It is shown as it is.
- No customer name appears in code, tests or docs. The tests use invented names ("Fake Customer One", "Test Customer A").

## 6. Files

| File | Role |
|---|---|
| `bdc_etl_reference/customer_master.py` | Builds the rows from KNA1 + KNB1 |
| `bdc_etl_reference/steps.py` | `run_customers`, `DISPLAY_ONLY_STEPS` |
| `api/app/forecasting/preflight.py` | Display-only steps never block a forecast |
| `api/app/db/repository.py` | `get_customer_names` |
| `api/app/services/monitoring_service.py` | `account_name`, `account_names` in the drilldown |
| `ui/src/utils/customerNames.ts` | `withCustomerNames` |
| `ui/src/components/AiGuidanceCard.tsx`, `CurrencyDrilldownDialog.tsx` | Display |

## 7. How to test

```bash
PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_customer_names.py tests/unit/test_preflight.py tests/unit/test_bdc_etl_end_to_end.py -q
```

```bash
cd ui && npm test
```

By hand:
1. Load the names with the command in section 2.
2. Open a currency's explanation dialog. The Top Accounts tab shows a name under each account, and the AI card shows "0100... (<name>)".
