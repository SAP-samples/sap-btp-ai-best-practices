# Calibrated P10-P90 ranges of the cash forecast

## 1. What the range is

The app shows a shaded P10-P90 range around each AI cash forecast:
- **P10:** the forecast is expected to be below the actual bank receipts in about 9 of 10 months.
- **P90:** the forecast is expected to be above the actual bank receipts in about 9 of 10 months.

So the actual should fall inside the range about 8 times out of 10.

The range is built in two steps (`api/app/forecasting/uncertainty.py`, `calibrate_total_band`, called by `calibration.calibrate_cycle`):

1. **The model's own uncertainty.** The model gives a standard deviation (SD) for each part of the forecast: open invoices (A), invoice-to-cash timing (F), open orders (B), orders not yet placed (C) and unlinked receipts (U). These are combined into one SD per currency and month.
2. **Calibration.** That SD is multiplied by a factor k. k is learned from the errors of earlier forecasts. For each earlier forecast, the error is z = (actual - forecast) / SD. k is the typical size of those errors (root mean square, with |z| capped at 5). P10 and P90 are then forecast -/+ t(0.90) x k x SD, with a Student-t quantile that depends on the number of earlier forecasts.

Only earlier forecasts count, and only when their month had already closed on the forecast day. So no later information is used (ex-ante).

## 2. Calibration state (`K_SOURCE`)

The state depends on how many earlier forecasts there are:

| K_SOURCE | Meaning | Shown in the app as |
|---|---|---|
| PRIOR | no earlier forecast: default k = 1.25 | "Default width: no earlier forecasts to calibrate on yet" |
| SHRUNK_* | 1 to 3 earlier forecasts of the same currency and horizon, or only of other currencies or horizons; k is pulled toward 1.25 | "Partly calibrated: N earlier forecasts, pulled toward the default width" |
| EXACT | at least 4 earlier forecasts of the same currency and horizon | "Calibrated on N earlier forecasts" |
| EOM_ROLLING | line of the month-end model run | month-end model wording |
| APP_RECALIBRATE | after "Recalculate AI Forecast" (the app's own, simpler rule) | recalculated wording |

The first cycles of a new company code have no closed earlier forecasts, so they show the default width. The ranges become calibrated as months close. To get calibrated ranges from the first published cycle, run forecasts on a few earlier cut-off days first (a back-run). Use only what SAP knew on each of those days, so the errors are honest.

Forecasts can also borrow the errors of another forecast version for cells with too few own forecasts (`donor_mode` in `calibrate_total_band`, column `BAND_N_PAST_DONOR`). The app calls it with `donor_mode="none"`. Borrowing is only safe when both versions have the same error scale, so check that before you enable it.

## 3. In the app

| Field (`ARCF_FORECAST_LINES`) | Meaning |
|---|---|
| `BAND_K_SOURCE` | PRIOR, SHRUNK_*, EXACT, EOM_ROLLING or APP_RECALIBRATE |
| `BAND_K_FACTOR` | k used |
| `BAND_N_PAST_EXACT` | earlier forecasts of the same currency and horizon |
| `BAND_N_PAST_DONOR` | of which borrowed from another forecast version |

The columns are nullable and are added to existing HANA tables automatically (`ensure_table_specs`).

The monitoring API sends `band_k_source`, `band_n_past` and `band_n_donor` with every series point, horizon card and drill-down (`monitoring_service.band_info`). The UI turns them into one sentence (`ui/src/utils/bandCalibration.ts`):
- the tooltip of the cash chart, for example "P10-P90: 5.1M-7.8M; Calibrated on 9 earlier forecasts";
- the range card of the currency drill-down.

The legend does not call every range "calibrated".

**Known limitation.** The portfolio range adds up the per-currency P10 and P90 values (`monitoring_service.py`, portfolio series and horizon cards). That is wider than a calibrated range of the total, because currencies do not all miss in the same direction.

## 4. Files

| File | Role |
|---|---|
| `api/app/forecasting/uncertainty.py` | `calibrate_total_band`, `DEFAULT_PRIOR_K`, calibration methods and quantiles |
| `api/app/forecasting/calibration.py` | past forecasts and closed months (`build_past_frame`, `closed_months`), `calibrate_cycle` |
| `api/app/db/schema.py`, `repository.py`, `forecasting/engine.py`, `services/monitoring_service.py` | the four BAND_* columns end to end |
| `ui/src/utils/bandCalibration.ts`, `components/ForecastTrendChart.tsx`, `components/CurrencyDrilldownDialog.tsx`, `pages/bp/BpSubmissionPage.tsx` | wording |

## 5. How to test

```bash
PYTHONPATH=api python -m pytest tests/unit -q
```

```bash
npm --prefix ui test
```

In the app, open the cash chart of a currency and hover a forecast month: the tooltip names the calibration state.

## 6. Second range: invoice postings

The same two-step method also gives a range to the AI invoice postings (`INV_P10_DC` ... `INV_P90_DC`). It has its own k, learned against the invoices really posted, not the bank receipts. See [invoice-posting-uncertainty.md](invoice-posting-uncertainty.md).
