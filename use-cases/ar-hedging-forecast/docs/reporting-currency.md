# Reporting currency: the "Show in EUR" switches

## 1. What this feature is for

The forecast is made and stored in document currency (for example CHF, GBP, USD). Treasury thinks in EUR. Before this feature, the screens showed EUR only in a few places: the grid totals, the "6 Hedged FX Total" and the portfolio charts.

Two places now have a switch that shows the amounts in the reporting currency:

1. **The BP edit dialogs** (Adjust Forecast, Expected Invoice Postings). The switch converts the AI baseline, the 4-source breakdown, the P10-P90 range, the amount box and the live delta. The BP can also **type** the amount in EUR.
2. **The Receipt Tracking card** on the BP monitoring, HM monitoring and Auditor oversight screens. It redraws the selected currency's trend chart and effectiveness charts in EUR.

The same change adds two things to the edit dialogs:
- The amount box is now in currency format: "3,600,000" instead of "3600000".
- The live delta is **red** when the BP value is below the AI value, for example "-CHF 400,000 (-10.0%)". The same red (`NEGATIVE_DELTA_COLOR`, `#aa0808`, from `negativeDeltaColor` in `ui/src/utils/format.ts`) marks every negative delta vs AI in the app: the KPI cards ("Delta vs AI", "Net delta", "BP Δ"), the "Delta vs AI" / "Delta (DC)" table cells (red when negative; a positive delta stays orange inside the AI P10-P90 range and red outside it), the EUR and entity net-delta columns, the Excel import preview, the HM currency list and the auditor override "Δ". Forecast-error and bias percentages are not deltas vs AI and keep their colours.

## 2. The setting

| Variable | Where | Default | Meaning |
|---|---|---|---|
| `REPORTING_CURRENCY` | `api/.env`, `api/.env.example`, `manifest.yaml`, `manifest-public.yaml` (`((reporting_currency))`), passed by `deploy.sh` | `EUR` | 3-letter ISO code of the switch currency |

The API sends it to the screens in `GET /api/me` (`reporting_currency`). It also sets the order of the currencies on screen: the reporting currency is listed last.

## 3. Which exchange rate is used

The rule is the same everywhere: **the rate stored on the forecast line**.

- That rate is `ARCF_FORECAST_LINES.FX_RATE_TO_EUR`: the rate of the cycle month, read from `ARCF_FX_RATE_MONTHLY`.
- `ARCF_FX_RATE_MONTHLY` is resolved from the SAP rate tables TCURR, TCURF and TCURV (see [fx-rates.md](fx-rates.md)).

Example:
- The 2026-10 cycle forecasts November 2026.
- Its CHF line stores the October 2026 rate, e.g. 1 CHF = 1.07 EUR.
- A CHF forecast of 4,000,000 is therefore shown as €4,280,000 (4,000,000 × 1.07).

Why this rate:
- It is the rate every stored EUR figure already uses: grid totals, "6 Hedged FX Total" and portfolio charts.
- So the EUR view of one currency adds up exactly to the EUR totals on the other screens.

In the charts, every month uses the rate of **its own** forecast cycle.
- The point for September 2026 (cycle 2026-08) uses the August 2026 rate.
- The point for October 2026 uses the September 2026 rate.
- The actual bank receipts of a month use the same rate as the forecast of that month. So a forecast ÷ actual ratio (effectiveness chart, 80-120 % band) is the same in both currencies.

The rule as code (`api/app/fx/reporting.py`, `ReportingRates.rate`):

| Case | Rate |
|---|---|
| Line currency = reporting currency | 1.0 |
| Reporting currency = local currency of the company code (the normal case, EUR) | `FX_RATE_TO_EUR` of the line |
| Reporting currency is another currency | Cross rate for the cycle month: `FX_RATE_TO_EUR / local-per-reporting` (from `FxRateBook`) |
| No rate | `None`: the switch is disabled with a tooltip. There is never a default rate of 1.0. |

## 4. Typing in EUR (edit dialogs)

- The dialog keeps the amount in document currency. This is the value the API stores (`ARCF_SUBMISSION_LINES.BP_VALUE_DC` or `BP_INVOICES_DC`).
- With the switch on, the box shows document amount × rate. A typed EUR amount is divided by the rate, and the result is rounded to cents on save.
- Only typing changes the value. Switching back and forth never changes the stored amount by rounding.
- The percentage, the outside-P10-P90 check and the "reason required" check use the document-currency values. They are the same in both views.
- Negative amounts stay blocked, in the UI (red box, "Enter an amount of 0 or more.") and in the API (`ge=0`).

## 5. Inputs and outputs

| Endpoint | New fields |
|---|---|
| `GET /api/me` | `reporting_currency` |
| `GET /api/cycles/{cycle}/submission` (and every submission response) | `lines[].fx_rate_to_reporting`, `reporting_currency` |
| `GET /api/cycles/{cycle}/monitoring` | `currencies[].fx_rate_to_reporting`, `currencies[].series[].fx_rate_to_reporting`, `currencies[].invoice_series[].fx_rate_to_reporting`, `reporting_currency` |
| `GET /api/cycles/{cycle}/lines/{ccy}/drilldown` | `fx_rate_to_reporting`, `reporting_currency` |
| `GET /api/audit/accuracy` | `monthly_series[].fx_rate_to_reporting` (single currency only), `reporting_currency` |

Nothing new is stored: the conversion happens on screen.

## 6. Files

| File | Role |
|---|---|
| `api/app/fx/reporting.py` | `reporting_currency()`, `ReportingRates` |
| `api/app/services/submission_service.py`, `monitoring_service.py`, `invoice_view.py`, `audit_service.py` | Add the rate to the payloads |
| `api/app/routers/user_session.py` | `reporting_currency` in `/api/me` |
| `ui/src/utils/reportingCurrency.ts` | `convertAmount`, `convertSeries`, `seriesHasReportingRates` (no React, testable) |
| `ui/src/state/useReportingCurrency.ts` | Reporting currency of the session |
| `ui/src/state/useChartReportingCurrency.ts` | Switch state and conversion of one chart card |
| `ui/src/components/ReportingCurrencySwitch.tsx` | The labelled UI5 switch |
| `ui/src/components/CurrencyAmountInput.tsx` | Currency-formatted amount box (document or reporting currency) |
| `ui/src/utils/format.ts` | `formatAmountInput`, `parseAmountInput` |
| `ui/src/pages/bp/BpSubmissionPage.tsx` | Edit dialogs: switch, amount box, red delta |
| `ui/src/pages/bp/BpMonitoringPage.tsx`, `ui/src/pages/hm/HmMonitoringPage.tsx`, `ui/src/pages/auditor/AuditorOversightPage.tsx` | Chart switch |

Key snippet, the conversion of a chart series (`ui/src/utils/reportingCurrency.ts`):

```ts
return points.map((p) => {
  const rate = p.fx_rate_to_reporting;
  if (typeof rate !== "number" || !(rate > 0)) return p;
  return { ...p, actual: convertAmount(p.actual, rate), ai_forecast: convertAmount(p.ai_forecast, rate), /* ... */ };
});
```

## 7. How to test

```bash
PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_reporting_currency.py tests/unit/test_customer_names.py -q
```

```bash
cd ui && npm test
```

By hand:
1. Open the BP submission page and adjust a CHF line.
   - Type `3600000`. The box shows "3,600,000" after focus out, and the delta is red.
   - Turn on "Show in EUR". The baseline total must equal the "€..." value under the CHF line in the grid.
   - Type an EUR value and save. The grid shows the matching CHF value.
2. Open the BP monitoring page and select DKK in Receipt Tracking.
   - Turn on "Show in EUR". The axis switches to €, the shape stays the same, and the effectiveness percentages do not change.
3. Do the same on the HM monitoring page and on the Auditor oversight page (currency filter = one currency).
