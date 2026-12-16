# Invoice postings: P10-P90 range and uncertainty drivers

## What it is and why

Treasury hedges two numbers per currency for the next month:

- the **cash receipts** (the value date: when the money reaches the bank);
- the **invoice postings** (the amount: how much is invoiced in the month).

The cash forecast has a P10-P90 range and a split of its uncertainty by source. Treasury needs the same view for the invoice postings forecast (`AI_INVOICES_DC`), because it is one of their KPIs.

Every forecast line therefore also has:

- a calibrated **P10-P90 range** of the AI invoice postings, with a prudent P33 and a confidence tier;
- the **variance drivers** of the invoice postings: which source explains how much of the uncertainty.

## Where the user sees it

| Screen | What is shown |
|---|---|
| BP submission table | New column "AI Invoice Range (P10–P90)" after "AI Invoice Postings (DC)". The AI invoice value is bold with its EUR value underneath. The BP invoice value turns red when it falls outside the AI range. |
| "Expected Invoice Postings" edit dialog | "AI P10–P90 range" under the AI value, in the active currency (document or reporting). |
| Forecast Derivation dialog (button "Explain", also on the HM pages) | Header: two KPI rows, "Cash receipts" and "Invoice postings". Each row has the AI forecast with its EUR value, the P10–P90 range with P33 and a calibration note, and the confidence. |
| Same dialog, tab "Horizons & Uncertainty Drivers" | Every month card shows cash and invoices, each with a range and confidence. Two tables side by side show the variance drivers of cash receipts and of invoice postings. |
| Joule (`get_currency_drilldown`) | The same invoice fields, so the agent can explain the invoice range. |

Runs made before this feature have no invoice range. The screens then show "—" and a plain message. No range is estimated in the screen.

## How it is calculated

### Step 1: deviation before calibration (`INV_IND_SD_DC`)

The invoice postings of a month are layer B (open sales orders that will be invoiced) plus layer C (new invoices from the sales plan, or from the recent average when there is no plan). The cash uncertainty already uses the volume uncertainty of these layers, multiplied by the payment share of each month. For invoices the same blocks are used **without the payment share**: a block counts fully in its issue month and nothing in the other months.

| Source (driver) | Block | Computed by |
|---|---|---|
| Open Sales Orders Volume | one per original layer B line and issue month; the pooled payers of one line move together (added up) | `volume_uncertainty.build_layer_b_line_sd` (RPT-1 LOW/HIGH of layer B) |
| Sales Plan Billing | one per sales organisation and issue month whose plan is active, split over its currencies by amount | `volume_uncertainty.plan_billing_uncertainty_by_org` |
| Recent-Average New Invoices | one per organisation, currency and issue month without a plan (or the rest of the cut-off month) | `volume_uncertainty.c0_uncertainty_by_org` |

Blocks are combined in quadrature (square root of the sum of squares). The rules of the cash propagation are kept, so nothing is counted twice: when a plan is active, the part of layer B that belongs to it is left out of the order block.

Example: EUR in November has two order lines with deviations 40k and 30k, and a plan block of 90k.
`INV_IND_SD = sqrt(40² + 30² + 90²) = 103k`. The variance shares are orders 24 % (1,600 + 900 of 10,600 in thousands²) and plan 76 %.

### Step 2: calibration on past errors

Like the cash range (see `band-calibration-backfill.md`), the deviation is scaled by a factor k learned on past forecasts whose month is closed:

- forecast = past `AI_INVOICES_DC`, actual = invoices really posted in the month (`ARCF_DP_INVOICE`, third-party RV roots, no reversals: the same figure as `ACTUAL_INVOICES_DC`);
- method `rms_student_t`, shrinkage FAMILY → horizon → currency → exact, prior k = 1.25 when there is no past;
- P10/P90 = forecast ∓ t₀.₉₀ · k · sd, P33 = forecast − t₂/₃ · k · sd.

Invoices have their **own k**, separate from cash: an error in payment timing says nothing about an error in the invoiced amount. The confidence tier uses the same thresholds as cash (half-width ≤ 20 % High, ≤ 35 % Medium, otherwise Low).

## Inputs and outputs

- Inputs: the tables of the cycle (layer B predictions, layer C rows, sales plan statistics, recent averages), the stored past lines with `INV_IND_SD_DC`, and the posted invoices.
- Output columns in `ARCF_FORECAST_LINES` (nullable, added automatically by `ensure_schema`):

| Column | Meaning |
|---|---|
| `INV_IND_SD_DC` | deviation before calibration |
| `INV_P10_DC`, `INV_P33_DC`, `INV_P90_DC`, `INV_HALF_WIDTH_80_DC` | calibrated range |
| `INV_CONFIDENCE_TIER`, `INV_CONFIDENCE_REASON` | High / Medium / Low and why |
| `INV_BAND_K_SOURCE`, `INV_BAND_K_FACTOR`, `INV_BAND_N_PAST_OBS` | calibration state (PRIOR, SHRUNK_*, EXACT) |
| `INV_SHARE_VAR_B`, `INV_SHARE_VAR_PLAN`, `INV_SHARE_VAR_C0` | variance shares, sum 1 |

- API: `GET /api/cycles/{cycle}/submission` adds per line `inv_p10_dc`, `inv_p33_dc`, `inv_p90_dc`, `inv_confidence_tier`, `inv_confidence_reason`, `invoices_outside_p10_p90`. `GET /api/cycles/{cycle}/lines/{currency}/drilldown` adds `ai_invoices_dc`, `ai_invoices_eur`, `inv_p10/p33/p90_dc`, `inv_confidence_tier/reason`, `inv_band_k_source`, `inv_band_n_past` and `invoice_variance_drivers`. Its `horizons` carry all `inv_*` columns.

## Key code

```python
# api/app/forecasting/cycle.py: one set of volume blocks, two propagations
volume = dict(b_line_sd=b_line_sd, c_rows=layer_c.c_rows, b_org=layer_c.b_org, c0_sd=c0_sd, plan_sd=plan_sd, currencies=currencies)
f_sd = propagate_f_uncertainty(cohorts, curve, cut_cycle=origin_cycle, target_months=targets, **volume)
inv_sd = propagate_invoice_uncertainty(cut_cycle=origin_cycle, target_months=targets, **volume)
```

```python
# api/app/forecasting/invoice_uncertainty.py: an invoice counts fully in its issue month
def of_block(self, block, ccy, issue, target):
    return (1.0, 0.0) if target == issue else (0.0, 0.0)
```

## Files

- `api/app/forecasting/invoice_uncertainty.py`: deviation of the invoice postings per month and currency, split by source
- `api/app/forecasting/invoice_bands.py`: past invoice forecasts, calibration, `INV_*` line fields
- `api/app/forecasting/cycle.py`, `engine.py`, `recalibrate.py`: computed and written with every run and recalibration
- `api/app/forecasting/calibration.py` (`build_invoice_past_frame`), `uncertainty.py` (`compute_invoice_variance_shares`, `derive_invoice_confidence`)
- `api/app/db/schema.py`, `api/app/db/repository.py`: columns and insert
- `api/app/services/submission_service.py`, `api/app/services/monitoring_service.py`, `api/app/agent/tools/forecast_tools.py`: API and Joule fields
- `ui/src/components/DrilldownForecastBlocks.tsx`, `ui/src/components/CurrencyDrilldownDialog.tsx`, `ui/src/pages/bp/BpSubmissionPage.tsx`, `ui/src/types/workbench.ts`, `ui/src/style.css`: screens
- `api/scripts/backfill_invoice_bands.py`: fills the `INV_*` columns of the stored runs (below)
- `tests/unit/test_invoice_uncertainty.py`: quadrature, payers moving together, issue month only, no double count with plans, plan split over currencies, past frame, empty band

## Filling the stored runs

Stored runs have no invoice deviation, so the first new run would only get the default width. `api/scripts/backfill_invoice_bands.py` replays each stored cycle with the RPT answers of `ARCF_RPT_CACHE` (offline: no AI Core call). It keeps only cycles whose replay equals the stored cash, cash deviation and invoices to the cent, calibrates the invoice range cycle by cycle (out of sample) and reports the coverage. It writes only with `--apply`, and then only the `INV_*` columns of the existing lines.

```bash
PYTHONPATH=api .venv/bin/python api/scripts/backfill_invoice_bands.py --company-code <CODE>
PYTHONPATH=api .venv/bin/python api/scripts/backfill_invoice_bands.py --company-code <CODE> --apply
```

The script prints, per number of months ahead, how many of the invoices really posted fell inside the invoice P10-P90 range (out of sample). The target of a P10-P90 range is 80 %. Currencies without a sales plan get wide ranges because their new invoices come from the recent average, which is the least accurate source.

## How to test

```bash
PYTHONPATH=api .venv/bin/python -m pytest tests/unit -q
npm --prefix ui test
```

In the app: log in as BP, open the submission. Check the "AI Invoice Range (P10–P90)" column, then click "Explain" on a currency: the header shows two rows, and the horizon tab shows both forecasts and both driver tables.
