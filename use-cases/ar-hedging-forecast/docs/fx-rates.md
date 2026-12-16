# FX rates: where SAP keeps them and how the app reads them

## 1. What this feature is for

The app converts document-currency amounts (for example GBP, CHF, DKK, NOK, SEK, USD) into the local currency of the company code (EUR in the sample data). The converted amounts are used:
- for the EUR totals of the forecast,
- for the BP comparison,
- for the effectiveness chart.

The rates come from SAP, not from a manually maintained spreadsheet:
1. The rate tables (TCURV, TCURF, TCURR) and the document headers (BKPF) are extracted.
2. A loader writes them to HANA.
3. A resolver builds one rate per currency and month (`ARCF_FX_RATE_MONTHLY`). It follows the same rule SAP uses when it posts a document.

## 2. The SAP rule: alternative exchange rate type

The table TCURF holds the translation ratios per rate type and currency pair. It has a field `ABWCT`, the "alternative exchange rate type".

When a document is translated with rate type `M` and the TCURF entry of `M` for that pair has `ABWCT` filled, SAP does three things:
1. It reads the rate from TCURR under the alternative type, not under `M`.
2. It still writes `BKPF.KURST = 'M'` on the document.
3. It stores the rate it applied in `BKPF.KURSF`.

So the documents can say `M` while the rates live under another rate type, for example a monthly corporate rate. An extract that filters TCURR on `KURST = 'M'` then returns no rates for those currencies. The extract must therefore read the alternative types from `TCURF.ABWCT` and include them. It must not hard-code a rate type name.

### What `KURSF` means

`KURSF < 0` is an indirect quotation. For example, GBP `KURSF = -0.86` means 1 EUR = 0.86 GBP, so EUR per GBP = 1 / 0.86. You can check this against the ratio DMBTR / WRBTR of the same documents: the median ratio matches 1 / |KURSF|.

## 3. The resolution rule

The same rule is implemented in `bdc_etl_reference/fx_resolver.py`. For currency X, local currency L and a day d:

1. Take the TCURF entry of the base type for (X, L) with the latest valid-from on or before d.
2. If its `ABWCT` is filled, and `ABWGA` is empty or on or before d, switch to that rate type.
3. Take the ratios (FFACT, TFACT) from TCURF of the effective type, for the pair that step 4 names. If it has none, take them from the base type. If neither has them, use 1 : 1.
4. Take the TCURR row of the effective type for (X, L) with the latest valid-from on or before d.
   - If `UKURS > 0` (direct quotation, priced in L): use the ratios of the pair (X, L) from step 3. L per X = UKURS x TFACT / FFACT.
   - If `UKURS < 0` (indirect quotation, priced in X: the same number as a direct quotation of the reverse pair): use the ratios of the reverse pair (L, X), FFACT counted in L and TFACT in X. L per X = FFACT / (|UKURS| x TFACT).
5. If there is no row and `TCURV.XINVR = 'X'` for the effective type, use the inverse pair (L, X) and invert the result.
6. Monthly rate = the rate in force on most days of the month (ties: the later rate).

Step 4 matters when the two directions of a pair have different ratios. For example, (X, EUR) can be 100 : 1 while (EUR, X) is 1 : 1. Applying the ratio of the pair itself to an indirect quotation then gives one hundredth of the real rate. The reverse-pair rule gives the rate that matches `BKPF.KURSF`.

## 4. In the app

### Files

| File | Role |
|---|---|
| `bdc_etl_reference/fx_rates.py` | Columns and preparation of the raw extracts (`EFFECTIVE_DATE` derived from `GDATU`), and writing of `ARCF_FX_RATE_MONTHLY` |
| `bdc_etl_reference/fx_resolver.py` | The rule of section 3 (`resolve_rate`, `monthly_rates`) and the document-rate helpers (`document_rate_to_local`, `monthly_document_rates`). Pure pandas, no database |
| `bdc_etl_reference/fx_loader.py` | CLI and ETL step `fx`: loads an extract folder, builds both sources, prints coverage and the reconciliation |
| `api/app/fx/store.py` | `FxRateBook`, the object the forecast code asks for a rate (reads `ARCF_FX_RATE_MONTHLY`) |
| `api/app/fx/reporting.py` | Conversion for the "Show in EUR" switches (see [reporting-currency.md](reporting-currency.md)) |
| `api/app/db/schema.py` | Application table `ARCF_FX_RATE_MONTHLY` (one row per company code, currency, month and source) |
| `tests/unit/test_fx_resolver.py` | Unit tests on synthetic rows: redirect, ratios, inversion, ABWGA, monthly choice, rate book |

### Two sources in `ARCF_FX_RATE_MONTHLY`

| SOURCE | Built from |
|---|---|
| `SAP_RATE_TABLE` | TCURF/TCURR/TCURV with the rule of section 3 |
| `DOCUMENT_RATE` | Most frequent `BKPF.KURSF` per month on documents of type RV |

`FxRateBook.rate(ccy, month)` returns:
- the `SAP_RATE_TABLE` row when it exists, otherwise the `DOCUMENT_RATE` row;
- for a month with no row, the latest earlier month (at most 3 months back), with a warning in the log;
- beyond that, `FxRateMissing`. There is no default rate of 1.0.

When the rate tables are loaded, the reconciliation of the loader compares the resolved rate with the document rate of each month. A difference above 0.01 % or a month without a rate should be investigated before the rates are used.

### Who uses it

- `api/app/forecasting/engine.py`: both recalibration and the full recalculation take the rate of the cycle month from the book.
- `api/app/fx/reporting.py`: the "Show in EUR" switches of the screens (edit dialogs, Receipt Tracking charts) use the rate stored on each forecast line. When `REPORTING_CURRENCY` is not the local currency, they use a cross rate from the book.
- `api/scripts/seed_hana.py`: loads the synthetic sample rates (`api/sample_data/fx_rate_monthly.csv.gz`) together with the demo data.

### How to run and test

```bash
# Load the rate tables and the document rates of one company code
PYTHONPATH=. python3 bdc_etl_reference/fx_loader.py --company-code <CC> --data-dir /path/to/actuals --replace
```

```bash
# Or as one step of the full ETL
PYTHONPATH=. python3 bdc_etl_reference/build_data_products.py --company-code <CC> --extract-dir /path/to/actuals --steps fx --replace
```

```bash
# Unit tests
PYTHONPATH=api:. python -m pytest tests/unit/test_fx_resolver.py -q
```

The forecast needs the rates first, so load them before you run a cycle. The offline unit tests write test-only rates (`tests/unit/fx_test_rates.py`, METHOD = `TEST_FIXTURE`) because SQLite has no SAP tables.
