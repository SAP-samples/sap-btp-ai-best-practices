# UI presentation refresh

## What it is

A set of presentation changes to the React UI (`ui/`) that align it with SAP Fiori design
guidelines.
Nothing about what the app does changed: no API, model, database or permission change. Five
changes:

1. **AI marking**: every value produced by the forecasting model or the AI agent carries the SAP
   "ai" icon, and AI text ends with a short "can be incorrect" note.
2. **Data-source popovers**: an (i) button next to AI numbers explains where the number comes
   from, using only values the API already returns.
3. **Alerts table**: the Hedge Manager cash-risk alerts are one table instead of a grid of cards.
4. **Theme colours**: every colour points to an SAP theme variable, so the dark and
   high-contrast themes work.
5. **SAP page layouts**: all pages use the standard SAP DynamicPage (lists and overviews), and
   the currency review page uses the SAP ObjectPage (one object with sections).

## What it is for

- Users can tell at a glance which numbers are AI output and check where they come from.
- Pages look and behave the same: title bar with actions, collapsible KPI header, content.
- The app can be used in all four SAP themes (`sap_horizon`, `sap_horizon_dark`,
  `sap_horizon_hcb`, `sap_horizon_hcw`), which the theme switch in `AppUiContext` already
  offered but our hardcoded colours broke.
- Less custom layout code to maintain (hand-built sticky headers, scroll tracking, fixed footers).

## Inputs and outputs

No new inputs. Everything shown comes from the existing API responses (`SubmissionData`,
`DrilldownData`, `MonitoringData`, `RiskAlert`, `CycleInfo` in `ui/src/types/workbench.ts`).
Output: the same pages with the new presentation.

## 1. AI marking

Rule for what gets the marker:

| Marked (AI output) | Not marked |
|---|---|
| AI forecast (cash receipts), P10-P90 range, P33, confidence tier | Bank actuals |
| AI invoice postings and their range | Business Partner values |
| AI baseline totals (KPI tiles) | Legacy baseline |
| AI series in charts | Deltas |
| AI guidance card, assistant answers | Accuracy measures such as WAPE (calculated from AI numbers, not produced by the AI) |

Component `ui/src/components/AiLabel.tsx`:

```tsx
<AiLabel>AI Forecast</AiLabel>                         // icon + label (inline)
<AiLabel variant="badge">AI Risk & Action Assistant</AiLabel> // filled pill
<AiDisclaimer />                                       // shared disclaimer sentence
<Legend formatter={aiLegendFormatter} />               // Recharts: marks series named "AI ..."
<KpiCard label="AI Baseline (6 Hedged FX)" ai ... />   // KPI tile with the marker
```

The disclaimer ("AI-generated content can be incorrect. Check it against what you know about
your customers and business.") closes the AI guidance card (review page and Hedge Manager
drill-down dialog). The assistant panel keeps its own footer ("AI can make mistakes. Verify
results.").

## 2. Data-source popovers

`ui/src/utils/dataSources.ts` holds pure functions that build the popover text; the component
`ui/src/components/DataSourceButton.tsx` renders it in a UI5 `ResponsivePopover`.

| Builder | Explains | Fields used |
|---|---|---|
| `forecastSource` | AI cash forecast = sum of its 4 sources, with shares | `components` (drill-down) or `ai_open_invoices`, `ai_open_orders`, `ai_sales_plan`, `ai_unlinked_cash` (line) |
| `rangeSource` | P10, P90, prudent P33 and how the range was calibrated | `p10_dc`, `p33_dc`, `p90_dc`, `band_k_source`, `band_n_past`, `band_n_donor` |
| `confidenceSource` | Tier and the reason stored with it | `confidence_tier`, `confidence_reason` |
| `postingsSource` | AI invoice postings | `ai_invoices_dc` |
| `aiTotalSource` | An AI EUR total as the sum of its currency lines | `ai_baseline_dc`, `ai_total_eur`, `is_hedged_fx` |
| `provenanceText` | Run id and cut-off date (last line of each popover) | `run_id`, `cutoff_date` |
| `COLUMN_SOURCES` | What each AI column of the submission table shows | static descriptions |

When a value is missing for a run, the text says so ("No P10–P90 range is stored for this
forecast in this run.") instead of estimating it. The confidence wording follows the rule in
`api/app/forecasting/uncertainty.py` (`derive_confidence`): mainly the range width (High up to
±20 %, Medium up to ±35 %), with an outdated sales plan or missing history as other causes.

Where the buttons are: the three tiles of `ForecastKpiRow` (review page, Hedge Manager
drill-down dialog), the "AI Baseline (6 Hedged FX)" KPI tile (BP Submission, HM Consolidation
detail) and the five AI column headers of `SubmissionLinesTable`.

```tsx
<DataSourceButton content={aiTotalSource(data.lines, true, data.run, data.origin_cycle)} />
```

## 3. Alerts table

`ui/src/components/RiskAlertsTable.tsx` replaces the card grid on HM Monitoring. Columns: Risk
Alert (title, scope, company code), Severity, Exposure (EUR, plus document currency for
single-currency alerts), Evidence, Recommended Next Step, Action. The Action button is the same
as on the old cards (Send Nudge, Inspect Detail, Explain <currency>, Recalibrate); the page
handles it in `handleAlertAction`.

Helpers in `ui/src/utils/alerts.ts`: `sortAlerts` (HIGH, MEDIUM, LOW, then largest EUR
exposure), `severityState` (HIGH red, MEDIUM orange, LOW blue), `alertScopeLabel` and
`hasDocumentCurrencyExposure` (portfolio codes such as `ALL_FX` read "All hedged currencies").

The BP Monitoring "Worth Attention" block keeps its cards (at most 4, information only).

## 4. Theme colours

The `:root` block at the top of `ui/src/style.css` defines the app colour names; each points
to an SAP theme variable:

```css
:root {
  --app-brand: var(--sapBrandColor);
  --app-text-muted: var(--sapContent_LabelColor);
  --app-surface: var(--sapGroup_ContentBackground);
  --app-border: var(--sapGroup_ContentBorderColor);
  --app-negative: var(--sapNegativeColor);
  --app-series-bp: var(--sapChart_OrderedColor_2);
  /* ... */
}
```

Every colour in CSS, inline styles, chart props and colour helpers (`negativeDeltaColor`,
`accuracyDotColor`, `priorityColor`) uses `var(--app-...)`. In the light theme most values are
the same as the old hex codes (they were already the Horizon colours); the BP chart series
changes from `#c96100` to the SAP chart amber.

Rule for new code: never write a hex colour; use an `--app-*` name, or add one that points to
an SAP variable.

## 5. SAP page layouts

### Shared page layout: `WorkbenchPage`

`ui/src/components/WorkbenchPage.tsx` wraps the SAP `DynamicPage`:

```tsx
<WorkbenchPage
  wide
  title={`Forecast Submission — ${data.company_code} (BG ${data.bg})`}
  subtitle={<>Cycle <strong>{data.origin_cycle}</strong> · ...</>}
  snappedSummary={<>v{data.version_no} · BP {fmtAmount(...)} · Delta {fmtSignedAmount(...)}</>}
  status={<ObjectStatus state={statusState(data.status)}>{statusLabel(data.status)}</ObjectStatus>}
  actions={isChangesRequested ? <Button ...>Start Revision v{n + 1}</Button> : undefined}
  kpis={<>{/* KpiCard elements */}</>}
>
  {/* page content */}
</WorkbenchPage>
```

| Prop | Where it shows |
|---|---|
| `title`, `subtitle`, `status` | title bar |
| `breadcrumbs` | above the title (Back buttons) |
| `actions` | right of the title bar: export, refresh, recalculate, start revision |
| `headerExtra` | collapsible header, above the KPIs: scope filters (currency, horizon, 6 Hedged FX / All incl. EUR) |
| `kpis` | collapsible header: KPI tiles |
| `snappedSummary` | one line under the title when the header is collapsed |
| `footer` | floating footer bar |
| `wide` | full-width content (pages with wide tables) |

Layout rule: actions in the title bar, scope filters in the header.

### Review page: ObjectPage

`ui/src/pages/bp/BpCurrencyReviewPage.tsx` uses `ObjectPage`, `ObjectPageTitle` and five
`ObjectPageSection`s; see [bp-currency-review-page.md](bp-currency-review-page.md).

### Shell support

The SAP layouts scroll by themselves. Routes that use them are flagged in
`ui/src/routes.tsx`:

```tsx
{ path: "/bp/submission", ..., floorplan: true, Component: BpSubmissionPage }
```

`App.tsx` then gives the content area the class `.content--floorplan` (`isFloorplanPath`),
which removes the shell padding and scrollbar. Loading and error messages of these pages use
`.floorplan-fallback` to keep their padding. All ten routes are flagged.

## Files

| File | Change |
|---|---|
| `ui/src/components/AiLabel.tsx` | new: AI marker, disclaimer, legend formatter |
| `ui/src/components/DataSourceButton.tsx` | new: (i) button and popover |
| `ui/src/components/RiskAlertsTable.tsx` | new: HM alerts table |
| `ui/src/components/WorkbenchPage.tsx` | new: shared DynamicPage layout |
| `ui/src/utils/dataSources.ts` | new: data-source text builders |
| `ui/src/utils/alerts.ts` | new: alert order, severity colour, scope label |
| `ui/src/components/KpiCard.tsx` | `ai` and `labelAction` props |
| `ui/src/components/DrilldownForecastBlocks.tsx` | AI markers and data-source buttons on `ForecastKpiRow` |
| `ui/src/components/SubmissionLinesTable.tsx` | AI markers and column explanations in the headers |
| `ui/src/routes.tsx`, `ui/src/App.tsx` | `floorplan` route flag and `.content--floorplan` |
| `ui/src/style.css` | `--app-*` colour variables; styles of the new components; removed `.page-header`, `.page-header-subtitle`, `.ai-badge`, `.content.flush-top` |
| `ui/src/pages/**` | every page on `WorkbenchPage`; review page on `ObjectPage` |
| `ui/tsconfig.json` | `allowImportingTsExtensions` so helpers that import other helpers run under the Node test runner |
| `ui/tests/data_sources.test.ts`, `ui/tests/alerts.test.ts` | new unit tests |

## How to test

```bash
cd ui
npm test          # typecheck + unit tests (61 tests)
npm run build     # production build
npm run dev       # with the FastAPI backend on :8000
```

In the browser:

1. **AI marking**: BP Forecast Submission shows the AI icon on "AI Baseline" and the AI
   columns only; the review page shows it on the AI tiles, Horizons and the breakdown; chart
   legends mark "AI Forecast".
2. **Data source**: click (i) next to "AI Forecast" on the review page: the four sources and
   their shares add up to the forecast; Escape closes the popover and focus returns to the
   button.
3. **Alerts table**: as Hedge Manager, HM Monitoring lists the alerts HIGH first; each Action
   button opens the same dialog or page as before.
4. **Themes**: switch to the dark or high-contrast theme (for example ask Joule to change the
   theme): cards, tables, charts and the currency list stay readable.
5. **Layouts**: scroll any page: the KPI header collapses and the title shows the one-line
   summary; the arrow under the title expands it again. On the review page the section links
   follow the scroll and the AI guidance jump links select a section.
