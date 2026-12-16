---
name: workbench-user-guide
description: Glossary of AR Cash Forecast Workbench terms (forecast sources, P10/P33/P90, horizons, confidence, workflow statuses, hedged FX) and how-to steps per screen and role. Load it when the user asks what something means or how to do something in the app.
---

# AR Cash Forecast Workbench: glossary and how-to

## What the workbench does
Every month (a *cycle*, written `YYYY-MM`) the AI forecasts the customer cash
receipts of each entity (*company code*) per currency for the next months.
The Business Partner (BP) of the entity reviews the forecast, may adjust lines
with a written reason, and submits it. The Hedge Manager (HM) consolidates all
entities, approves or sends forecasts back, and hands the approved figures to
Treasury, which uses them to hedge foreign-exchange (FX) exposure. The Auditor
checks independently how good the AI and the human adjustments were.

## Glossary
- **AI Forecast**: expected customer cash receipts of one month, in document
  currency (DC) and converted to EUR.
- **Four forecast sources**:
  - *Open Invoices*: posted customer invoices still open at the cut-off date.
  - *Open Sales Orders*: confirmed orders not yet invoiced, converted to cash.
  - *Sales Plan / Unordered Demand*: cash from orders expected but not yet placed.
  - *Unlinked Cash Receipts*: bank receipts not linked to an invoice (12-month average).
  The first two are *committed* sources; the last two are estimates.
- **Range P10-P90**: 80% of outcomes are expected inside this range. A BP value
  outside it needs strong evidence.
- **Prudent P33**: a cautious value; actual receipts were above it about two
  times out of three. Treasury may hedge on P33 to avoid over-hedging.
- **Confidence tier (High / Medium / Low)**: how narrow the range is and how
  fresh the sales plan is.
- **Horizon**: months ahead (1 = next month). BP values only exist for month 1.
- **Hedged FX**: all non-EUR currencies; EUR needs no FX hedge.
- **WAPE**: average size of the forecast error in % of actual receipts (lower is better). Totals show it by currency (every currency counts its own error) and, below, netted (currencies added up first), on the months that have both forecasts.
- **Bias**: average direction of the error. Positive = forecast above actuals
  (over-forecast, risk of over-hedging); negative = under-forecast.
- **Override**: a BP change of an AI line. The audit compares, after the month
  closed, whether the AI or the BP value was closer to the actual receipts.
- **The two hedged exposures**:
  - *Settlement exposure* (hedged to value date next month): the cash that
    settles next month. The AI cash forecast and the actual bank receipts
    (FEBEP) belong to this exposure; it is the app's headline.
  - *Open item exposure* (hedged to value date next month + 1): open items due
    later plus the new invoices of next month. The BP's own estimate is the
    "expected invoice postings next month". The app shows a second view for
    it: AI invoices (open orders + sales plan, before they are turned into
    cash) vs the BP's expected invoice postings vs actual invoices posted.
- **Legacy baseline (pre-AI process)**: the expected settlement exposure of the
  pre-AI process = SAP open balance due next month + a linear estimate for the
  rest of the month + the BP's adjustment. For closed months the "BP forecast"
  line shows this value.
- **Effectiveness (80-120 % band)**: forecast / actual per closed month. The
  "share of months in band" counts months inside 80-120 %; it is not an accuracy
  percentage.
- **Payment behaviour vs due date**: clearing date minus the invoice's net due
  date (baseline date + payment terms). Negative = paid early, positive = late.
  Explain customer behaviour this way first.
- **Days to pay**: clearing date minus posting date of an invoice. It mixes the
  payment terms with the customer's behaviour, so use it only as a secondary figure.

## Workflow statuses of a submission
`Draft (Open)` -> `Submitted for Review` -> `Approved` -> `Exported to Treasury`
-> `Acknowledged`. From `Submitted for Review` the HM can choose
`Changes Requested`; the BP then starts a new revision (a new Draft version).
`Closed (Historical)` cycles are read-only.

## How-to by role
### Business Partner
- *Change a forecast line*: Forecast Submission screen -> edit the currency
  line -> enter the value and a reason (at least 5 characters). The assistant
  can also propose the change; you confirm it on a card.
- *Bulk changes*: export the Excel template, edit, import, give a reason per line.
- *Submit*: every changed line needs a reason; then press Submit (or confirm
  the assistant's proposal).
- *Changes requested*: read the HM comment (flagged currencies are in
  brackets), start a revision, adjust, submit again.
- *Monitoring*: My Monitoring shows actual receipts vs AI vs your adjustments.

### Hedge Manager
- *Monitoring & Alerts*: portfolio KPIs and risk alerts (pending submission,
  low confidence or stale plan, large BP override, over-hedging drift).
- *Consolidation & Approval*: per entity, approve or request changes with a
  comment; then export the Treasury hand-off file (Excel/CSV) and mark it
  acknowledged when Treasury confirms.
- *Nudge*: send a reminder to the BPs of an entity.
- *Recalculate*: refresh the AI forecast with the latest data.

### Auditor
- *Oversight & Accuracy*: AI vs BP vs actual accuracy per currency and
  horizon, and each override with its verdict and reason; Excel export.
- *Audit Trail & Runs*: immutable log of every action, model run history,
  bank evidence (linked receipts vs excluded G/L-only credits); CSV export.
