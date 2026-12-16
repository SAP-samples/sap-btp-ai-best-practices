# BP currency Review page

## What it is

A full-page review of one currency's forecast for the Business Partner (BP). It replaces the Explain pop-up (`CurrencyDrilldownDialog`) on the BP Submission page and brings the forecast explanation and the BP's decision onto the same page, following the UI mock-up.

- URL: `/bp/review/:currency` (for example `/bp/review/CHF`), role `business_partner`, hidden from the navigation menu.
- Opened from the BP Submission table: the Review button (drill-down icon) in the Actions column of each currency row.
- The Hedge Manager pages are unchanged: their Explain button still opens the Forecast Derivation dialog.

## What it is for

The BP reads why the AI predicted a value and, on the same page, accepts it or enters a different amount with a mandatory business reason, for both the cash receipts and the expected invoice postings. Before, the explanation was in a pop-up and the adjustment in a second dialog.

## Layout

The page uses the SAP **ObjectPage** (see [ui-presentation-refresh.md](ui-presentation-refresh.md)):

- **Title area** (`ObjectPageTitle`): back button to the Forecast Submission page, title "Forecast Review · <currency>" with the submission status (e.g. "Draft (Open)") on the same line, vertically centred on the heading, then company code and business group. The page has no collapsible header area, so the ObjectPage always shows the snapped title; both title states therefore get the same full-size row (`.review-title-row`).
- **Section links**: drawn by the ObjectPage, they stay at the top while scrolling and highlight the section in view. The jump links of the AI guidance card select a section through `selectedSectionId`.
- **Sections**, top to bottom:
  1. *Forecast Details*: AI cash receipts forecast for the target month with its P10 / P33 / P90 and confidence, the forecast of each horizon (cash receipts and invoice postings), and the uncertainty variance drivers.
  2. *AI Forecast*: the AI guidance card (LLM explanation, can be regenerated) and the split of the AI forecast into its 4 sources.
  3. *Business Partner Review*: one currency switch (document or reporting currency) for the whole section, then two blocks, each with its own Revert to AI:
     - **Cash Receipts**: amount input, live delta vs the AI baseline, warning when the amount is outside P10-P90, mandatory reason ("- min 5 characters" in the label), impact preview.
     - **Invoice Postings (open item exposure)**: third-party invoices the BP expects to post next month; they go to Treasury and never change the cash forecast. AI invoice postings forecast with its P10-P90 range and confidence, saved value and status, amount input, live delta vs the AI value, and a reason that is mandatory (at least 5 characters) only when the value differs from the AI value.

     Below them: the saved BP line (cash value, delta, forecast month, status, plus the saved invoice postings, their delta and status) and the immutable AI baseline breakdown. A reason that is too short marks its box and shows "At least 5 characters (n typed)".
  4. *Entity Sales Plan Context*: the demand plan per sales organisation and billing month.
  5. *Open Invoices — Top Accounts*: the customer accounts with the largest open invoices in this currency.
- **Floating footer bar** (SAP `Bar`, design `FloatingFooter`): on the left, in this order, the error of the last save, the reason Save is disabled (e.g. "Cash receipts: the business reason needs at least 5 characters (4 typed)."), the result of the last save or revert, otherwise "Save your review before submitting the forecast."; on the right Cancel (back to the submission page) and Save. Save sends only the blocks that changed (amount or reason differs from what is saved) and is disabled when nothing changed, a changed block is incomplete, or the submission is no longer a draft.
- **Revert to AI** (one per block): shown when the block has a saved edit or unsaved typing. With a saved edit it resets the value through the API (audit-logged); without one it only discards what was typed, with no API call.
- The AI tiles (forecast, P10-P90 range, confidence) carry the AI icon and an (i) button that opens a "Data source" popover; the AI guidance card ends with the AI disclaimer.

## Inputs and outputs

Inputs (no new API; the same calls the dialogs used):

| Call | Used for |
|---|---|
| `api.getDrilldown(cycle, currency)` | sections 1, 2, 4, 5 |
| `api.getSubmission(cycle)` | the submission line of the currency (section 3, status) |
| `api.getDrilldownAiGuidance(cycle, currency, {entry_source: "bp_submission_review"})` | the AI guidance card |

Outputs:

| Action | Call | Effect |
|---|---|---|
| Save (cash receipts changed) | `api.editSubmissionLine(submission_id, currency, amount_dc, reason)` | stores the BP cash value and reason; the AI baseline stays unchanged |
| Save (invoice postings changed) | `api.editSubmissionInvoices(submission_id, currency, amount_dc, reason)` | stores the BP expected invoice postings and reason; the cash forecast and the AI invoice value stay unchanged |
| Revert to AI, cash block, saved edit | `api.resetSubmissionLine(submission_id, currency)` | sets the BP cash value back to the AI value |
| Revert to AI, invoice block, saved edit | `api.resetSubmissionInvoices(submission_id, currency)` | sets the expected invoice postings back to the AI value |

When both blocks changed, cash is saved first; if the invoice postings call then fails, the footer says the cash part was saved and keeps the typed invoice values. The rules match the API: a cash edit always needs a reason of 5+ characters (`EditLineRequest`), an invoice postings edit only when it differs from the AI value (`repository.update_submission_invoices`).

Saving a review does not submit the forecast; the BP still submits from the Forecast Submission page.

## Files

| File | Role |
|---|---|
| `ui/src/pages/bp/BpCurrencyReviewPage.tsx` | the page: state of both blocks, Save, Revert, footer |
| `ui/src/components/InvoicePostingsReviewBlock.tsx` | the Invoice Postings block of the Business Partner Review section |
| `ui/src/utils/reviewForm.ts` | form rules: what changed, what is missing, why Save is disabled |
| `ui/tests/review_form.test.ts` | tests of the form rules |
| `ui/src/routes.tsx` | route `/bp/review/:currency`, flagged `floorplan: true` (the ObjectPage scrolls by itself) |
| `ui/src/components/SubmissionLinesTable.tsx` | `explainMode="review"` gives the Review icon, tooltip and legend text |
| `ui/src/pages/bp/BpSubmissionPage.tsx` | navigates to the page from the table |
| `ui/src/style.css` | `.content--floorplan` gives the ObjectPage the full content area without shell padding or scrollbar |
| `ui/src/components/DrilldownForecastBlocks.tsx` | `ForecastKpiRow` with AI markers and data-source buttons |
| `ui/src/utils/format.ts` | `negativeDeltaColor` colours negative deltas red |

## Key code

Opening the page from the BP Submission table:

```tsx
<SubmissionLinesTable
  lines={visibleLines}
  isEditable={isEditable}
  onExplain={(ccy) => navigate(`/bp/review/${encodeURIComponent(ccy)}`)}
  explainMode="review"
  onAdjust={openAdjust}
  onEditInvoices={openInvoiceEdit}
/>
```

Save state of the two blocks (`utils/reviewForm.ts`):

```tsx
const cash = cashBlockState(editLine, { amountDc: editAmountDc, reason: editReason });
const invoices = invoicesBlockState(editLine, { amountDc: invAmountDc, reason: invReason });
const save = saveState(isEditable, cash, invoices); // { canSave, blocker }
```

Live delta, red when below the AI value as printed in the displayed currency:

```tsx
color: negativeDeltaColor(toDisp(liveDeltaDc))
```

## How to test

1. Sign in as a BP (or use the local dev user with the `business_partner` role) and open Forecast Submission.
2. Click the Review icon of a currency row: the Review page of that currency opens.
3. Scroll: the title shrinks, the section links stay at the top and the highlighted link follows the scroll. Click a section link: the page scrolls to it. Click a jump link in the AI guidance card ("View Top Accounts", "View Sales Plan"): that section is selected.
4. Click the (i) button of the AI Forecast tile: the popover lists the four sources and their shares.
5. Enter an amount below the AI value: the live delta turns red; outside P10-P90 a warning appears.
6. Type a reason of 4 characters: Save stays disabled and the footer says the reason needs at least 5 characters. Type a fifth character: Save is enabled. Click Revert to AI in the Cash Receipts block before saving: the typed values are discarded (no API call).
7. In the Invoice Postings block, enter a value different from the AI value: the reason becomes mandatory; enter the AI value again: the reason becomes optional. Switch to the reporting currency: both blocks convert.
8. Change one or both blocks and click Save: the footer names what was saved and the saved line shows "Edited". Click Revert to AI in a block: that value goes back to the AI value.
9. Run the form-rule tests: `npm --prefix ui test`.
10. Click Cancel or the back button: the Forecast Submission page opens and shows the saved value.
11. As Hedge Manager, the Explain button in the entity detail still opens the Forecast Derivation dialog.
