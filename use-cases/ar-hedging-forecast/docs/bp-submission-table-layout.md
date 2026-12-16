# BP Submission table layout

## What it is

The BP Submission page (`/bp/submission`) and the Hedge Manager entity detail (`/hm/consolidation/:companyCode`, "Currency-Level Comparison (AI vs BP)") show one row per currency with the two hedged exposures side by side. Both use the same component, `SubmissionLinesTable`:

- **Settlement exposure**: the AI forecast of cash receipts next month, its P10–P90 range, and the BP's value.
- **Open item exposure**: the AI expected invoice postings next month, its range, and the BP's value.

The table had 17 columns and the page was capped at 1480 px wide. On ultra-wide screens this left empty bands on both sides while the table still needed horizontal scrolling. On laptop screens the scrollbar was a macOS overlay scrollbar, invisible until the user scrolled.

This feature changes four things:

1. **Full page width** on the BP Submission page and on the Hedge Manager consolidation page (overview and entity detail). Other pages keep the centred 1480 px layout.
2. **Compact column layout** (15 columns) so the whole table fits on one screen. It is always used; there is no toggle.
3. **Always-visible horizontal scrollbar** as last fallback when the screen is still too narrow.
4. **One shared table for both roles.** The Hedge Manager sees the same compact table, read-only.

## Inputs and outputs

- Input: the `SubmissionLine` rows of `GET /api/bp/submission` (no API change).
- Output: the same data and actions as before. Adjust and Edit open the same dialogs. On the BP page the first action button (Review) opens the full-page currency Review (`/bp/review/:currency`, see `docs/bp-currency-review-page.md`); on the Hedge Manager page it stays Explain and opens the Forecast Derivation dialog.

## Column map (old 17 → new 15)

| Old columns | New column | Change |
|---|---|---|
| AR/AP, BG, Third/ICA | Scope (`AR · BG01 · Third`) | 3 columns merged |
| CCY | CCY | unchanged |
| AI Forecast (DC) | AI Forecast (DC · EUR) | unchanged content, unit in a header sub-label |
| AI Range (P10–P90) | AI Range | abbreviated (`CHF 3.0M – 5.0M`), exact range in the tooltip |
| Confidence | Confidence | confidence reason in the tooltip |
| BP Forecast (DC) | BP Forecast | unchanged |
| Delta vs AI | Delta vs AI (DC · EUR (%)) | EUR delta and percent on a second line |
| Status | Status | icon only (green check / orange pencil), text and reason in the tooltip |
| Reason | Reason | one line with ellipsis, full text in the tooltip; the column shrinks on narrow screens |
| Actions (Review / Explain, Adjust) | Actions | icon-only buttons stacked with tooltips (drill-down for Review on the BP page, info for Explain on the HM page; pencil for Adjust) |
| AI Invoice Postings (DC) | AI Postings (DC · EUR) | unchanged content |
| AI Invoice Range (P10–P90) | AI Range | abbreviated, exact in the tooltip |
| BP Invoice Postings (DC) | BP Postings (DC · EUR) | unchanged content |
| Invoice Postings Status | Status | icon only, invoice reason in the tooltip |
| Invoice Postings Actions | Actions | icon-only Edit button |

A legend under the table explains the icons. Rows with a BP edit (cash or invoices) have a light orange background.

## Hedge Manager view (read-only)

The Hedge Manager page passes only `onExplain`, so the table runs in read-only mode:

```tsx
<SubmissionLinesTable
  lines={detail.lines}
  isEditable={false}
  onExplain={setDrillCcy}
  prefilledLabel="AI Accepted"
/>
```

- Without `onAdjust` the cash Actions column holds only the Explain button.
- Without `onEditInvoices` the invoice Actions column is left out: 14 columns instead of 15.
- `prefilledLabel` gives the text of an unchanged value: "AI Accepted" for the Hedge Manager (the BP has submitted), "AI-Prefilled" for the BP (default).
- The legend leaves out "Adjust / Edit".

The BP page passes `explainMode="review"` and navigates instead of opening a dialog:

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

The delta of an edited line is red when it is below the AI value (`negativeDeltaColor` in `utils/format.ts`) or outside the AI P10-P90 range, orange otherwise.

Old Hedge Manager columns and where they went:

| Old column | New place |
|---|---|
| CCY, Confidence, AI Forecast (DC), AI P10–P90, BP Forecast (DC) | same columns; the EUR amount is now under the AI forecast |
| Delta (DC), Delta (EUR) | one Delta vs AI column: DC on line 1, EUR and percent on line 2 |
| Status ("Edited" / "AI Accepted") | status icon, text and reason in the tooltip |
| BP Reason | Reason, one line with ellipsis |
| AI / BP Invoice Postings (DC) | AI Postings, BP Postings (EUR under each); new: invoice AI Range and invoice Status |
| Source (Explain button) | Actions (info icon) |
| (none) | new: Scope, exposure group headers, highlight of edited rows |

At 1536 px wide the Hedge Manager table fits without horizontal scrolling (minimum width about 1348 px).

## Width rule

Measured in the browser pane with the sample data (7 currencies, side navigation collapsed):

| Viewport width | Table fits without horizontal scroll |
|---|---|
| 1280 px | no (scrollbar shown) |
| 1536 px | yes |
| 1920 px | yes |
| 2560 px | yes, table uses the full 2406 px of content |

The table's minimum width is about 1354 px. With the collapsed side navigation and page padding (about 154 px) it fits from a viewport of about 1510 px. An expanded side navigation needs more width. Longer amounts (other cycles or currencies) can change these numbers slightly.

## Always-visible scrollbar

The UI5 theme sets an inherited `scrollbar-color` on `<html>`. In Chrome 121+ any `scrollbar-color` or `scrollbar-width` turns off the custom `::-webkit-scrollbar` styles, and macOS then draws an overlay scrollbar that stays hidden. The wrapper therefore resets both properties to `auto` and styles the webkit scrollbar, which forces a classic, always-drawn scrollbar. Firefox, which has no webkit scrollbar, gets `scrollbar-width: thin` and colours through an `@supports` guard.

```css
.data-table-wrap.scroll-visible { scrollbar-color: auto; scrollbar-width: auto; }
.data-table-wrap.scroll-visible::-webkit-scrollbar { height: 10px; }
.data-table-wrap.scroll-visible::-webkit-scrollbar-thumb { background: #8396a8; border-radius: 5px; }
@supports not selector(::-webkit-scrollbar) {
  .data-table-wrap.scroll-visible { scrollbar-width: thin; scrollbar-color: #8396a8 #eef2f6; }
}
```

## Shrinking reason column

`max-width: 0` stops the reason text from setting the column width. The column takes 15 % of the table on wide screens and shrinks to 100 px on narrow ones; the ellipsis cuts the text.

```css
.bp-compact-table .reason-cell {
  width: 15%; max-width: 0; min-width: 100px;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
```

## Files

- `ui/src/components/SubmissionLinesTable.tsx`: the shared table component (editable or read-only), status badge, range cell, legend.
- `ui/src/pages/bp/BpSubmissionPage.tsx`: renders `<SubmissionLinesTable>` with all callbacks and uses `page-stack page-stack--wide`.
- `ui/src/pages/hm/HmConsolidationPage.tsx`: renders `<SubmissionLinesTable>` read-only in the entity detail; `page-stack--wide` on the overview and entity detail views.
- `ui/src/utils/submissionTable.ts`: `scopeLabel()` and `lineStatusTooltip()`.
- `ui/src/style.css`: `.page-stack--wide`, `.bp-compact-table` and related classes, the scrollbar rules.
- `ui/tests/submission_table.test.ts`: tests of the helpers and of the abbreviated range.

## How to test

```bash
npm --prefix ui test
```

In the browser: open BP Submission as Business Partner, then

1. on a wide screen, check that the table uses the full width and needs no horizontal scrolling;
2. make the window narrower than about 1500 px and check that a grey horizontal scrollbar is drawn under the table;
3. hover the status icons, ranges, reason and action buttons for their tooltips;
4. click Review and check that the currency Review page opens; click Adjust and Edit and check that the same dialogs open;
5. as Hedge Manager, open Inspect Detail of an entity: the same table without Adjust / Edit buttons, "AI Accepted" for unchanged values, and Explain opens the Forecast Derivation dialog.
