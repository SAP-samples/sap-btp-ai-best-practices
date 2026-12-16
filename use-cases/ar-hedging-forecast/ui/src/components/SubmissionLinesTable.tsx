/**
 * Submission lines table: one row per currency with the two hedged exposures side by side.
 * Used by the Business Partner (BP Submission page, editable) and the Hedge Manager
 * (entity detail of the consolidation page, read-only).
 *
 * - Settlement exposure: the AI cash receipts forecast for next month and the BP's value.
 * - Open item exposure: the AI expected invoice postings for next month and the BP's value.
 *
 * The table uses a compact column layout so all columns fit on one screen without horizontal
 * scrolling (docs/bp-submission-table-layout.md):
 *  - AR/AP, BG and Third/ICA are merged into one "Scope" column;
 *  - P10-P90 ranges are abbreviated (e.g. "CHF 3.39M – 5.46M"), the exact range is in the tooltip;
 *  - the delta shows the document-currency amount, then the EUR amount and percent below;
 *  - statuses and actions are icons with tooltips, explained in a legend under the table;
 *  - the reason is cut with an ellipsis, the full text is in the tooltip.
 * If the table still does not fit, its wrapper shows an always-visible horizontal scrollbar.
 *
 * Read-only mode: when `onAdjust` and `onEditInvoices` are not given, the table shows only the
 * Explain button and drops the invoice postings Actions column.
 *
 * Explain vs Review: the first action button calls `onExplain`. With `explainMode="explain"` (default,
 * Hedge Manager) it is labelled as opening the Forecast Derivation dialog; with `explainMode="review"`
 * (BP Submission) it is labelled as opening the full-page currency Review (/bp/review/:currency).
 */

import { Button, Icon, ObjectStatus } from "@ui5/webcomponents-react";

import type { SubmissionLine } from "../types/workbench";
import {
  confidenceState,
  fmtAmount,
  fmtCompactRange,
  fmtPct,
  fmtRange,
  fmtSignedAmount,
  NEGATIVE_DELTA_COLOR,
  negativeDeltaColor
} from "../utils/format";
import { lineStatusTooltip, scopeLabel } from "../utils/submissionTable";
import { COLUMN_SOURCES, type DataSourceContent } from "../utils/dataSources";
import { AiLabel } from "./AiLabel";
import { DataSourceButton } from "./DataSourceButton";

/** Colour of an edited BP value. */
const EDITED_COLOR = "var(--app-series-bp)";
/** Colour of a BP value or delta outside the AI P10-P90 range (same red as a negative delta). */
const OUT_OF_RANGE_COLOR = NEGATIVE_DELTA_COLOR;

/** Icon and texts of the first action button, per {@link SubmissionLinesTableProps.explainMode}. */
const EXPLAIN_ACTION = {
  explain: { icon: "information", tooltip: "Explain (why the AI predicted this)", verb: "Explain" },
  review: { icon: "drill-down", tooltip: "Review (forecast details and your decision)", verb: "Review" }
} as const;

/** Props of {@link SubmissionLinesTable}. */
export interface SubmissionLinesTableProps {
  /** Lines to show (already filtered by the page, e.g. "edited only"). */
  lines: SubmissionLine[];
  /** False once the submission is submitted or locked (or for a read-only viewer): edit buttons are disabled. */
  isEditable: boolean;
  /** Opens the explanation of a currency: the Forecast Derivation dialog ("Explain") or the Review page ("Review"). */
  onExplain: (currency: string) => void;
  /** Label of the `onExplain` button: "explain" (default, dialog) or "review" (BP full-page Review). */
  explainMode?: "explain" | "review";
  /** Opens the cash forecast adjustment dialog of a line ("Adjust"). Leave out for a read-only table. */
  onAdjust?: (line: SubmissionLine) => void;
  /** Opens the invoice postings dialog of a line ("Edit"). Leave out for a read-only table. */
  onEditInvoices?: (line: SubmissionLine) => void;
  /** Status text of a value the BP did not change: "AI-Prefilled" (BP view) or "AI Accepted" (Hedge Manager view). */
  prefilledLabel?: string;
}

/**
 * Column header with a small second line (unit or the merged fields).
 *
 * @param label main header text.
 * @param sub   second line, e.g. "DC · EUR" or "P10–P90".
 * @param ai     true for columns produced by the AI model: the label gets the AI marker.
 * @param source optional explanation of the column, opened from a data-source button.
 * @returns the header content (the caller wraps it in a `<th>`).
 */
function HeaderLabel({ label, sub, ai, source }: { label: string; sub?: string; ai?: boolean; source?: DataSourceContent }) {
  const text = ai ? <AiLabel>{label}</AiLabel> : label;
  return (
    <>
      <div>
        {source ? (
          <span className="th-with-source">
            {text}
            <DataSourceButton content={source} />
          </span>
        ) : (
          text
        )}
      </div>
      {sub && <div className="th-sub">{sub}</div>}
    </>
  );
}

/**
 * P10-P90 range cell: abbreviated text, exact range in the tooltip.
 *
 * @param low      P10 in document currency (null when not available).
 * @param high     P90 in document currency (null when not available).
 * @param currency document currency of the line.
 * @returns the cell content.
 */
function RangeCell({ low, high, currency }: { low: number | null | undefined; high: number | null | undefined; currency: string }) {
  return (
    <span className="range-text" title={`P10–P90: ${fmtRange(low, high, currency)}`}>
      {fmtCompactRange(low, high, currency)}
    </span>
  );
}

/**
 * Status shown as an icon only: green check for an AI value kept as is, orange pencil for a BP edit.
 *
 * @param isEdited       true when the BP changed the AI value.
 * @param reason         the BP's reason, shown in the tooltip of an edited value.
 * @param prefilledLabel tooltip of an unchanged value (default "AI-Prefilled").
 * @returns a round badge with the icon and an accessible label.
 */
export function StatusBadge({
  isEdited,
  reason,
  prefilledLabel
}: {
  isEdited: boolean;
  reason?: string | null;
  prefilledLabel?: string;
}) {
  const tooltip = lineStatusTooltip(isEdited, reason, prefilledLabel);
  return (
    <span className={`status-badge ${isEdited ? "edited" : "prefilled"}`} title={tooltip} role="img" aria-label={tooltip}>
      <Icon name={isEdited ? "edit" : "accept"} mode="Decorative" />
    </span>
  );
}

/**
 * Compact submission lines table (settlement exposure and open item exposure per currency).
 *
 * @param props see {@link SubmissionLinesTableProps}.
 * @returns the table with its wrapper and the icon legend.
 */
export function SubmissionLinesTable({
  lines,
  isEditable,
  onExplain,
  onAdjust,
  onEditInvoices,
  prefilledLabel = "AI-Prefilled",
  explainMode = "explain"
}: SubmissionLinesTableProps) {
  const explainAction = EXPLAIN_ACTION[explainMode];
  // Read-only viewers (Hedge Manager) get no edit buttons and no invoice postings Actions column.
  const canAdjust = Boolean(onAdjust);
  const canEditInvoices = Boolean(onEditInvoices);
  const invoiceColumns = canEditInvoices ? 5 : 4;

  return (
    <>
      {/* scroll-visible: the scrollbar is drawn (not a hidden overlay) when the table is wider than the screen. */}
      <div className="data-table-wrap scroll-visible">
        <table className="arcf-table bp-compact-table">
          <thead>
            {/* The two hedged exposures, each with its own AI value and BP value. */}
            <tr>
              <th colSpan={2} />
              <th colSpan={8} className="exposure-group-header">Settlement exposure — cash receipts next month</th>
              <th colSpan={invoiceColumns} className="exposure-group-header exposure-group-start">
                Open item exposure — expected invoice postings next month
              </th>
            </tr>
            <tr>
              <th><HeaderLabel label="Scope" sub="AR/AP · BG · Third/ICA" /></th>
              <th>CCY</th>
              {/* Settlement exposure */}
              <th className="num"><HeaderLabel label="AI Forecast" sub="DC · EUR" ai source={COLUMN_SOURCES.ai_forecast} /></th>
              <th className="num"><HeaderLabel label="AI Range" sub="P10–P90" ai source={COLUMN_SOURCES.ai_range} /></th>
              <th><HeaderLabel label="Confidence" ai source={COLUMN_SOURCES.confidence} /></th>
              <th className="num"><HeaderLabel label="BP Forecast" sub="DC" /></th>
              <th className="num"><HeaderLabel label="Delta vs AI" sub="DC · EUR (%)" /></th>
              <th className="center">Status</th>
              <th>Reason</th>
              <th className="center">Actions</th>
              {/* Open item exposure */}
              <th className="num exposure-group-start"><HeaderLabel label="AI Postings" sub="DC · EUR" ai source={COLUMN_SOURCES.ai_postings} /></th>
              <th className="num"><HeaderLabel label="AI Range" sub="P10–P90" ai source={COLUMN_SOURCES.ai_postings_range} /></th>
              <th className="num"><HeaderLabel label="BP Postings" sub="DC · EUR" /></th>
              <th className="center">Status</th>
              {canEditInvoices && <th className="center">Actions</th>}
            </tr>
          </thead>
          <tbody>
            {lines.map((ln) => (
              <tr key={ln.sub_line_id} className={ln.is_edited || ln.invoices_is_edited ? "row-edited" : undefined}>
                <td className="scope-cell">{scopeLabel(ln)}</td>
                <td>
                  <strong>{ln.currency}</strong>
                  {!ln.is_hedged_fx && <div className="cell-sub">Domestic</div>}
                </td>

                {/* Settlement exposure: AI forecast (DC, EUR below) */}
                <td className="num">
                  <strong>{fmtAmount(ln.ai_baseline_dc, ln.currency)}</strong>
                  <div className="cell-sub">{fmtAmount(ln.ai_total_eur, "EUR")}</div>
                </td>
                <td className="num">
                  <RangeCell low={ln.p10_dc} high={ln.p90_dc} currency={ln.currency} />
                </td>
                <td>
                  <ObjectStatus state={confidenceState(ln.confidence_tier)} title={ln.confidence_reason || undefined}>
                    {ln.confidence_tier}
                  </ObjectStatus>
                </td>
                <td className="num">
                  <strong style={{ color: ln.is_edited ? EDITED_COLOR : "var(--app-text)" }}>
                    {fmtAmount(ln.bp_value_dc, ln.currency)}
                  </strong>
                </td>
                {/* Delta: document-currency amount, then EUR amount and percent on a second line. */}
                <td className="num">
                  {ln.is_edited ? (
                    // Red when below AI (negativeDeltaColor) or outside the AI range, orange otherwise.
                    <span
                      style={{
                        color:
                          negativeDeltaColor(ln.bp_delta_dc) ??
                          (ln.outside_p10_p90 ? OUT_OF_RANGE_COLOR : EDITED_COLOR),
                        fontWeight: 600
                      }}
                    >
                      {fmtSignedAmount(ln.bp_delta_dc, ln.currency)}
                      <div className="cell-sub" style={{ color: "inherit" }}>
                        {fmtSignedAmount(ln.bp_delta_eur, "EUR")} ({fmtPct(ln.bp_delta_pct, true)})
                      </div>
                    </span>
                  ) : (
                    <span className="muted">0</span>
                  )}
                </td>
                <td className="center">
                  <StatusBadge isEdited={ln.is_edited} reason={ln.bp_reason} prefilledLabel={prefilledLabel} />
                </td>
                <td className="reason-cell" title={ln.bp_reason ?? ""}>
                  {ln.bp_reason || "—"}
                </td>
                <td className="center">
                  <div className="icon-actions">
                    <Button
                      design="Transparent"
                      icon={explainAction.icon}
                      tooltip={explainAction.tooltip}
                      accessibleName={`${explainAction.verb} the ${ln.currency} forecast`}
                      onClick={() => onExplain(ln.currency)}
                    />
                    {canAdjust && (
                      <Button
                        design="Default"
                        icon="edit"
                        tooltip="Adjust the cash forecast"
                        accessibleName={`Adjust the ${ln.currency} cash forecast`}
                        disabled={!isEditable}
                        onClick={() => onAdjust?.(ln)}
                      />
                    )}
                  </div>
                </td>

                {/* Open item exposure: AI invoice postings, range, BP value, status, edit */}
                <td className="num exposure-group-start">
                  {ln.ai_invoices_dc === null ? (
                    <span className="muted">—</span>
                  ) : (
                    <>
                      <strong>{fmtAmount(ln.ai_invoices_dc, ln.currency)}</strong>
                      {ln.ai_invoices_eur !== null && (
                        <div className="cell-sub">{fmtAmount(ln.ai_invoices_eur, "EUR")}</div>
                      )}
                    </>
                  )}
                </td>
                <td className="num">
                  <RangeCell low={ln.inv_p10_dc} high={ln.inv_p90_dc} currency={ln.currency} />
                </td>
                <td className="num">
                  {/* Red when the BP invoice edit falls outside the AI invoice range, as for cash. */}
                  <strong
                    style={{
                      color: ln.invoices_outside_p10_p90
                        ? OUT_OF_RANGE_COLOR
                        : ln.invoices_is_edited
                          ? EDITED_COLOR
                          : "var(--app-text)"
                    }}
                    title={ln.invoices_outside_p10_p90 ? "Outside the AI invoice postings range (P10–P90)" : undefined}
                  >
                    {ln.bp_invoices_dc === null ? "—" : fmtAmount(ln.bp_invoices_dc, ln.currency)}
                  </strong>
                  {ln.bp_invoices_eur !== null && (
                    <div className="cell-sub">{fmtAmount(ln.bp_invoices_eur, "EUR")}</div>
                  )}
                </td>
                <td className="center">
                  <StatusBadge
                    isEdited={ln.invoices_is_edited}
                    reason={ln.bp_invoices_reason}
                    prefilledLabel={prefilledLabel}
                  />
                </td>
                {canEditInvoices && (
                  <td className="center">
                    <Button
                      design="Default"
                      icon="edit"
                      tooltip="Edit the expected invoice postings"
                      accessibleName={`Edit the ${ln.currency} expected invoice postings`}
                      disabled={!isEditable}
                      onClick={() => onEditInvoices?.(ln)}
                    />
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Legend: the compact layout shows statuses and actions as icons only. */}
      <div className="bp-table-legend">
        <span className="legend-item">
          <StatusBadge isEdited={false} prefilledLabel={prefilledLabel} /> {prefilledLabel}
        </span>
        <span className="legend-item">
          <StatusBadge isEdited /> Edited by BP
        </span>
        <span className="legend-item">
          <span className="legend-icon"><Icon name={explainAction.icon} mode="Decorative" /></span> {explainAction.tooltip}
        </span>
        {(canAdjust || canEditInvoices) && (
          <span className="legend-item">
            <span className="legend-icon bordered"><Icon name="edit" mode="Decorative" /></span> Adjust / Edit
          </span>
        )}
        <span className="legend-note">
          Hover any icon, range or truncated reason for details · DC = document currency · EUR at hedged FX
        </span>
      </div>
    </>
  );
}
