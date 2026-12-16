/**
 * Invoice postings block of the Business Partner Review section (/bp/review/:currency).
 *
 * Expected invoice postings are the third-party invoices the BP expects to post next month (open item
 * exposure). They go to Treasury next to the cash forecast and never change it. The block shows the AI
 * invoice postings forecast and its P10–P90 range, lets the BP type their own value and reason, and has
 * a Revert to AI button. Saving is done by the page's footer Save (see utils/reviewForm.ts for the rules);
 * this component only displays and collects the values.
 */
import { Button, Label, MessageStrip, ObjectStatus, TextArea, Title } from "@ui5/webcomponents-react";

import { AiLabel } from "./AiLabel";
import { CurrencyAmountInput } from "./CurrencyAmountInput";
import type { SubmissionLine } from "../types/workbench";
import { fmtAmount, fmtRange, fmtSignedAmount, negativeDeltaColor } from "../utils/format";
import { MIN_REASON_LENGTH, type BlockState } from "../utils/reviewForm";

interface InvoicePostingsReviewBlockProps {
  /** Saved submission line of the currency under review. */
  line: SubmissionLine;
  /** Amount typed by the BP, in document currency (null = empty). */
  amountDc: number | null;
  /** Called with the new document-currency amount. */
  onAmountChange: (value: number | null) => void;
  /** Business reason typed by the BP. */
  reason: string;
  /** Called with the new reason text. */
  onReasonChange: (value: string) => void;
  /** Result of invoicesBlockState for the typed values. */
  state: BlockState;
  /** Currency the amounts are shown in (document or reporting currency). */
  displayCurrency: string;
  /** True when amounts are shown in the reporting currency. */
  inReporting: boolean;
  /** Units of reporting currency per unit of document currency. */
  rate: number | null;
  /** Converts a document-currency amount to the displayed currency. */
  toDisplay: (v: number | null | undefined) => number | null;
  /** Changes when the typed values are reset from outside (save, revert), to redraw the amount box. */
  resetKey: number;
  /** True while a save or revert is running or the submission is not a draft. */
  disabled: boolean;
  /** Called by the Revert to AI button. */
  onRevert: () => void;
}

/**
 * Invoice postings sub-block: AI value, BP value, live delta, reason and Revert to AI.
 *
 * @returns the block, or a note when the run has no AI invoice postings forecast and nothing is saved.
 */
export function InvoicePostingsReviewBlock({
  line,
  amountDc,
  onAmountChange,
  reason,
  onReasonChange,
  state,
  displayCurrency,
  inReporting,
  rate,
  toDisplay,
  resetKey,
  disabled,
  onRevert
}: InvoicePostingsReviewBlockProps) {
  const liveDelta = amountDc !== null && line.ai_invoices_dc !== null ? amountDc - line.ai_invoices_dc : null;
  // The button is shown when there is something to revert: a saved edit or unsaved typing.
  const canRevert = line.invoices_is_edited || state.dirty;
  const reasonTooShort = state.needsReason && reason.trim().length > 0 && reason.trim().length < MIN_REASON_LENGTH;

  return (
    <div className="review-block">
      <div className="review-block-header">
        <Title level="H5">Invoice Postings (open item exposure)</Title>
        {canRevert && (
          <Button design="Transparent" icon="undo" disabled={disabled} onClick={onRevert}>
            Revert to AI
          </Button>
        )}
      </div>

      <MessageStrip design="Information" hideCloseButton>
        Third-party invoices you expect to post next month. This value goes to Treasury as the expected
        invoice postings and does not change the cash forecast.
      </MessageStrip>

      <div className="review-two-col">
        <div>
          <Label>
            <AiLabel>AI Invoice Postings Forecast ({displayCurrency})</AiLabel>
          </Label>
          <div className="review-value">
            {line.ai_invoices_dc === null
              ? "Not available for this run"
              : fmtAmount(toDisplay(line.ai_invoices_dc), displayCurrency)}
          </div>
          {(line.inv_p10_dc != null || line.inv_p90_dc != null) && (
            <div className="review-caption">
              AI P10–P90 range: {fmtRange(toDisplay(line.inv_p10_dc), toDisplay(line.inv_p90_dc), displayCurrency)}
              {line.inv_confidence_tier ? ` (${line.inv_confidence_tier} confidence)` : ""}
            </div>
          )}
        </div>
        <div>
          <Label>Saved value</Label>
          <div className="review-value">
            {line.bp_invoices_dc === null ? "—" : fmtAmount(toDisplay(line.bp_invoices_dc), displayCurrency)}
          </div>
          <ObjectStatus state={line.invoices_is_edited ? "Critical" : "Positive"}>
            {line.invoices_is_edited ? "Edited" : "AI-Prefilled"}
          </ObjectStatus>
        </div>
      </div>

      <div className="review-two-col">
        <div>
          <Label required>BP Expected Invoice Postings ({displayCurrency})</Label>
          <CurrencyAmountInput
            key={`${line.sub_line_id}-inv-${inReporting}-${resetKey}`}
            valueDc={amountDc}
            onChangeDc={onAmountChange}
            displayCurrency={displayCurrency}
            inReporting={inReporting}
            rate={rate}
            accessibleName={`BP expected invoice postings in ${displayCurrency}`}
          />
        </div>
        <div>
          <Label>Live Delta vs AI Invoice Postings</Label>
          {/* Red when the BP value is below the AI value. */}
          <div className="review-live-delta" style={{ color: negativeDeltaColor(toDisplay(liveDelta)) }}>
            {liveDelta === null ? "—" : fmtSignedAmount(toDisplay(liveDelta), displayCurrency)}
          </div>
        </div>
      </div>

      <div>
        <Label required={state.needsReason}>
          {state.needsReason
            ? `Business Reason (mandatory: differs from AI) - min ${MIN_REASON_LENGTH} characters`
            : "Business Reason (optional: same as AI)"}
        </Label>
        <TextArea
          rows={3}
          placeholder="Explain which orders, tenders or billing events change next month's invoice postings..."
          value={reason}
          valueState={reasonTooShort ? "Critical" : "None"}
          valueStateMessage={
            reasonTooShort ? (
              <div>At least {MIN_REASON_LENGTH} characters ({reason.trim().length} typed).</div>
            ) : undefined
          }
          onInput={(e) => onReasonChange(e.target.value)}
          style={{ width: "100%", marginTop: "0.25rem" }}
        />
      </div>
    </div>
  );
}
