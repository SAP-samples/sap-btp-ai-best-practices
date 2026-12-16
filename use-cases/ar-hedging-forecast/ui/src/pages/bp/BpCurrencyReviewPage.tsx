/**
 * Full-page currency forecast review for the Business Partner role.
 * URL: /bp/review/:currency
 *
 * Layout: SAP ObjectPage (docs/bp-currency-review-page.md).
 * - Title area (ObjectPageTitle): back button, "Forecast Review · <currency>" with the submission
 *   status on the same line, company code and BG.
 * - Five ObjectPageSections. The ObjectPage draws the row of section links, keeps it at the
 *   top while scrolling and highlights the section in view.
 * - Business Partner Review section: two blocks, cash receipts and expected invoice postings, each
 *   with its own amount, reason and Revert to AI (rules in utils/reviewForm.ts).
 * - Floating footer bar: result of the last save or why Save is disabled, Cancel, Save. Save sends
 *   only the blocks that changed. Submitting the forecast stays on the Forecast Submission page.
 * The route is flagged `floorplan` (routes.tsx): the ObjectPage does its own scrolling.
 */
import { useCallback, useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router";
import {
  Bar,
  BusyIndicator,
  Button,
  Label,
  MessageStrip,
  ObjectPage,
  ObjectPageSection,
  ObjectPageTitle,
  ObjectStatus,
  Text,
  TextArea,
  Title
} from "@ui5/webcomponents-react";

import { AiGuidanceCard } from "../../components/AiGuidanceCard";
import { CurrencyAmountInput } from "../../components/CurrencyAmountInput";
import { InvoicePostingsReviewBlock } from "../../components/InvoicePostingsReviewBlock";
import { AiLabel } from "../../components/AiLabel";
import { ForecastKpiRow, HorizonForecastLine, VarianceDriverTable } from "../../components/DrilldownForecastBlocks";
import { ReportingCurrencySwitch } from "../../components/ReportingCurrencySwitch";
import { SourceDecompositionBar } from "../../components/SourceDecompositionBar";
import { api } from "../../services/workbenchApi";
import { useUserSession } from "../../state/UserSessionContext";
import { useReportingCurrency } from "../../state/useReportingCurrency";
import type {
  AiGuidanceResponse,
  DrilldownData,
  SubmissionData,
  SubmissionLine
} from "../../types/workbench";
import {
  fmtAmount,
  fmtMonth,
  fmtPct,
  fmtRange,
  fmtSignedAmount,
  negativeDeltaColor,
  statusLabel,
  statusState
} from "../../utils/format";
import {
  MIN_REASON_LENGTH,
  cashBlockState,
  invoicesBlockState,
  saveState
} from "../../utils/reviewForm";

type SectionKey = "details" | "ai_forecast" | "bp_review" | "sales_plan" | "top_accounts";


function toCents(v: number): number {
  return Math.round(v * 100) / 100;
}

export default function BpCurrencyReviewPage() {
  const { currency } = useParams<{ currency: string }>();
  const navigate = useNavigate();
  const { selectedCycle } = useUserSession();
  const reportingCcy = useReportingCurrency();

  const [drilldown, setDrilldown] = useState<DrilldownData | null>(null);
  const [submission, setSubmission] = useState<SubmissionData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [aiResponse, setAiResponse] = useState<AiGuidanceResponse | null>(null);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);

  const [editLine, setEditLine] = useState<SubmissionLine | null>(null);
  const [editAmountDc, setEditAmountDc] = useState<number | null>(null);
  const [editReason, setEditReason] = useState("");
  // Expected invoice postings typed by the BP (document currency) and their reason.
  const [invAmountDc, setInvAmountDc] = useState<number | null>(null);
  const [invReason, setInvReason] = useState("");
  // Bumped when the typed values are reset from outside (save, revert) so the amount boxes redraw.
  const [resetKey, setResetKey] = useState(0);
  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [dialogInReporting, setDialogInReporting] = useState(false);

  // Section the ObjectPage shows: follows the user's scrolling and section-link clicks,
  // and is set by the AI guidance card's jump links.
  const [selectedSection, setSelectedSection] = useState<SectionKey>("details");

  /** Put the saved cash receipts value and reason of `line` back into the form. */
  const syncCash = useCallback((line: SubmissionLine) => {
    setEditAmountDc(line.bp_value_dc);
    setEditReason(line.bp_reason ?? "");
  }, []);

  /** Put the saved expected invoice postings and reason of `line` back into the form. */
  const syncInvoices = useCallback((line: SubmissionLine) => {
    setInvAmountDc(line.bp_invoices_dc);
    setInvReason(line.bp_invoices_reason ?? "");
  }, []);

  // ── load ──────────────────────────────────────────────────────────────────
  useEffect(() => {
    if (!currency) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    Promise.all([
      api.getDrilldown(selectedCycle, currency),
      api.getSubmission(selectedCycle)
    ])
      .then(([dd, sub]) => {
        if (cancelled) return;
        setDrilldown(dd);
        setSubmission(sub);
        const line = sub.lines.find((l) => l.currency === currency) ?? null;
        setEditLine(line);
        if (line) {
          syncCash(line);
          syncInvoices(line);
        }
      })
      .catch((err: Error) => { if (!cancelled) setError(err.message); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [selectedCycle, currency, syncCash, syncInvoices]);

  const fetchAiGuidance = useCallback(async (forceRefresh = false) => {
    if (!currency) return;
    setAiLoading(true);
    setAiError(null);
    try {
      const res = await api.getDrilldownAiGuidance(selectedCycle, currency, {
        entry_source: "bp_submission_review",
        force_refresh: forceRefresh
      });
      setAiResponse(res);
    } catch (err) {
      setAiError(err instanceof Error ? err.message : "Could not load AI guidance.");
    } finally {
      setAiLoading(false);
    }
  }, [selectedCycle, currency]);

  useEffect(() => { void fetchAiGuidance(false); }, [fetchAiGuidance]);

  // ── save / revert ─────────────────────────────────────────────────────────
  /**
   * Run one API call that returns the updated submission, then show the saved line.
   *
   * Args:
   *   call: the API call.
   *   sync: which typed values to replace with the saved ones afterwards; the other block keeps what
   *     the user typed.
   * Returns:
   *   The updated submission.
   */
  const applyUpdate = async (
    call: () => Promise<SubmissionData>,
    sync: { cash: boolean; invoices: boolean }
  ): Promise<SubmissionData> => {
    const updated = await call();
    setSubmission(updated);
    const updatedLine = updated.lines.find((l) => l.currency === currency) ?? null;
    setEditLine(updatedLine);
    if (updatedLine) {
      if (sync.cash) syncCash(updatedLine);
      if (sync.invoices) syncInvoices(updatedLine);
    }
    setResetKey((k) => k + 1);
    return updated;
  };

  /**
   * Footer Save: send the cash receipts and/or the invoice postings, whichever changed.
   * Cash goes first; when the invoice postings save then fails, the footer says the cash part was saved.
   */
  const handleSave = async () => {
    if (!submission || !editLine || !save.canSave) return;
    setSaving(true);
    setFormError(null);
    setToast(null);
    const saved: string[] = [];
    try {
      if (cash.dirty) {
        await applyUpdate(
          () => api.editSubmissionLine(
            submission.submission_id, editLine.currency, toCents(editAmountDc as number), editReason.trim()
          ),
          { cash: true, invoices: false }
        );
        saved.push("cash receipts");
      }
      if (invoices.dirty) {
        await applyUpdate(
          () => api.editSubmissionInvoices(
            submission.submission_id, editLine.currency, toCents(invAmountDc as number), invReason.trim()
          ),
          { cash: false, invoices: true }
        );
        saved.push("invoice postings");
      }
      setToast(`Saved ${saved.join(" and ")} for ${editLine.currency}. AI values preserved.`);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Could not save";
      setFormError(saved.length ? `Saved ${saved.join(" and ")}, but the invoice postings failed: ${message}` : message);
    } finally {
      setSaving(false);
    }
  };

  /**
   * Revert to AI for one block. A saved edit is reset through the API (written to the audit log);
   * when nothing was saved yet, only the typed values are thrown away.
   *
   * Args:
   *   block: "cash" (cash receipts) or "invoices" (expected invoice postings).
   */
  const handleRevert = async (block: "cash" | "invoices") => {
    if (!submission || !editLine) return;
    const savedEdit = block === "cash" ? editLine.is_edited : editLine.invoices_is_edited;
    const label = block === "cash" ? "cash receipts" : "invoice postings";
    setFormError(null);
    if (!savedEdit) {
      if (block === "cash") syncCash(editLine);
      else syncInvoices(editLine);
      setResetKey((k) => k + 1);
      setToast(`Discarded unsaved ${label} changes for ${editLine.currency}.`);
      return;
    }
    setSaving(true);
    try {
      await applyUpdate(
        () => block === "cash"
          ? api.resetSubmissionLine(submission.submission_id, editLine.currency)
          : api.resetSubmissionInvoices(submission.submission_id, editLine.currency),
        { cash: block === "cash", invoices: block === "invoices" }
      );
      setToast(`Reverted ${editLine.currency} ${label} to the AI forecast.`);
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Could not revert");
    } finally {
      setSaving(false);
    }
  };

  // ── currency-switch helpers ───────────────────────────────────────────────
  const rate = editLine?.fx_rate_to_reporting ?? null;
  const canSwitch = Boolean(editLine) && editLine?.currency !== reportingCcy;
  const rateAvailable = canSwitch && rate !== null && rate > 0;
  const showInReporting = dialogInReporting && rateAvailable;
  const displayCcy = showInReporting ? reportingCcy : (editLine?.currency ?? reportingCcy);
  const toDisp = (v: number | null | undefined): number | null =>
    v == null ? null : showInReporting ? v * (rate as number) : v;

  const liveDeltaDc = editLine && editAmountDc !== null ? editAmountDc - editLine.ai_baseline_dc : 0;
  const liveDeltaPct = editLine && editLine.ai_baseline_dc > 0
    ? (liveDeltaDc / editLine.ai_baseline_dc) * 100 : 0;
  const liveOutsideBand = editLine && editAmountDc !== null &&
    ((editLine.p10_dc !== null && editAmountDc < editLine.p10_dc) ||
     (editLine.p90_dc !== null && editAmountDc > editLine.p90_dc));

  const isEditable = submission?.status === "DRAFT";

  // What changed in each block, what is missing, and whether Save can run (utils/reviewForm.ts).
  const cash = editLine
    ? cashBlockState(editLine, { amountDc: editAmountDc, reason: editReason })
    : { dirty: false, needsReason: true, error: null };
  const invoices = editLine
    ? invoicesBlockState(editLine, { amountDc: invAmountDc, reason: invReason })
    : { dirty: false, needsReason: false, error: null };
  const save = saveState(isEditable, cash, invoices);
  // Saved invoice postings minus the AI invoice postings (null when either is missing).
  const invSavedDelta =
    editLine && editLine.bp_invoices_dc !== null && editLine.ai_invoices_dc !== null
      ? editLine.bp_invoices_dc - editLine.ai_invoices_dc
      : null;
  const cashReasonTooShort = editReason.trim().length > 0 && editReason.trim().length < MIN_REASON_LENGTH;

  // ── guards ────────────────────────────────────────────────────────────────
  if (loading) return <BusyIndicator active className="content-loading" />;
  if (error || !drilldown || !submission) {
    return (
      <div className="page-stack floorplan-fallback">
        <MessageStrip design="Negative" hideCloseButton>
          {error ?? "Could not load forecast review data."}
        </MessageStrip>
        <Button icon="nav-back" onClick={() => navigate("/bp/submission")}>
          Back to Forecast Submission
        </Button>
      </div>
    );
  }

  const salesPlanCount = drilldown.sales_org_plan_detail.length;
  const topAccountsCount = drilldown.open_item_accounts.length;
  const companyLabel = `${submission.company_code} (BG ${submission.bg})`;

  // Footer text: an error of the last save, then why Save is disabled, then the result of the last
  // save or revert, otherwise the reminder.
  const footerStatus = formError ? (
    <ObjectStatus state="Negative">{formError}</ObjectStatus>
  ) : save.blocker ? (
    <ObjectStatus state="Critical">{save.blocker}</ObjectStatus>
  ) : toast ? (
    <ObjectStatus state="Positive">{toast}</ObjectStatus>
  ) : (
    <Text>Save your review before submitting the forecast.</Text>
  );

  // Status of the submission, shown on the same line as the page heading.
  const statusTag = editLine ? (
    <ObjectStatus state={statusState(submission.status)}>{statusLabel(submission.status)}</ObjectStatus>
  ) : null;
  const titleRow = (
    <div className="review-title-row">
      <Title level="H2" size="H3">Forecast Review · {currency}</Title>
      {statusTag}
    </div>
  );

  return (
    <ObjectPage
      className="review-object-page"
      mode="Default"
      hidePinButton
      selectedSectionId={selectedSection}
      onSelectedSectionChange={(e) => setSelectedSection(e.detail.selectedSectionId as SectionKey)}
      titleArea={
        <ObjectPageTitle
          breadcrumbs={
            <Button design="Transparent" icon="nav-back" onClick={() => navigate("/bp/submission")}>
              Back to Forecast Submission
            </Button>
          }
          // The page has no collapsible header area, so the ObjectPage shows the snapped title at
          // all times: both states get the same full-size heading row.
          header={titleRow}
          snappedHeader={titleRow}
          subHeader={<Text>{companyLabel}</Text>}
        />
      }
      footerArea={
        editLine ? (
          <Bar
            design="FloatingFooter"
            startContent={footerStatus}
            endContent={
              <>
                <Button design="Transparent" onClick={() => navigate("/bp/submission")}>
                  Cancel
                </Button>
                <Button
                  design="Emphasized"
                  disabled={saving || !save.canSave}
                  onClick={() => void handleSave()}
                >
                  Save
                </Button>
              </>
            }
          />
        ) : undefined
      }
    >
      {/* SECTION — Forecast Details */}
      <ObjectPageSection id="details" titleText="Forecast Details" titleTextLevel="H3">
        <div className="page-stack">

        <ForecastKpiRow
          title="Cash receipts"
          valueLabel={`AI Forecast (${fmtMonth(drilldown.target_month)})`}
          currency={drilldown.currency}
          value={drilldown.ai_total_dc}
          valueEur={drilldown.ai_total_eur}
          p10={drilldown.p10_dc}
          p33={drilldown.p33_dc}
          p90={drilldown.p90_dc}
          tier={drilldown.confidence_tier}
          reason={drilldown.confidence_reason}
          calibration={drilldown}
          targetMonth={drilldown.target_month}
          parts={drilldown.components}
          run={submission.run}
        />

        <Title level="H5"><AiLabel>Horizons</AiLabel></Title>
        <div className="horizon-grid">
          {drilldown.horizons.map((h) => (
            <div key={h.horizon} className="horizon-card">
              <span className="kpi-label">
                {fmtMonth(h.target_month)} · {h.horizon === 1 ? "Next Month" : `+${h.horizon} Months`}
              </span>
              <HorizonForecastLine
                label="Cash receipts" currency={drilldown.currency}
                value={h.ai_total_dc} p10={h.p10_dc} p90={h.p90_dc} tier={h.confidence_tier}
              />
              <HorizonForecastLine
                label="Invoice postings" currency={drilldown.currency}
                value={h.ai_invoices_dc} p10={h.inv_p10_dc} p90={h.inv_p90_dc} tier={h.inv_confidence_tier}
              />
            </div>
          ))}
        </div>

        <div className="drill-two-columns">
          <VarianceDriverTable
            title={`Uncertainty Variance Drivers — Cash Receipts (${fmtMonth(drilldown.target_month)})`}
            drivers={drilldown.variance_drivers}
            emptyText="No variance split stored for this run."
          />
          <VarianceDriverTable
            title={`Uncertainty Variance Drivers — Invoice Postings (${fmtMonth(drilldown.target_month)})`}
            drivers={drilldown.invoice_variance_drivers ?? []}
            emptyText="No invoice postings variance split for this run."
          />
        </div>
        </div>
      </ObjectPageSection>

      {/* SECTION — AI Forecast */}
      <ObjectPageSection id="ai_forecast" titleText="AI Forecast" titleTextLevel="H3">
        <div className="page-stack">

        <AiGuidanceCard
          currency={drilldown.currency}
          response={aiResponse}
          loading={aiLoading}
          error={aiError}
          onRegenerate={() => void fetchAiGuidance(true)}
          onJumpToTab={(tab) => {
            if (tab === "sales_plan") setSelectedSection("sales_plan");
            else if (tab === "top_accounts") setSelectedSection("top_accounts");
            else setSelectedSection("details");
          }}
          accountNames={drilldown.account_names}
        />
        <div className="surface-card">
          <Title level="H5" style={{ marginBottom: "0.65rem" }}>
            <AiLabel>AI Forecast Breakdown (4 Sources)</AiLabel>
          </Title>
          <SourceDecompositionBar components={drilldown.components} currency={drilldown.currency} />
        </div>
        <MessageStrip design="Information" hideCloseButton>
          {drilldown.granularity_note}
        </MessageStrip>
        </div>
      </ObjectPageSection>

      {/* SECTION — Business Partner Review */}
      <ObjectPageSection id="bp_review" titleText="Business Partner Review" titleTextLevel="H3">
        <div className="page-stack">

        {!editLine ? (
          <MessageStrip design="Information" hideCloseButton>
            No submission line found for {currency} in cycle {selectedCycle}.
          </MessageStrip>
        ) : (
          <>
            {/* Your Decision */}
            <div>
              <Title level="H5">Your Decision</Title>
              <p style={{ margin: "0.2rem 0 0", fontSize: "0.875rem", color: "var(--app-text-muted)" }}>
                Accept the AI cash receipts and invoice postings, or adjust either one with a business reason.
                Save sends the values you changed.
              </p>
            </div>

            {formError && (
              <MessageStrip design="Negative" onClose={() => setFormError(null)}>
                {formError}
              </MessageStrip>
            )}

            {/* Currency switch */}
            {canSwitch && (
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
                <span style={{ fontSize: "0.78rem", color: "var(--app-text-muted)" }}>
                  {showInReporting
                    ? `Amounts in ${reportingCcy} at 1 ${editLine.currency} = ${(rate as number).toFixed(4)} ${reportingCcy} (rate of cycle ${submission.origin_cycle}). Stored in ${editLine.currency}.`
                    : `Amounts in ${editLine.currency} (document currency).`}
                </span>
                <ReportingCurrencySwitch
                  currency={reportingCcy}
                  checked={showInReporting}
                  disabled={!rateAvailable}
                  tooltip={
                    rateAvailable
                      ? `Exchange rate of cycle ${submission.origin_cycle} (SAP rate tables)`
                      : `No ${editLine.currency} to ${reportingCcy} rate for cycle ${submission.origin_cycle}`
                  }
                  onChange={setDialogInReporting}
                />
              </div>
            )}

            {/* Cash receipts block */}
            <div className="review-block">
            <div className="review-block-header">
              <Title level="H5">Cash Receipts</Title>
              {(editLine.is_edited || cash.dirty) && (
                <Button
                  design="Transparent"
                  icon="undo"
                  disabled={saving || !isEditable}
                  onClick={() => void handleRevert("cash")}
                >
                  Revert to AI
                </Button>
              )}
            </div>
            <div className="review-two-col">
              <div>
                <Label required>BP Punctual Forecast ({displayCcy})</Label>
                <CurrencyAmountInput
                  key={`${editLine.sub_line_id}-${showInReporting}-${resetKey}`}
                  valueDc={editAmountDc}
                  onChangeDc={setEditAmountDc}
                  displayCurrency={displayCcy}
                  inReporting={showInReporting}
                  rate={rate}
                  accessibleName={`BP punctual forecast in ${displayCcy}`}
                />
              </div>
              <div>
                <Label>Live Delta vs AI Baseline</Label>
                <div
                  style={{
                    marginTop: "0.5rem",
                    height: "var(--sapElement_Height, 2.25rem)",
                    display: "flex",
                    alignItems: "center",
                    fontWeight: 700,
                    fontSize: "1rem",
                    // Red when the delta, as printed in the displayed currency, is below zero.
                    color: negativeDeltaColor(toDisp(liveDeltaDc))
                  }}
                >
                  {fmtSignedAmount(toDisp(liveDeltaDc), displayCcy)} ({fmtPct(liveDeltaPct, true)})
                </div>
              </div>
            </div>

            {liveOutsideBand && (
              <MessageStrip design="Critical" hideCloseButton>
                This adjustment lies outside the AI P10–P90 range and will surface a high-risk
                review alert for the Hedge Manager.
              </MessageStrip>
            )}

            {/* Mandatory reason */}
            <div>
              <Label required>
                Mandatory Business Reason (for Hedge Manager &amp; Auditor review) - min {MIN_REASON_LENGTH} characters
              </Label>
              <TextArea
                rows={4}
                placeholder="Explain what commercial or customer-payment event justifies departing from the AI forecast..."
                value={editReason}
                valueState={cashReasonTooShort ? "Critical" : "None"}
                valueStateMessage={
                  cashReasonTooShort ? (
                    <div>At least {MIN_REASON_LENGTH} characters ({editReason.trim().length} typed).</div>
                  ) : undefined
                }
                onInput={(e) => setEditReason(e.target.value)}
                style={{ width: "100%", marginTop: "0.25rem" }}
              />
            </div>

            {/* Impact Preview */}
            <div>
              <Title level="H5" style={{ marginBottom: "0.4rem" }}>Impact Preview</Title>
              <p style={{ margin: "0 0 0.5rem", fontSize: "0.85rem", color: "var(--app-text-muted)" }}>
                {submission.company_code} · {editLine.currency}
              </p>
              <MessageStrip design="Information" hideCloseButton>
                {editAmountDc === editLine.ai_baseline_dc
                  ? `No change — forecast stays at ${fmtAmount(editLine.ai_baseline_dc, editLine.currency)}.`
                  : `BP forecast: ${fmtAmount(editAmountDc ?? editLine.bp_value_dc, editLine.currency)} · delta ${fmtSignedAmount(liveDeltaDc, editLine.currency)} (${fmtPct(liveDeltaPct, true)}). Saving records your review; AI baseline is preserved immutably.`}
              </MessageStrip>
              <p style={{ marginTop: "0.4rem", fontSize: "0.78rem", color: "var(--app-text-muted)" }}>
                Saving your review is separate from submitting the forecast.
              </p>
            </div>
            </div>

            {/* Expected invoice postings block */}
            <InvoicePostingsReviewBlock
              line={editLine}
              amountDc={invAmountDc}
              onAmountChange={setInvAmountDc}
              reason={invReason}
              onReasonChange={setInvReason}
              state={invoices}
              displayCurrency={displayCcy}
              inReporting={showInReporting}
              rate={rate}
              toDisplay={toDisp}
              resetKey={resetKey}
              disabled={saving || !isEditable}
              onRevert={() => void handleRevert("invoices")}
            />

            {/* Current BP line summary */}
            <div className="surface-card" style={{ background: "var(--app-surface-muted)" }}>
              <Title level="H5" style={{ marginBottom: "0.6rem" }}>Current Business Partner Forecast</Title>
              <div style={{ fontSize: "1.75rem", fontWeight: 700, marginBottom: "0.75rem" }}>
                {fmtAmount(editLine.bp_value_dc, editLine.currency)}
              </div>
              {/* Delta vs AI, forecast month and status of the saved BP line. */}
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "1rem" }}>
                <div>
                  <div style={{ fontSize: "0.78rem", color: "var(--app-text-muted)", marginBottom: "0.2rem" }}>Delta vs AI</div>
                  <div style={{ fontWeight: 600, color: negativeDeltaColor(editLine.bp_delta_dc) }}>
                    {fmtSignedAmount(editLine.bp_delta_dc, editLine.currency)}
                  </div>
                </div>
                <div>
                  <div style={{ fontSize: "0.78rem", color: "var(--app-text-muted)", marginBottom: "0.2rem" }}>Forecast month</div>
                  <div style={{ fontWeight: 600 }}>{fmtMonth(editLine.target_month)}</div>
                </div>
                <div>
                  <div style={{ fontSize: "0.78rem", color: "var(--app-text-muted)", marginBottom: "0.2rem" }}>Status</div>
                  <ObjectStatus state={editLine.is_edited ? "Critical" : "Positive"}>
                    {editLine.is_edited ? "Edited" : "AI-Prefilled"}
                  </ObjectStatus>
                </div>
              </div>
              {/* Saved expected invoice postings of the same line (open item exposure). */}
              <div className="review-summary-postings">
                <div>
                  <div style={{ fontSize: "0.78rem", color: "var(--app-text-muted)", marginBottom: "0.2rem" }}>Expected invoice postings</div>
                  <div style={{ fontWeight: 600 }}>
                    {editLine.bp_invoices_dc === null ? "—" : fmtAmount(editLine.bp_invoices_dc, editLine.currency)}
                  </div>
                </div>
                <div>
                  <div style={{ fontSize: "0.78rem", color: "var(--app-text-muted)", marginBottom: "0.2rem" }}>Delta vs AI</div>
                  <div style={{ fontWeight: 600, color: negativeDeltaColor(invSavedDelta) }}>
                    {invSavedDelta === null ? "—" : fmtSignedAmount(invSavedDelta, editLine.currency)}
                  </div>
                </div>
                <div>
                  <div style={{ fontSize: "0.78rem", color: "var(--app-text-muted)", marginBottom: "0.2rem" }}>Status</div>
                  <ObjectStatus state={editLine.invoices_is_edited ? "Critical" : "Positive"}>
                    {editLine.invoices_is_edited ? "Edited" : "AI-Prefilled"}
                  </ObjectStatus>
                </div>
              </div>
            </div>

            {/* AI baseline breakdown */}
            <div className="surface-card" style={{ background: "var(--app-surface-muted)" }}>
              <div className="surface-header" style={{ marginBottom: "0.5rem" }}>
                <Title level="H6">Immutable AI Baseline Breakdown ({displayCcy})</Title>
                <strong>{fmtAmount(toDisp(editLine.ai_baseline_dc), displayCcy)}</strong>
              </div>
              <SourceDecompositionBar
                compact
                currency={displayCcy}
                components={[
                  {
                    key: "open_invoices",
                    label: "Open Invoices",
                    amount_dc: toDisp(editLine.ai_open_invoices) ?? 0,
                    share_pct: (editLine.ai_open_invoices / Math.max(editLine.ai_baseline_dc, 1)) * 100
                  },
                  {
                    key: "open_orders",
                    label: "Open Sales Orders",
                    amount_dc: toDisp(editLine.ai_open_orders) ?? 0,
                    share_pct: (editLine.ai_open_orders / Math.max(editLine.ai_baseline_dc, 1)) * 100
                  },
                  {
                    key: "sales_plan",
                    label: "Sales Plan / Unordered Demand",
                    amount_dc: toDisp(editLine.ai_sales_plan) ?? 0,
                    share_pct: (editLine.ai_sales_plan / Math.max(editLine.ai_baseline_dc, 1)) * 100
                  },
                  {
                    key: "unlinked_cash",
                    label: "Unlinked Cash Receipts",
                    amount_dc: toDisp(editLine.ai_unlinked_cash) ?? 0,
                    share_pct: (editLine.ai_unlinked_cash / Math.max(editLine.ai_baseline_dc, 1)) * 100
                  }
                ]}
              />
              <div style={{ marginTop: "0.55rem", fontSize: "0.82rem", color: "var(--app-text-muted)" }}>
                AI P10–P90 range:{" "}
                {fmtRange(toDisp(editLine.p10_dc), toDisp(editLine.p90_dc), displayCcy)}{" "}
                ({editLine.confidence_tier} confidence). Your adjustment is stored as a separate punctual
                value without overwriting the AI proposal.
              </div>
            </div>
          </>
        )}
        </div>
      </ObjectPageSection>

      {/* SECTION — Entity Sales Plan Context */}
      <ObjectPageSection id="sales_plan" titleText={`Entity Sales Plan Context (${salesPlanCount})`} titleTextLevel="H3">
        <div className="page-stack">

        <MessageStrip design="Information" hideCloseButton>
          These figures show the <strong>entity-wide monthly billing demand plan</strong> across all
          planned Sales Organizations (in EUR), not single-currency cash receipts. Most newly billed
          invoices are collected in cash 1–2 months later, and any Sales Organization without an active
          demand plan in the current dataset falls back to a 3-month trailing billing average.
        </MessageStrip>
        {salesPlanCount > 0 && (
          <p style={{ margin: 0, fontSize: "0.8rem", color: "var(--app-text-muted)" }}>
            Demo data · Snapshot as of {drilldown.sales_org_plan_detail[0]?.snapshot_date ?? "—"}
          </p>
        )}
        <div className="data-table-wrap">
          {salesPlanCount === 0 ? (
            <p style={{ color: "var(--app-text-muted)" }}>No sales-org demand plan breakdown stored for this cycle.</p>
          ) : (
            <table className="arcf-table compact-table">
              <thead>
                <tr>
                  <th>Sales Org</th>
                  <th>Billing Month</th>
                  <th className="num">Demand Plan (EUR)</th>
                  <th className="num">Plan-to-Billing Ratio</th>
                  <th className="num">Open Sales Orders (EUR)</th>
                  <th className="num">Unordered Sales Plan (EUR)</th>
                  <th>Plan Snapshot</th>
                </tr>
              </thead>
              <tbody>
                {drilldown.sales_org_plan_detail.map((row, idx) => (
                  <tr key={`${row.sales_org}-${row.horizon_k}-${idx}`}>
                    <td><strong>{row.sales_org}</strong></td>
                    <td><strong>{fmtMonth(row.issue_month)}</strong></td>
                    <td className="num">{fmtAmount(row.plan_eur, "EUR")}</td>
                    <td className="num">{row.alpha.toFixed(2)}×</td>
                    <td className="num">{fmtAmount(row.b_eur, "EUR")}</td>
                    <td className="num">{fmtAmount(row.forecast_c_eur, "EUR")}</td>
                    <td>
                      {row.snapshot_date ?? "—"}
                      {row.snapshot_age_days != null && (
                        <div style={{ fontSize: "0.78rem", color: "var(--app-text-muted)" }}>
                          {row.snapshot_age_days} days old
                        </div>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
        </div>
      </ObjectPageSection>

      {/* SECTION — Open Invoices — Top Accounts */}
      <ObjectPageSection id="top_accounts" titleText={`Open Invoices — Top Accounts (${topAccountsCount})`} titleTextLevel="H3">
        <div className="page-stack">
        <div className="data-table-wrap">
          {topAccountsCount === 0 ? (
            <p style={{ color: "var(--app-text-muted)" }}>
              No account-level open invoice snapshot cached for this currency/cycle.
            </p>
          ) : (
            <table className="arcf-table compact-table">
              <thead>
                <tr>
                  <th>Customer Account (KUNNR)</th>
                  <th>Source Layer</th>
                  <th className="num">Open Items</th>
                  <th className="num">Open Amount ({drilldown.currency})</th>
                  <th className="num">Open Amount (EUR)</th>
                  <th className="num">Share of Open AR</th>
                </tr>
              </thead>
              <tbody>
                {drilldown.open_item_accounts.map((item) => (
                  <tr key={`${item.layer}-${item.account_id}`}>
                    <td>
                      <strong>{item.account_id}</strong>
                      {item.account_name && (
                        <div style={{ fontSize: "0.78rem", color: "var(--app-text-muted)" }}>
                          {item.account_name}
                        </div>
                      )}
                    </td>
                    <td>Open Invoices</td>
                    <td className="num">{item.item_count.toLocaleString("en-GB")}</td>
                    <td className="num">{fmtAmount(item.open_amount_dc, drilldown.currency)}</td>
                    <td className="num">{fmtAmount(item.open_amount_eur, "EUR")}</td>
                    <td className="num">{fmtPct(item.share_of_layer_pct)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
        </div>
      </ObjectPageSection>

    </ObjectPage>
  );
}
