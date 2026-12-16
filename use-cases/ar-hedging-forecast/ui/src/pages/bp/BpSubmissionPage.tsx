import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router";
import {
  Bar,
  BusyIndicator,
  Button,
  Dialog,
  Input,
  Label,
  MessageStrip,
  ObjectStatus,
  TextArea,
  Title
} from "@ui5/webcomponents-react";

import { CurrencyAmountInput } from "../../components/CurrencyAmountInput";
import { DataSourceButton } from "../../components/DataSourceButton";
import { KpiCard } from "../../components/KpiCard";
import { WorkbenchPage } from "../../components/WorkbenchPage";
import { aiTotalSource } from "../../utils/dataSources";
import { ReportingCurrencySwitch } from "../../components/ReportingCurrencySwitch";
import { SourceDecompositionBar } from "../../components/SourceDecompositionBar";
import { SubmissionLinesTable } from "../../components/SubmissionLinesTable";
import { api } from "../../services/workbenchApi";
import { useUserSession } from "../../state/UserSessionContext";
import { useReportingCurrency } from "../../state/useReportingCurrency";
import type {
  ExcelConfirmItem,
  ExcelImportPreview,
  ExcelInvoicePostingRow,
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

/**
 * How an edit dialog shows the amounts of one line: in document currency, or in the reporting currency
 * when the switch is on and the line has a rate (`fx_rate_to_reporting`, the cycle-month rate from SAP TCURR).
 *
 * @param line         line being edited (null when no dialog is open).
 * @param inReporting  state of the "Show in EUR" switch.
 * @param reportingCcy reporting currency (REPORTING_CURRENCY of the API).
 * @returns `canSwitch` (the line is not already in the reporting currency), `available` (a rate exists),
 *          `active` (amounts are converted), `rate`, the display `currency` and `amount()` to convert a value.
 */
function dialogCurrencyView(line: SubmissionLine | null, inReporting: boolean, reportingCcy: string) {
  const rate = line?.fx_rate_to_reporting ?? null;
  const canSwitch = Boolean(line) && line?.currency !== reportingCcy;
  const available = canSwitch && rate !== null && rate > 0;
  const active = inReporting && available;
  return {
    canSwitch,
    available,
    active,
    rate,
    currency: active ? reportingCcy : line?.currency ?? reportingCcy,
    amount: (value: number | null | undefined): number | null =>
      value === null || value === undefined ? null : active ? value * (rate as number) : value
  };
}

/** Round a document-currency amount to cents before it is stored (EUR input divided by the rate has more decimals). */
function toCents(value: number): number {
  return Math.round(value * 100) / 100;
}

/** Invoice-posting rows of an Excel preview that differ from the stored BP value (the ones to apply). */
function changedInvoiceRows(preview: ExcelImportPreview | null): ExcelInvoicePostingRow[] {
  return (preview?.invoice_postings ?? []).filter((r) => r.changed);
}

export default function BpSubmissionPage() {
  const navigate = useNavigate();
  const {
    selectedCycle,
    reloadToken,
    notifications,
    refreshNotifications,
    refreshAll
  } = useUserSession();

  const [data, setData] = useState<SubmissionData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [onlyEdited, setOnlyEdited] = useState(false);

  // Adjust modal state. The amount is kept in document currency (what the API stores), null when empty.
  const [editLine, setEditLine] = useState<SubmissionLine | null>(null);
  const [editAmountDc, setEditAmountDc] = useState<number | null>(null);
  const [editReason, setEditReason] = useState("");
  const [saving, setSaving] = useState(false);

  // Invoice-posting edit modal state (open item exposure: expected invoice postings next month)
  const [invEditLine, setInvEditLine] = useState<SubmissionLine | null>(null);
  const [invEditAmountDc, setInvEditAmountDc] = useState<number | null>(null);
  const [invEditReason, setInvEditReason] = useState("");

  // "Show in EUR" switch of both edit dialogs (kept while the page is open).
  const reportingCcy = useReportingCurrency();
  const [dialogInReporting, setDialogInReporting] = useState(false);

  // Excel import modal state
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [importPreview, setImportPreview] = useState<ExcelImportPreview | null>(null);
  const [importReasons, setImportReasons] = useState<Record<string, string>>({});
  const [commonReason, setCommonReason] = useState("");
  const [invoiceReasons, setInvoiceReasons] = useState<Record<string, string>>({});

  // Quick reply to HM notification
  const [replyText, setReplyText] = useState("");

  const fetchSubmission = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getSubmission(selectedCycle);
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load submission");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void fetchSubmission();
  }, [selectedCycle, reloadToken]);

  const openAdjust = (line: SubmissionLine) => {
    setEditLine(line);
    // Exact value: saving it unchanged must not count as an edit.
    setEditAmountDc(line.bp_value_dc);
    setEditReason(line.bp_reason ?? "");
  };

  const handleSaveAdjust = async () => {
    if (!data || !editLine) return;
    const numeric = editAmountDc === null ? NaN : toCents(editAmountDc);
    if (!Number.isFinite(numeric) || numeric < 0) {
      setError("Please enter a valid non-negative forecast amount.");
      return;
    }
    if (editReason.trim().length < 5) {
      setError("A business reason (at least 5 characters) is mandatory when overriding the AI forecast.");
      return;
    }
    setSaving(true);
    setError(null);
    try {
      const updated = await api.editSubmissionLine(
        data.submission_id,
        editLine.currency,
        numeric,
        editReason.trim()
      );
      setData(updated);
      setEditLine(null);
      setToast(`Saved punctual adjustment for ${editLine.currency}. AI baseline preserved.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save adjustment");
    } finally {
      setSaving(false);
    }
  };

  const handleResetLine = async (currency: string) => {
    if (!data) return;
    setSaving(true);
    try {
      const updated = await api.resetSubmissionLine(data.submission_id, currency);
      setData(updated);
      setEditLine(null);
      setToast(`Reverted ${currency} back to the original AI forecast.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not revert line");
    } finally {
      setSaving(false);
    }
  };

  const openInvoiceEdit = (line: SubmissionLine) => {
    setInvEditLine(line);
    // Exact value (not rounded): saving it unchanged must not count as an edit needing a reason.
    setInvEditAmountDc(line.bp_invoices_dc);
    setInvEditReason(line.bp_invoices_reason ?? "");
  };

  /** Save the BP's expected invoice postings; a reason is required only when it differs from the AI value. */
  const handleSaveInvoices = async () => {
    if (!data || !invEditLine) return;
    const numeric = invEditAmountDc === null ? NaN : toCents(invEditAmountDc);
    if (!Number.isFinite(numeric) || numeric < 0) {
      setError("Please enter a valid non-negative amount of expected invoice postings.");
      return;
    }
    const differsFromAi =
      invEditLine.ai_invoices_dc === null || Math.abs(numeric - invEditLine.ai_invoices_dc) >= 0.01;
    if (differsFromAi && invEditReason.trim().length < 5) {
      setError("A reason (at least 5 characters) is mandatory when the expected invoice postings differ from the AI invoice forecast.");
      return;
    }
    setSaving(true);
    setError(null);
    try {
      const updated = await api.editSubmissionInvoices(
        data.submission_id,
        invEditLine.currency,
        numeric,
        invEditReason.trim()
      );
      setData(updated);
      setInvEditLine(null);
      setToast(`Saved expected invoice postings for ${invEditLine.currency}. Cash forecast unchanged.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save expected invoice postings");
    } finally {
      setSaving(false);
    }
  };

  const handleResetInvoices = async (currency: string) => {
    if (!data) return;
    setSaving(true);
    try {
      const updated = await api.resetSubmissionInvoices(data.submission_id, currency);
      setData(updated);
      setInvEditLine(null);
      setToast(`Reverted ${currency} expected invoice postings to the AI invoice forecast.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not revert expected invoice postings");
    } finally {
      setSaving(false);
    }
  };

  const handleUploadExcel = async (file: File) => {
    if (!data) return;
    setError(null);
    try {
      const preview = await api.previewBpExcelImport(data.submission_id, file);
      const invoiceRows = changedInvoiceRows(preview);
      // Nothing to apply only when neither the cash values nor the invoice postings changed.
      if (preview.changes.length === 0 && invoiceRows.length === 0) {
        setToast("Uploaded Excel matched current values — no changes detected.");
        return;
      }
      const initReasons: Record<string, string> = {};
      preview.changes.forEach((c) => {
        initReasons[c.currency] = c.existing_reason || "";
      });
      setImportReasons(initReasons);
      const initInvoiceReasons: Record<string, string> = {};
      invoiceRows.forEach((r) => {
        initInvoiceReasons[r.currency] = r.existing_reason || "";
      });
      setInvoiceReasons(initInvoiceReasons);
      setCommonReason("");
      setImportPreview(preview);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Excel import failed");
    }
  };

  const handleConfirmExcelImport = async () => {
    if (!data || !importPreview) return;
    // One item per currency: cash (settlement exposure) and/or invoice postings (open item exposure).
    const byCcy: Record<string, ExcelConfirmItem> = {};
    importPreview.changes.forEach((c) => {
      byCcy[c.currency] = {
        currency: c.currency,
        bp_value_dc: c.proposed_bp_dc,
        reason: (importReasons[c.currency] || commonReason).trim()
      };
    });
    const invoiceRows = changedInvoiceRows(importPreview);
    for (const r of invoiceRows) {
      const invReason = (invoiceReasons[r.currency] || commonReason).trim();
      if (r.requires_reason && invReason.length < 5) {
        setError(
          `Please provide a reason (≥ 5 chars) for the ${r.currency} expected invoice postings before applying.`
        );
        return;
      }
      byCcy[r.currency] = {
        ...(byCcy[r.currency] ?? { currency: r.currency }),
        bp_invoices_dc: r.bp_expected_invoices_dc,
        invoices_reason: invReason
      };
    }
    const items = Object.values(byCcy);
    const missing = importPreview.changes.find((c) => (byCcy[c.currency].reason ?? "").length < 5);
    if (missing) {
      setError(`Please provide a reason (≥ 5 chars) for ${missing.currency} before applying Excel changes.`);
      return;
    }
    setSaving(true);
    setError(null);
    try {
      const updated = await api.confirmBpExcelImport(data.submission_id, items);
      setData(updated);
      setImportPreview(null);
      setToast(
        `Applied ${importPreview.changes.length} cash adjustment(s) and ${invoiceRows.length} ` +
          "invoice-posting change(s) from Excel with recorded reasoning."
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not apply Excel import");
    } finally {
      setSaving(false);
    }
  };

  const handleSubmitForecast = async () => {
    if (!data) return;
    setSaving(true);
    setError(null);
    try {
      const updated = await api.submitForecast(data.submission_id);
      setData(updated);
      refreshAll();
      setToast(`Submitted version v${updated.version_no} for Hedge Manager consolidation.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Submission failed");
    } finally {
      setSaving(false);
    }
  };

  const handleStartRevision = async () => {
    if (!data) return;
    setSaving(true);
    setError(null);
    try {
      const created = await api.startRevision(data.submission_id);
      setData(created);
      refreshAll();
      setToast(`Opened Revision v${created.version_no} in Draft (v${created.version_no - 1} preserved for audit).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not start revision");
    } finally {
      setSaving(false);
    }
  };

  if (loading) return <BusyIndicator active className="content-loading" />;
  if (!data) {
    return (
      <div className="floorplan-fallback">
        <MessageStrip design="Negative" hideCloseButton>
          {error ?? "No forecast submission found for this cycle."}
        </MessageStrip>
      </div>
    );
  }

  const isEditable = data.status === "DRAFT";
  const isChangesRequested = data.status === "CHANGES_REQUESTED";
  // Unread reminders of this submission's cycle and company code only (a BP
  // with several company codes also receives the other codes' reminders).
  const unreadForCycle = notifications.filter(
    (n) =>
      !n.is_read &&
      n.origin_cycle === data.origin_cycle &&
      n.company_code === data.company_code
  );
  const visibleLines = onlyEdited
    ? data.lines.filter((l) => l.is_edited || l.invoices_is_edited)
    : data.lines;
  const importInvoiceRows = changedInvoiceRows(importPreview);

  // Live delta of the invoice-posting dialog against the AI invoice forecast (document currency).
  const invHasAmount = invEditAmountDc !== null && invEditAmountDc >= 0;
  const invLiveDelta =
    invEditLine && invHasAmount && invEditLine.ai_invoices_dc !== null
      ? (invEditAmountDc as number) - invEditLine.ai_invoices_dc
      : null;
  const invNeedsReason =
    Boolean(invEditLine) && invHasAmount && (invLiveDelta === null || Math.abs(invLiveDelta) >= 0.01);

  // Live delta of the adjust dialog, in document currency: the percentage and the band check do not
  // depend on the currency the dialog shows.
  const liveDelta = editLine && editAmountDc !== null ? editAmountDc - editLine.ai_baseline_dc : 0;
  const liveDeltaPct =
    editLine && editLine.ai_baseline_dc > 0 ? (liveDelta / editLine.ai_baseline_dc) * 100 : 0;
  const liveOutsideBand =
    editLine &&
    editAmountDc !== null &&
    ((editLine.p10_dc !== null && editAmountDc < editLine.p10_dc) ||
      (editLine.p90_dc !== null && editAmountDc > editLine.p90_dc));

  // Currency views of the two dialogs ("Show in EUR" switch).
  const editView = dialogCurrencyView(editLine, dialogInReporting, reportingCcy);
  const invView = dialogCurrencyView(invEditLine, dialogInReporting, reportingCcy);
  /** Switch row of an edit dialog: the switch and a note on the rate used. */
  const currencySwitchRow = (line: SubmissionLine, view: ReturnType<typeof dialogCurrencyView>) =>
    view.canSwitch ? (
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
        <span className="muted" style={{ fontSize: "0.78rem" }}>
          {view.active
            ? `Amounts in ${reportingCcy} at 1 ${line.currency} = ${(view.rate as number).toFixed(4)} ${reportingCcy} (rate of cycle ${data.origin_cycle}). Stored in ${line.currency}.`
            : `Amounts in ${line.currency} (document currency).`}
        </span>
        <ReportingCurrencySwitch
          currency={reportingCcy}
          checked={view.active}
          disabled={!view.available}
          tooltip={
            view.available
              ? `Exchange rate of cycle ${data.origin_cycle} (SAP rate tables)`
              : `No ${line.currency} to ${reportingCcy} rate for cycle ${data.origin_cycle}`
          }
          onChange={setDialogInReporting}
        />
      </div>
    ) : null;

  return (
    <WorkbenchPage
      wide
      title={`Forecast Submission — ${data.company_code} (BG ${data.bg})`}
      subtitle={
        <>
          Cycle <strong>{data.origin_cycle}</strong> · Cut-off {data.run?.cutoff_date} · Target Month{" "}
          <strong>{fmtMonth(data.lines[0]?.target_month)}</strong> · Version v{data.version_no} · Scope: AR Third-Party
        </>
      }
      snappedSummary={
        <>
          v{data.version_no} · BP {fmtAmount(data.summary.hedged_bp_eur, "EUR")} · Delta{" "}
          {fmtSignedAmount(data.summary.hedged_delta_eur, "EUR")}
        </>
      }
      status={<ObjectStatus state={statusState(data.status)}>{statusLabel(data.status)}</ObjectStatus>}
      actions={
        isChangesRequested ? (
          <Button design="Emphasized" disabled={saving} onClick={handleStartRevision}>
            Start Revision v{data.version_no + 1}
          </Button>
        ) : undefined
      }
      kpis={
        <>
        <KpiCard
          label="AI Baseline (6 Hedged FX)"
          ai
          labelAction={<DataSourceButton content={aiTotalSource(data.lines, true, data.run, data.origin_cycle)} />}
          value={fmtAmount(data.summary.hedged_ai_eur, "EUR")}
          subtitle={`All incl. EUR: ${fmtAmount(data.summary.total_ai_eur, "EUR")}`}
          accent="var(--app-brand)"
        />
        <KpiCard
          label="BP Forecast (6 Hedged FX)"
          value={fmtAmount(data.summary.hedged_bp_eur, "EUR")}
          subtitle={
            <>
              Delta vs AI:{" "}
              <span style={{ color: negativeDeltaColor(data.summary.hedged_delta_eur) }}>
                {fmtSignedAmount(data.summary.hedged_delta_eur, "EUR")}
              </span>
            </>
          }
          accent="var(--app-series-bp)"
        />
        <KpiCard
          label="Adjusted Currencies"
          value={`${data.summary.edited_count} / ${data.summary.total_count}`}
          subtitle="Original AI numbers remain immutable for audit"
        />
        <KpiCard
          label="Submission Status"
          value={statusLabel(data.status)}
          subtitle={`Version v${data.version_no} · ${data.version_history.length} total version(s)`}
        />
        </>
      }
    >
      {toast && (
        <MessageStrip design="Positive" onClose={() => setToast(null)}>
          {toast}
        </MessageStrip>
      )}
      {error && (
        <MessageStrip design="Negative" onClose={() => setError(null)}>
          {error}
        </MessageStrip>
      )}

      {data.status === "CLOSED_NOT_SUBMITTED" && (
        <MessageStrip design="Information" hideCloseButton>
          This cycle is closed: the bank receipts of {fmtMonth(data.lines[0]?.target_month)} are complete. The draft was
          never submitted, so it is kept as it was and can no longer be changed.
        </MessageStrip>
      )}

      {isChangesRequested && (
        <MessageStrip design="Negative" hideCloseButton>
          <strong>Hedge Manager requested revisions on v{data.version_no}:</strong>{" "}
          {data.review_comment || "Please review the flagged currencies and resubmit."} Use{" "}
          <strong>Start Revision v{data.version_no + 1}</strong> at the top of the page to open a new draft.
        </MessageStrip>
      )}

      {unreadForCycle.length > 0 && (
        <div className="surface-card" style={{ borderLeft: "4px solid var(--app-brand)" }}>
          <div className="surface-header" style={{ marginBottom: "0.4rem" }}>
            <Title level="H5">Hedge Manager Message ({unreadForCycle[0].kind})</Title>
            <span className="muted">From {unreadForCycle[0].sender_user}</span>
          </div>
          <p style={{ margin: "0 0 0.6rem" }}>{unreadForCycle[0].message}</p>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", alignItems: "center" }}>
            <Input
              placeholder="Optional reply to Hedge Manager..."
              value={replyText}
              onInput={(e) => setReplyText(e.target.value)}
              style={{ flex: "1 1 260px" }}
            />
            <Button
              design="Default"
              onClick={async () => {
                await api.readOrReplyNotification(
                  unreadForCycle[0].notification_id,
                  replyText || undefined
                );
                setReplyText("");
                await refreshNotifications();
                setToast("Notification acknowledged.");
              }}
            >
              {replyText.trim() ? "Send Reply & Mark Read" : "Mark as Read"}
            </Button>
          </div>
        </div>
      )}

      <div className="surface-card">
        <div className="surface-header">
          <div>
            <Title level="H5">AI-Prefilled Forecast Sheet (Currency × Month)</Title>
            <span className="muted">
              Review AI predictions or submit punctual currency adjustments with a mandatory reason.
            </span>
          </div>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", alignItems: "center" }}>
            <Button
              design={onlyEdited ? "Emphasized" : "Transparent"}
              onClick={() => setOnlyEdited((v) => !v)}
            >
              {onlyEdited ? "Showing Edited Only" : "Filter: Edited Only"}
            </Button>
            <Button
              icon="excel-attachment"
              onClick={() => api.downloadBpTemplate(data.submission_id, data.origin_cycle)}
            >
              Download Excel (.xlsx)
            </Button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".xlsx"
              style={{ display: "none" }}
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void handleUploadExcel(file);
                e.target.value = "";
              }}
            />
            <Button
              icon="upload"
              disabled={!isEditable}
              onClick={() => fileInputRef.current?.click()}
            >
              Upload Edited Excel
            </Button>
            {isEditable && (
              <Button
                design="Emphasized"
                icon="paper-plane"
                disabled={saving}
                onClick={handleSubmitForecast}
              >
                Submit Forecast
              </Button>
            )}
          </div>
        </div>

        <SubmissionLinesTable
          lines={visibleLines}
          isEditable={isEditable}
          onExplain={(ccy) => navigate(`/bp/review/${encodeURIComponent(ccy)}`)}
          explainMode="review"
          onAdjust={openAdjust}
          onEditInvoices={openInvoiceEdit}
        />
      </div>

      {/* Adjust Line Modal */}
      <Dialog
        open={Boolean(editLine)}
        onClose={() => setEditLine(null)}
        headerText={editLine ? `Adjust Forecast — ${editLine.currency} (${fmtMonth(editLine.target_month)})` : "Adjust"}
        style={{ width: "min(720px, 94vw)" }}
        footer={
          <Bar
            startContent={
              editLine?.is_edited ? (
                <Button
                  design="Negative"
                  disabled={saving}
                  onClick={() => void handleResetLine(editLine.currency)}
                >
                  Revert to AI
                </Button>
              ) : undefined
            }
            endContent={
              <div style={{ display: "flex", gap: "0.5rem" }}>
                <Button design="Transparent" onClick={() => setEditLine(null)}>
                  Cancel
                </Button>
                <Button
                  design="Emphasized"
                  disabled={saving || editReason.trim().length < 5}
                  onClick={() => void handleSaveAdjust()}
                >
                  Save Adjustment
                </Button>
              </div>
            }
          />
        }
      >
        {editLine && (
          <div className="page-stack" style={{ padding: "0.25rem 0" }}>
            {currencySwitchRow(editLine, editView)}
            <div className="surface-card" style={{ background: "var(--app-surface-muted)" }}>
              <div className="surface-header" style={{ marginBottom: "0.5rem" }}>
                <Title level="H6">Immutable AI Baseline Breakdown ({editView.currency})</Title>
                <strong>{fmtAmount(editView.amount(editLine.ai_baseline_dc), editView.currency)}</strong>
              </div>
              {/* Amounts in the shown currency; the shares are the same in both currencies. */}
              <SourceDecompositionBar
                compact
                currency={editView.currency}
                components={[
                  {
                    key: "open_invoices",
                    label: "Open Invoices",
                    amount_dc: editView.amount(editLine.ai_open_invoices) ?? 0,
                    share_pct: (editLine.ai_open_invoices / Math.max(editLine.ai_baseline_dc, 1)) * 100
                  },
                  {
                    key: "open_orders",
                    label: "Open Sales Orders",
                    amount_dc: editView.amount(editLine.ai_open_orders) ?? 0,
                    share_pct: (editLine.ai_open_orders / Math.max(editLine.ai_baseline_dc, 1)) * 100
                  },
                  {
                    key: "sales_plan",
                    label: "Sales Plan / Unordered Demand",
                    amount_dc: editView.amount(editLine.ai_sales_plan) ?? 0,
                    share_pct: (editLine.ai_sales_plan / Math.max(editLine.ai_baseline_dc, 1)) * 100
                  },
                  {
                    key: "unlinked_cash",
                    label: "Unlinked Cash Receipts",
                    amount_dc: editView.amount(editLine.ai_unlinked_cash) ?? 0,
                    share_pct: (editLine.ai_unlinked_cash / Math.max(editLine.ai_baseline_dc, 1)) * 100
                  }
                ]}
              />
              <div className="muted" style={{ marginTop: "0.55rem" }}>
                AI P10–P90 range:{" "}
                {fmtRange(editView.amount(editLine.p10_dc), editView.amount(editLine.p90_dc), editView.currency)}{" "}
                ({editLine.confidence_tier} confidence).
                Your adjustment is stored as a separate punctual value without overwriting the AI proposal.
              </div>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.85rem" }}>
              <div>
                <Label required>BP Punctual Forecast ({editView.currency})</Label>
                {/* key: a new line or a currency switch starts from the formatted stored value. */}
                <CurrencyAmountInput
                  key={`${editLine.sub_line_id}-${editView.active}`}
                  valueDc={editAmountDc}
                  onChangeDc={setEditAmountDc}
                  displayCurrency={editView.currency}
                  inReporting={editView.active}
                  rate={editView.rate}
                  accessibleName={`BP punctual forecast in ${editView.currency}`}
                />
              </div>
              <div>
                <Label>Live Delta vs AI Baseline</Label>
                {/* Red when the BP value is below the AI baseline. Both labels start at the same top line; the
                    value box below matches the amount box: 0.5rem down (0.25rem wrapper margin of
                    CurrencyAmountInput + the 4 px top margin UI5 puts on an input), the UI5 element height, and
                    the text centred, so the delta reads on the same line as the typed amount. */}
                <div
                  style={{
                    marginTop: "0.5rem",
                    height: "var(--sapElement_Height, 2.25rem)",
                    display: "flex",
                    alignItems: "center",
                    fontWeight: 700,
                    fontSize: "1rem",
                    color: negativeDeltaColor(liveDelta)
                  }}
                >
                  {fmtSignedAmount(editView.amount(liveDelta), editView.currency)} ({fmtPct(liveDeltaPct, true)})
                </div>
              </div>
            </div>

            {liveOutsideBand && (
              <MessageStrip design="Critical" hideCloseButton>
                This punctual adjustment lies outside the AI P10–P90 range and will surface a
                high-risk review alert for the Hedge Manager.
              </MessageStrip>
            )}

            <div>
              <Label required>Mandatory Business Reason (visible to Hedge Manager & Auditor) - min 5 characters</Label>
              <TextArea
                rows={3}
                placeholder="Explain what commercial or customer-payment event justifies departing from the AI forecast..."
                value={editReason}
                onInput={(e) => setEditReason(e.target.value)}
                style={{ width: "100%", marginTop: "0.25rem" }}
              />
            </div>
          </div>
        )}
      </Dialog>

      {/* Invoice-posting modal: open item exposure, expected invoice postings next month */}
      <Dialog
        open={Boolean(invEditLine)}
        onClose={() => setInvEditLine(null)}
        headerText={
          invEditLine
            ? `Expected Invoice Postings — ${invEditLine.currency} (${fmtMonth(invEditLine.target_month)})`
            : "Expected Invoice Postings"
        }
        style={{ width: "min(620px, 94vw)" }}
        footer={
          <Bar
            startContent={
              invEditLine?.invoices_is_edited ? (
                <Button
                  design="Negative"
                  disabled={saving}
                  onClick={() => void handleResetInvoices(invEditLine.currency)}
                >
                  Revert to AI
                </Button>
              ) : undefined
            }
            endContent={
              <div style={{ display: "flex", gap: "0.5rem" }}>
                <Button design="Transparent" onClick={() => setInvEditLine(null)}>
                  Cancel
                </Button>
                <Button
                  design="Emphasized"
                  disabled={saving || !invHasAmount || (invNeedsReason && invEditReason.trim().length < 5)}
                  onClick={() => void handleSaveInvoices()}
                >
                  Save Invoice Postings
                </Button>
              </div>
            }
          />
        }
      >
        {invEditLine && (
          <div className="page-stack" style={{ padding: "0.25rem 0" }}>
            <MessageStrip design="Information" hideCloseButton>
              Open item exposure: third-party invoices you expect to post next month. This value goes to
              Treasury as the expected invoice postings and does not change the cash forecast (settlement exposure).
            </MessageStrip>
            {currencySwitchRow(invEditLine, invView)}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.85rem" }}>
              <div>
                <Label>AI Invoice Postings Forecast ({invView.currency})</Label>
                <div style={{ marginTop: "0.45rem", fontWeight: 700 }}>
                  {invEditLine.ai_invoices_dc === null
                    ? "Not available for this run"
                    : fmtAmount(invView.amount(invEditLine.ai_invoices_dc), invView.currency)}
                </div>
                {(invEditLine.inv_p10_dc != null || invEditLine.inv_p90_dc != null) && (
                  <div className="muted" style={{ fontSize: "0.78rem", marginTop: "0.2rem" }}>
                    AI P10–P90 range:{" "}
                    {fmtRange(invView.amount(invEditLine.inv_p10_dc), invView.amount(invEditLine.inv_p90_dc), invView.currency)}
                  </div>
                )}
              </div>
              <div>
                <Label>Live Delta vs AI Invoice Postings</Label>
                {/* Red when the BP value is below the AI value. */}
                <div
                  style={{
                    marginTop: "0.45rem",
                    fontWeight: 700,
                    color: negativeDeltaColor(invLiveDelta)
                  }}
                >
                  {invLiveDelta === null ? "—" : fmtSignedAmount(invView.amount(invLiveDelta), invView.currency)}
                </div>
              </div>
            </div>
            <div>
              <Label required>BP Expected Invoice Postings ({invView.currency})</Label>
              <CurrencyAmountInput
                key={`${invEditLine.sub_line_id}-${invView.active}`}
                valueDc={invEditAmountDc}
                onChangeDc={setInvEditAmountDc}
                displayCurrency={invView.currency}
                inReporting={invView.active}
                rate={invView.rate}
                accessibleName={`BP expected invoice postings in ${invView.currency}`}
              />
            </div>
            <div>
              <Label required={invNeedsReason}>
                Business Reason {invNeedsReason ? "(mandatory: differs from AI) - min 5 characters" : "(optional)"}
              </Label>
              <TextArea
                rows={3}
                placeholder="Explain which orders, tenders or billing events change next month's invoice postings..."
                value={invEditReason}
                onInput={(e) => setInvEditReason(e.target.value)}
                style={{ width: "100%", marginTop: "0.25rem" }}
              />
            </div>
          </div>
        )}
      </Dialog>

      {/* Excel Import Confirmation Modal */}
      <Dialog
        open={Boolean(importPreview)}
        onClose={() => setImportPreview(null)}
        headerText="Confirm Excel Import — Mandatory Reasoning"
        style={{ width: "min(820px, 94vw)" }}
        footer={
          <Bar
            endContent={
              <div style={{ display: "flex", gap: "0.5rem" }}>
                <Button design="Transparent" onClick={() => setImportPreview(null)}>
                  Cancel
                </Button>
                <Button
                  design="Emphasized"
                  disabled={saving}
                  onClick={() => void handleConfirmExcelImport()}
                >
                  Apply {(importPreview?.changes.length ?? 0) + importInvoiceRows.length} Change(s)
                </Button>
              </div>
            }
          />
        }
      >
        {importPreview && (
          <div className="page-stack" style={{ padding: "0.25rem 0" }}>
            <MessageStrip design="Information" hideCloseButton>
              Your Excel template was parsed without changing its format. Provide a mandatory business
              reason for the modified currency rows below before saving.
            </MessageStrip>
            <div>
              <Label>Optional shared reason (applied to any row without an individual reason)</Label>
              <Input
                value={commonReason}
                onInput={(e) => setCommonReason(e.target.value)}
                placeholder="e.g. Updated month-end distributor settlement schedule..."
                style={{ width: "100%", marginTop: "0.25rem" }}
              />
            </div>
            {importPreview.changes.length > 0 && (
            <div className="data-table-wrap">
              <Title level="H6">Settlement exposure — cash receipts next month</Title>
              <table className="arcf-table">
                <thead>
                  <tr>
                    <th>CCY</th>
                    <th className="num">AI Baseline</th>
                    <th className="num">Excel Value</th>
                    <th className="num">Delta vs AI</th>
                    <th>Reason (Mandatory)</th>
                  </tr>
                </thead>
                <tbody>
                  {importPreview.changes.map((c) => (
                    <tr key={c.currency}>
                      <td><strong>{c.currency}</strong></td>
                      <td className="num">{fmtAmount(c.ai_baseline_dc, c.currency)}</td>
                      <td className="num">{fmtAmount(c.proposed_bp_dc, c.currency)}</td>
                      <td className="num" style={{ color: negativeDeltaColor(c.delta_vs_ai_dc) }}>
                        {fmtSignedAmount(c.delta_vs_ai_dc, c.currency)} ({fmtPct(c.delta_vs_ai_pct, true)})
                      </td>
                      <td>
                        <Input
                          value={importReasons[c.currency] ?? ""}
                          placeholder="Reason for this currency..."
                          onInput={(e) =>
                            setImportReasons((prev) => ({
                              ...prev,
                              [c.currency]: e.target.value
                            }))
                          }
                          style={{ width: "100%" }}
                        />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            )}
            {importInvoiceRows.length > 0 && (
              <div className="data-table-wrap">
                <Title level="H6">Open item exposure — expected invoice postings next month</Title>
                <table className="arcf-table">
                  <thead>
                    <tr>
                      <th>CCY</th>
                      <th className="num">AI Invoice Postings</th>
                      <th className="num">Current BP Value</th>
                      <th className="num">Excel Value</th>
                      <th>Reason</th>
                    </tr>
                  </thead>
                  <tbody>
                    {importInvoiceRows.map((r) => (
                      <tr key={`inv-${r.currency}`}>
                        <td><strong>{r.currency}</strong></td>
                        <td className="num">
                          {r.ai_invoices_dc === null ? "—" : fmtAmount(r.ai_invoices_dc, r.currency)}
                        </td>
                        <td className="num">
                          {r.current_bp_invoices_dc === null ? "—" : fmtAmount(r.current_bp_invoices_dc, r.currency)}
                        </td>
                        <td className="num">{fmtAmount(r.bp_expected_invoices_dc, r.currency)}</td>
                        <td>
                          <Input
                            value={invoiceReasons[r.currency] ?? ""}
                            placeholder={r.requires_reason ? "Reason (mandatory: differs from AI)..." : "Optional (equals AI)"}
                            onInput={(e) =>
                              setInvoiceReasons((prev) => ({
                                ...prev,
                                [r.currency]: e.target.value
                              }))
                            }
                            style={{ width: "100%" }}
                          />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {importPreview.warnings.length > 0 && (
              <MessageStrip design="Critical" hideCloseButton>
                {importPreview.warnings.join(" ")}
              </MessageStrip>
            )}
          </div>
        )}
      </Dialog>

    </WorkbenchPage>
  );
}
