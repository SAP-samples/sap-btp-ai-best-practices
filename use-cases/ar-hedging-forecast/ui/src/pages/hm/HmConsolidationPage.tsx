import { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router";
import {
  Bar as Ui5Bar,
  BusyIndicator,
  Button,
  CheckBox,
  Dialog,
  Label,
  MessageStrip,
  ObjectStatus,
  TextArea,
  Title
} from "@ui5/webcomponents-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";

import { CurrencyDrilldownDialog } from "../../components/CurrencyDrilldownDialog";
import { SubmissionLinesTable } from "../../components/SubmissionLinesTable";
import { DataSourceButton } from "../../components/DataSourceButton";
import { KpiCard } from "../../components/KpiCard";
import { WorkbenchPage } from "../../components/WorkbenchPage";
import { aiTotalSource } from "../../utils/dataSources";
import { aiLegendFormatter } from "../../components/AiLabel";
import { api } from "../../services/workbenchApi";
import { useUserSession } from "../../state/UserSessionContext";
import type { ConsolidationData, SubmissionData } from "../../types/workbench";
import {
  fmtAmount,
  fmtCompact,
  fmtMonth,
  fmtPct,
  fmtSignedAmount,
  negativeDeltaColor,
  fmtTimestamp,
  statusLabel,
  statusState
} from "../../utils/format";

export default function HmConsolidationPage() {
  const { companyCode } = useParams<{ companyCode?: string }>();
  const navigate = useNavigate();
  const { selectedCycle, reloadToken, refreshAll } = useUserSession();

  const [overview, setOverview] = useState<ConsolidationData | null>(null);
  const [detail, setDetail] = useState<SubmissionData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Modals
  const [drillCcy, setDrillCcy] = useState<string | null>(null);
  const [nudgeTarget, setNudgeTarget] = useState<{ companyCode: string; submissionId: string } | null>(null);
  const [nudgeText, setNudgeText] = useState(
    "Please review your AR forecast adjustments and submit before Treasury cut-off."
  );
  const [rejectOpen, setRejectOpen] = useState(false);
  const [rejectComment, setRejectComment] = useState("");
  const [flaggedCcys, setFlaggedCcys] = useState<string[]>([]);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const ov = await api.getConsolidation(selectedCycle);
      setOverview(ov);
      const targetCo = companyCode || ov.entities[0]?.company_code;
      if (targetCo && companyCode) {
        const det = await api.getConsolidationDetail(selectedCycle, targetCo);
        setDetail(det);
      } else {
        setDetail(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load consolidation data");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadData();
  }, [selectedCycle, companyCode, reloadToken]);

  const handleSendNudge = async () => {
    if (!nudgeTarget) return;
    setBusy(true);
    try {
      await api.sendNudge(selectedCycle, nudgeTarget.companyCode, nudgeText, nudgeTarget.submissionId);
      setNudgeTarget(null);
      setToast(`Completion reminder sent to Business Partner (${nudgeTarget.companyCode}).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to send nudge");
    } finally {
      setBusy(false);
    }
  };

  const handleReject = async () => {
    if (!detail) return;
    if (rejectComment.trim().length < 5) {
      setError("Please provide a clear explanation (≥ 5 characters) when returning a forecast to the BP.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const updated = await api.rejectSubmission(detail.submission_id, rejectComment.trim(), flaggedCcys);
      setDetail(updated);
      setRejectOpen(false);
      setRejectComment("");
      setFlaggedCcys([]);
      refreshAll();
      setToast("Submission returned to Business Partner with your comment. Original values preserved.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to reject submission");
    } finally {
      setBusy(false);
    }
  };

  const handleApprove = async (submissionId: string) => {
    setBusy(true);
    setError(null);
    try {
      await api.approveSubmission(submissionId);
      refreshAll();
      await loadData();
      setToast("Forecast approved and frozen into an immutable Treasury snapshot.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Approval failed");
    } finally {
      setBusy(false);
    }
  };

  const handleExport = async (approvalId: string, format: "xlsx" | "csv") => {
    setBusy(true);
    setError(null);
    try {
      await api.exportTreasuryPackage(approvalId, format, selectedCycle);
      refreshAll();
      await loadData();
      setToast(`Exported immutable Treasury hand-off package (${format.toUpperCase()}).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Export failed");
    } finally {
      setBusy(false);
    }
  };

  const handleAcknowledge = async (approvalId: string) => {
    setBusy(true);
    setError(null);
    try {
      await api.acknowledgeApproval(approvalId);
      refreshAll();
      await loadData();
      setToast("Treasury execution receipt acknowledged (final immutable state).");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Acknowledge failed");
    } finally {
      setBusy(false);
    }
  };

  if (loading) return <BusyIndicator active className="content-loading" />;
  if (error && !overview) {
    return (
      <div className="floorplan-fallback">
        <MessageStrip design="Negative" hideCloseButton>
          {error}
        </MessageStrip>
      </div>
    );
  }
  if (!overview) return null;

  // ---------------------------------------------------------------------------
  // Entity Detail View (/hm/consolidation/:companyCode)
  // ---------------------------------------------------------------------------
  if (companyCode && detail) {
    const ap = detail.approval;
    const canReview = detail.status === "SUBMITTED";
    return (
            <WorkbenchPage
        wide
        title={<>Submission Detail — {detail.company_code} (BG {detail.bg}) · Cycle {detail.origin_cycle}</>}
        subtitle={<>Version v{detail.version_no} · Owner: {detail.owner_user} · Target Month{" "}
              <strong>{fmtMonth(detail.lines[0]?.target_month)}</strong> · Hedge Manager cannot overwrite BP numbers directly.</>}
        breadcrumbs={<><Button
              design="Transparent"
              icon="nav-back"
              onClick={() => navigate("/hm/consolidation")}
            >
              Back to Consolidation Overview
            </Button></>}
        status={<><ObjectStatus state={statusState(detail.status)}>{statusLabel(detail.status)}</ObjectStatus></>}
        kpis={<><KpiCard
            label="AI Baseline (6 Hedged FX)"
            ai
            labelAction={<DataSourceButton content={aiTotalSource(detail.lines, true, detail.run, detail.origin_cycle)} />}
            value={fmtAmount(detail.summary.hedged_ai_eur, "EUR")}
            subtitle={`All incl. EUR: ${fmtAmount(detail.summary.total_ai_eur, "EUR")}`}
          />
          <KpiCard
            label="BP Proposed (6 Hedged FX)"
            value={fmtAmount(detail.summary.hedged_bp_eur, "EUR")}
            subtitle={
              <>
                Net delta:{" "}
                <span style={{ color: negativeDeltaColor(detail.summary.hedged_delta_eur) }}>
                  {fmtSignedAmount(detail.summary.hedged_delta_eur, "EUR")}
                </span>
              </>
            }
            accent="var(--app-series-bp)"
          />
          <KpiCard
            label="Edited Currency Lines"
            value={`${detail.summary.edited_count} / ${detail.summary.total_count}`}
            subtitle="All edits require logged BP reasoning"
          />
          <KpiCard
            label="Version History"
            value={`v${detail.version_no} (${detail.version_history.length} total)`}
            subtitle={detail.submitted_at ? `Submitted ${fmtTimestamp(detail.submitted_at)}` : "Not yet submitted"}
          /></>}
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

        

        {/* Review Action Bar */}
        <div className="surface-card">
          <div className="surface-header" style={{ marginBottom: 0 }}>
            <div>
              <Title level="H5">Hedge Manager Review Actions</Title>
              <span className="muted">
                Approve to freeze an immutable Treasury hand-off package, or return to BP with feedback.
              </span>
            </div>
            <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
              <Button
                icon="email"
                onClick={() =>
                  setNudgeTarget({
                    companyCode: detail.company_code,
                    submissionId: detail.submission_id
                  })
                }
              >
                Send Nudge to BP
              </Button>
              <Button
                design="Negative"
                icon="undo"
                disabled={!canReview || busy}
                onClick={() => setRejectOpen(true)}
              >
                Reject & Request Revision
              </Button>
              <Button
                design="Emphasized"
                icon="accept"
                disabled={!canReview || busy}
                onClick={() => void handleApprove(detail.submission_id)}
              >
                Approve for Treasury
              </Button>
            </div>
          </div>
        </div>

        {/* Immutable Approval -> Export -> Acknowledge Stepper */}
        {ap && (
          <div className="surface-card" style={{ borderLeft: "4px solid var(--app-positive)" }}>
            <div className="surface-header">
              <div>
                <Title level="H5">Treasury Hand-off Package ({ap.approval_id.slice(0, 8)})</Title>
                <span className="muted">
                  Immutable sequence: each state is permanent once reached. Approved by {ap.approved_by} at{" "}
                  {fmtTimestamp(ap.approved_at)}.
                </span>
              </div>
              <div className="stepper">
                <span className="step-pill done">1. Approved</span>
                <span>→</span>
                <span className={`step-pill ${ap.status === "EXPORTED" || ap.status === "ACKNOWLEDGED" ? "done" : ""}`}>
                  2. Exported
                </span>
                <span>→</span>
                <span className={`step-pill ${ap.status === "ACKNOWLEDGED" ? "done" : ""}`}>
                  3. Acknowledged
                </span>
              </div>
            </div>
            <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap" }}>
              <Button
                design="Emphasized"
                icon="excel-attachment"
                disabled={busy}
                onClick={() => void handleExport(ap.approval_id, "xlsx")}
              >
                Export Treasury Excel (.xlsx)
              </Button>
              <Button
                design="Default"
                icon="download"
                disabled={busy}
                onClick={() => void handleExport(ap.approval_id, "csv")}
              >
                Export Treasury CSV (.csv)
              </Button>
              <Button
                design="Positive"
                icon="complete"
                disabled={ap.status !== "EXPORTED" || busy}
                onClick={() => void handleAcknowledge(ap.approval_id)}
              >
                Confirm Treasury Acknowledged
              </Button>
            </div>
          </div>
        )}

        {/* Per-currency Comparison Table */}
        <div className="surface-card">
          <div className="surface-header">
            <Title level="H5">
              Currency-Level Comparison (AI vs BP): cash receipts and invoice postings
            </Title>
          </div>
          {/* Same compact table as the BP sees, read-only: only the Explain button. */}
          <SubmissionLinesTable
            lines={detail.lines}
            isEditable={false}
            onExplain={setDrillCcy}
            prefilledLabel="AI Accepted"
          />
        </div>

        {/* Version History */}
        <div className="surface-card">
          <Title level="H5" style={{ marginBottom: "0.65rem" }}>
            Submission Version History (Immutable Snapshots)
          </Title>
          <div className="data-table-wrap">
            <table className="arcf-table">
              <thead>
                <tr>
                  <th>Version</th>
                  <th>Status</th>
                  <th>Submitted At</th>
                  <th>Reviewed By</th>
                  <th>Review Comment</th>
                </tr>
              </thead>
              <tbody>
                {detail.version_history.map((v) => (
                  <tr key={v.submission_id}>
                    <td><strong>v{v.version_no}</strong> {v.is_current && "(Current)"}</td>
                    <td>
                      <ObjectStatus state={statusState(v.status)}>{statusLabel(v.status)}</ObjectStatus>
                    </td>
                    <td>{fmtTimestamp(v.submitted_at)}</td>
                    <td>{v.reviewed_by ?? "—"}</td>
                    <td>{v.review_comment ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Reject Modal */}
        <Dialog
          open={rejectOpen}
          onClose={() => setRejectOpen(false)}
          headerText={`Reject & Return Forecast to BP (${detail.company_code} v${detail.version_no})`}
          style={{ width: "min(560px, 94vw)" }}
          footer={
            <Ui5Bar
              endContent={
                <div style={{ display: "flex", gap: "0.5rem" }}>
                  <Button design="Transparent" onClick={() => setRejectOpen(false)}>
                    Cancel
                  </Button>
                  <Button
                    design="Negative"
                    disabled={busy || rejectComment.trim().length < 5}
                    onClick={() => void handleReject()}
                  >
                    Return to Business Partner
                  </Button>
                </div>
              }
            />
          }
        >
          <div className="page-stack" style={{ padding: "0.25rem 0" }}>
            <MessageStrip design="Critical" hideCloseButton>
              Returning this submission notifies the Business Partner and requires them to open a new
              revision (v{detail.version_no + 1}). Previous values remain preserved for audit.
            </MessageStrip>
            <div>
              <Label>Flag Specific Currencies (Optional)</Label>
              <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginTop: "0.3rem" }}>
                {detail.lines.map((ln) => (
                  <CheckBox
                    key={ln.currency}
                    text={ln.currency}
                    checked={flaggedCcys.includes(ln.currency)}
                    onChange={(e) => {
                      const on = e.target.checked;
                      setFlaggedCcys((prev) =>
                        on ? [...prev, ln.currency] : prev.filter((c) => c !== ln.currency)
                      );
                    }}
                  />
                ))}
              </div>
            </div>
            <div>
              <Label required>Mandatory Reasoning / Requested Changes</Label>
              <TextArea
                rows={4}
                placeholder="Explain which currency assumptions need revision or supporting evidence..."
                value={rejectComment}
                onInput={(e) => setRejectComment(e.target.value)}
                style={{ width: "100%", marginTop: "0.3rem" }}
              />
            </div>
          </div>
        </Dialog>

        <CurrencyDrilldownDialog
          open={Boolean(drillCcy)}
          cycle={detail.origin_cycle}
          currency={drillCcy}
          entryContext={{ entry_source: "hm_consolidation_review" }}
          onClose={() => setDrillCcy(null)}
        />
      </WorkbenchPage>
    );
  }

  // ---------------------------------------------------------------------------
  // Consolidation Overview (/hm/consolidation)
  // ---------------------------------------------------------------------------
  const chartData = overview.currency_comparison
    .filter((c) => c.is_hedged_fx)
    .map((c) => ({
      currency: c.currency,
      "AI Forecast (EUR)": c.ai_eur,
      "BP Forecast (EUR)": c.bp_eur
    }));

  return (
        <WorkbenchPage
      wide
      title={<>Treasury Consolidation & Approval — Cycle {overview.cycle}</>}
      subtitle={<>{overview.review_summary}</>}
      status={<>{overview.approval && (
          <ObjectStatus state={statusState(overview.approval.status)}>
            Treasury Package: {statusLabel(overview.approval.status)}
          </ObjectStatus>
        )}</>}
      kpis={<><KpiCard
          label="Submitted Entities"
          value={`${overview.submitted_count} / ${overview.total_entities}`}
          subtitle={`${overview.pending_count} pending BP completion`}
          accent={overview.pending_count === 0 ? "var(--app-positive)" : "var(--app-critical)"}
        />
        <KpiCard
          label="Consolidated Hedged FX (AI)"
          ai
          value={fmtAmount(
            overview.entities.reduce((s, e) => s + e.hedged_ai_eur, 0),
            "EUR"
          )}
          subtitle="6 hedged currencies in EUR equivalent"
          accent="var(--app-brand)"
        />
        <KpiCard
          label="Consolidated Hedged FX (BP)"
          value={fmtAmount(
            overview.entities.reduce((s, e) => s + e.hedged_bp_eur, 0),
            "EUR"
          )}
          subtitle={
            <>
              Net delta:{" "}
              <span style={{ color: negativeDeltaColor(overview.entities.reduce((s, e) => s + e.hedged_delta_eur, 0)) }}>
                {fmtSignedAmount(
                  overview.entities.reduce((s, e) => s + e.hedged_delta_eur, 0),
                  "EUR"
                )}
              </span>
            </>
          }
          accent="var(--app-series-bp)"
        />
        <KpiCard
          label="Active Review Alerts"
          value={String(overview.alerts.length)}
          subtitle={`${overview.alerts.filter((a) => a.severity === "HIGH").length} High severity`}
        /></>}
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

      

      {/* Entity Completion Matrix */}
      <div className="surface-card">
        <div className="surface-header">
          <div>
            <Title level="H5">Business Partner Submissions (Submitted vs Pending)</Title>
            <span className="muted">
              Multi-entity consolidation table — click Inspect Detail to review overrides, reject, or approve for Treasury.
            </span>
          </div>
        </div>
        <div className="data-table-wrap">
          <table className="arcf-table">
            <thead>
              <tr>
                <th>Entity</th>
                <th>BG</th>
                <th>Version</th>
                <th>Status</th>
                <th className="num">Edited Lines</th>
                <th className="num">AI Hedged FX (EUR)</th>
                <th className="num">BP Hedged FX (EUR)</th>
                <th className="num">Net Delta (EUR)</th>
                <th>Key Override Reasons</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {overview.entities.map((ent) => (
                <tr key={ent.submission_id}>
                  <td><strong>{ent.company_code}</strong></td>
                  <td>{ent.bg}</td>
                  <td>v{ent.version_no}</td>
                  <td>
                    <ObjectStatus state={statusState(ent.status)}>{statusLabel(ent.status)}</ObjectStatus>
                  </td>
                  <td className="num">{ent.edited_count} / {ent.total_count}</td>
                  <td className="num">{fmtAmount(ent.hedged_ai_eur, "EUR")}</td>
                  <td className="num"><strong>{fmtAmount(ent.hedged_bp_eur, "EUR")}</strong></td>
                  <td className="num" style={{ color: negativeDeltaColor(ent.hedged_delta_eur) }}>
                    {fmtSignedAmount(ent.hedged_delta_eur, "EUR")}
                  </td>
                  <td style={{ maxWidth: "260px" }}>
                    {ent.edited_reasons.length === 0 ? (
                      <span className="muted">Aligned with AI</span>
                    ) : (
                      ent.edited_reasons.map((r) => (
                        <div key={r.currency} style={{ fontSize: "0.78rem" }}>
                          <strong>{r.currency}</strong>{" "}
                          <span style={{ color: negativeDeltaColor(r.delta_pct, 0.05) }}>({fmtPct(r.delta_pct, true)})</span>:{" "}
                          {r.reason.slice(0, 60)}
                        </div>
                      ))
                    )}
                  </td>
                  <td style={{ whiteSpace: "nowrap" }}>
                    <div style={{ display: "flex", gap: "0.4rem" }}>
                      <Button
                        design="Emphasized"
                        onClick={() => navigate(`/hm/consolidation/${ent.company_code}`)}
                      >
                        Inspect Detail
                      </Button>
                      <Button
                        design="Default"
                        icon="email"
                        onClick={() =>
                          setNudgeTarget({
                            companyCode: ent.company_code,
                            submissionId: ent.submission_id
                          })
                        }
                      >
                        Nudge
                      </Button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Consolidated Currency Bar Chart */}
      <div className="surface-card">
        <div className="surface-header">
          <Title level="H5">Consolidated Exposure by Currency — AI vs BP (6 Hedged FX in EUR)</Title>
        </div>
        <div style={{ width: "100%", height: 290 }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 20, left: 6, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--app-border)" />
              <XAxis dataKey="currency" />
              <YAxis tickFormatter={(v: number) => fmtCompact(v, "EUR")} width={78} />
              <Tooltip formatter={(val: unknown) => fmtAmount(Number(val), "EUR")} />
              <Legend formatter={aiLegendFormatter} />
              <Bar dataKey="AI Forecast (EUR)" fill="var(--app-brand)" radius={[4, 4, 0, 0]} />
              <Bar dataKey="BP Forecast (EUR)" fill="var(--app-series-bp)" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Nudge Modal */}
      <Dialog
        open={Boolean(nudgeTarget)}
        onClose={() => setNudgeTarget(null)}
        headerText={`Send Notification to BP — ${nudgeTarget?.companyCode ?? ""}`}
        style={{ width: "min(500px, 94vw)" }}
        footer={
          <Ui5Bar
            endContent={
              <div style={{ display: "flex", gap: "0.5rem" }}>
                <Button design="Transparent" onClick={() => setNudgeTarget(null)}>
                  Cancel
                </Button>
                <Button design="Emphasized" disabled={busy} onClick={() => void handleSendNudge()}>
                  Send Reminder
                </Button>
              </div>
            }
          />
        }
      >
        <div style={{ padding: "0.25rem 0" }}>
          <Label required>Message to Business Partner</Label>
          <TextArea
            rows={4}
            value={nudgeText}
            onInput={(e) => setNudgeText(e.target.value)}
            style={{ width: "100%", marginTop: "0.3rem" }}
          />
        </div>
      </Dialog>
    </WorkbenchPage>
  );
}
