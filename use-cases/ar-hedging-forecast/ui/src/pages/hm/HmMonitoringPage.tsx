import { useEffect, useState } from "react";
import { useNavigate } from "react-router";
import {
  Bar,
  BusyIndicator,
  Button,
  CheckBox,
  Dialog,
  Input,
  Label,
  MessageStrip,
  ObjectStatus,
  Option,
  ProgressIndicator,
  SegmentedButton,
  SegmentedButtonItem,
  Select,
  TextArea,
  Title
} from "@ui5/webcomponents-react";

import { CurrencyDrilldownDialog } from "../../components/CurrencyDrilldownDialog";
import { ForecastEffectivenessChart, HISTORICAL_BP_NOTE, INVOICE_BP_NOTE } from "../../components/ForecastEffectivenessChart";
import { ForecastTrendChart } from "../../components/ForecastTrendChart";
import { KpiCard } from "../../components/KpiCard";
import { WorkbenchPage } from "../../components/WorkbenchPage";
import { RiskAlertsTable } from "../../components/RiskAlertsTable";
import { ReportingCurrencySwitch } from "../../components/ReportingCurrencySwitch";
import { api } from "../../services/workbenchApi";
import { useUserSession } from "../../state/UserSessionContext";
import { useChartReportingCurrency } from "../../state/useChartReportingCurrency";
import { useReportingCurrency } from "../../state/useReportingCurrency";
import type {
  DrilldownEntryContext,
  MonitoringData,
  RecalcJobStatus,
  RiskAlert
} from "../../types/workbench";
import {
  accuracyDotColor,
  confidenceState,
  fmtAmount,
  fmtCompact,
  fmtPct,
  fmtSignedAmount,
  negativeDeltaColor,
  statusLabel,
  statusState,
  nettedErrorsText
} from "../../utils/format";

export default function HmMonitoringPage() {
  const navigate = useNavigate();
  const { selectedCycle, reloadToken, refreshAll } = useUserSession();

  const [segment, setSegment] = useState<"hedged_fx" | "all_incl_eur">("hedged_fx");
  const [data, setData] = useState<MonitoringData | null>(null);
  const [selectedScope, setSelectedScope] = useState<string>("PORTFOLIO");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  // Drill-down modal
  const [drillCcy, setDrillCcy] = useState<string | null>(null);
  const [drillContext, setDrillContext] = useState<DrilldownEntryContext | null>(null);

  // Nudge modal
  const [nudgeAlert, setNudgeAlert] = useState<RiskAlert | null>(null);
  const [nudgeMessage, setNudgeMessage] = useState(
    "Please review and submit your AR cash forecast before the Treasury hedging cut-off."
  );

  // Recalculate AI Forecast modal
  const [recalcOpen, setRecalcOpen] = useState(false);
  const [recalcMode, setRecalcMode] = useState<"recalibrate" | "full_pipeline">("recalibrate");
  const [recalcVariant, setRecalcVariant] = useState<"PLAN_ORG" | "C0">("PLAN_ORG");
  const [recalcBand, setRecalcBand] = useState<"rms_student_t" | "rms_normal" | "conformal_abs_z">(
    "rms_student_t"
  );
  const [recalcUnlinked, setRecalcUnlinked] = useState(true);
  const [recalcCutoffDate, setRecalcCutoffDate] = useState("");
  const [recalcUseCache, setRecalcUseCache] = useState(true);
  const [recalcBusy, setRecalcBusy] = useState(false);
  const [activeJob, setActiveJob] = useState<RecalcJobStatus | null>(null);

  /**
   * Action button of a cash-risk alert row (components/RiskAlertsTable.tsx): same behaviour
   * as the former alert cards.
   *
   * @param alert the alert whose button was pressed.
   */
  const handleAlertAction = (alert: RiskAlert) => {
    switch (alert.action_target) {
      case "nudge":
        setNudgeAlert(alert);
        break;
      case "consolidation":
        navigate(`/hm/consolidation/${alert.company_code}`);
        break;
      case "drilldown":
        setDrillContext({
          entry_source: "hm_alert_card",
          focus_alert_id: alert.id,
          focus_alert_category: alert.category,
          focus_alert_title: alert.title
        });
        setDrillCcy(alert.currency);
        break;
      case "recalculate":
        setRecalcOpen(true);
        break;
    }
  };

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getMonitoring(selectedCycle, segment)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedCycle, segment, reloadToken]);

  // Poll async full_pipeline recalculation job
  useEffect(() => {
    if (!activeJob || activeJob.status === "COMPLETED" || activeJob.status === "FAILED") {
      return;
    }
    const timer = setInterval(async () => {
      try {
        const status = await api.getRecalcJob(activeJob.job_id);
        setActiveJob(status);
        if (status.status === "COMPLETED") {
          setRecalcBusy(false);
          refreshAll();
          setToast(`Full pipeline run completed (run ${status.result_run_id?.slice(0, 8)}).`);
        } else if (status.status === "FAILED") {
          setRecalcBusy(false);
          setError(status.error_message || "Recalculation job failed.");
        }
      } catch {
        /* retry next tick */
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [activeJob, refreshAll]);

  const handleTriggerRecalculate = async () => {
    if (!data) return;
    setRecalcBusy(true);
    setError(null);
    setActiveJob(null);
    try {
      const resp = await api.triggerRecalculate({
        origin_cycle: data.cycle,
        company_code: data.run.company_code,
        mode: recalcMode,
        variant: recalcVariant,
        band_method: recalcBand,
        with_unlinked: recalcUnlinked,
        ...(recalcMode === "full_pipeline"
          ? {
              cutoff_date: recalcCutoffDate.trim() || undefined,
              use_rpt_cache: recalcUseCache
            }
          : {})
      });
      if (resp.mode === "recalibrate") {
        setRecalcBusy(false);
        setRecalcOpen(false);
        refreshAll();
        setToast(
          `Created new immutable AI run (${resp.run_id?.slice(0, 8)}) with ${recalcVariant} / ${recalcBand}.`
        );
      } else if (resp.job) {
        setActiveJob(resp.job);
      }
    } catch (err) {
      setRecalcBusy(false);
      setError(err instanceof Error ? err.message : "Recalculation failed");
    }
  };

  const handleSendNudge = async () => {
    if (!data || !nudgeAlert) return;
    try {
      await api.sendNudge(data.cycle, nudgeAlert.company_code, nudgeMessage);
      setNudgeAlert(null);
      setToast(`Completion reminder sent to Business Partner (${nudgeAlert.company_code}).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not send reminder");
    }
  };

  // Selected currency of the trend card (null = portfolio) and its "Show in EUR" switch.
  // Computed before the early returns below: hooks must run on every render.
  const activeCurrency =
    !data || selectedScope === "PORTFOLIO" ? null : data.currencies.find((c) => c.currency === selectedScope) ?? null;
  const reportingCcy = useReportingCurrency();
  const chartView = useChartReportingCurrency(activeCurrency?.currency ?? null, activeCurrency?.series ?? [], reportingCcy);

  if (loading) return <BusyIndicator active className="content-loading" />;
  if (error && !data) {
    return (
      <div className="floorplan-fallback">
        <MessageStrip design="Negative" hideCloseButton>
          {error}
        </MessageStrip>
      </div>
    );
  }
  if (!data) return null;

  // Series of the charts: the selected currency (converted when the switch is on) or the EUR portfolio.
  const chartSeries = activeCurrency ? chartView.convert(activeCurrency.series) : data.portfolio_series;
  const invoiceSeries = activeCurrency ? chartView.convert(activeCurrency.invoice_series) : data.portfolio_invoice_series;

  return (
        <WorkbenchPage
      title={<>Hedge Manager — Portfolio Monitoring & Risk Alerts</>}
      snappedSummary={
        <>
          Cycle {data.cycle} · Next month {fmtAmount(data.kpis.next_month_bp_eur, "EUR")} ·{" "}
          {data.kpis.high_risk_alerts} high alert(s)
        </>
      }
      subtitle={<>Cycle <strong>{data.cycle}</strong> · Cut-off {data.run.cutoff_date} · Model{" "}
            <code>{data.run.variant}</code> / <code>{data.run.band_method}</code> · Run{" "}
            <code>{data.run.run_id.slice(0, 8)}</code></>}
      actions={
        <>
          <Button
            design="Emphasized"
            icon="refresh"
            onClick={() => {
              setActiveJob(null);
              setRecalcOpen(true);
            }}
          >
            Recalculate AI Forecast
          </Button>
        </>
      }
      headerExtra={
        /* Scope of the KPIs and charts: the 6 hedged currencies, or all currencies including EUR */
        <div className="workbench-page-filters">
          <SegmentedButton
            onSelectionChange={(e) => {
              const item = e.detail.selectedItems[0];
              if (item?.dataset.seg === "all_incl_eur") setSegment("all_incl_eur");
              else setSegment("hedged_fx");
            }}
          >
            <SegmentedButtonItem data-seg="hedged_fx" selected={segment === "hedged_fx"}>
              6 Hedged FX
            </SegmentedButtonItem>
            <SegmentedButtonItem data-seg="all_incl_eur" selected={segment === "all_incl_eur"}>
              All incl. EUR
            </SegmentedButtonItem>
          </SegmentedButton>
        </div>
      }
      kpis={<><KpiCard
          label={segment === "hedged_fx" ? "Next Month Cash (6 Hedged FX)" : "Next Month Cash (All incl. EUR)"}
          value={fmtAmount(data.kpis.next_month_bp_eur, "EUR")}
          subtitle={
            <>
              AI: {fmtAmount(data.kpis.next_month_ai_eur, "EUR")} · BP Δ{" "}
              <span style={{ color: negativeDeltaColor(data.kpis.bp_delta_eur) }}>
                {fmtSignedAmount(data.kpis.bp_delta_eur, "EUR")}
              </span>
            </>
          }
          accent="var(--app-brand)"
        />
        <KpiCard
          label="AI WAPE vs Legacy Baseline (by currency)"
          value={
            data.kpis.ai_accuracy.matched_months > 0
              ? `${fmtPct(data.kpis.ai_accuracy.wape_by_currency_pct)} vs ${fmtPct(
                  data.kpis.fbl5n_accuracy.wape_by_currency_pct
                )}`
              : `${fmtPct(data.kpis.ai_accuracy.wape_by_currency_pct)} (Legacy: FX only)`
          }
          subtitle={`${nettedErrorsText(data.kpis.ai_accuracy, data.kpis.fbl5n_accuracy, "Legacy")} · AI bias ${fmtPct(
            data.kpis.ai_accuracy.bias_pct,
            true
          )}`}
          accent="var(--app-positive)"
        />
        <KpiCard
          label="Over-Hedging Risk (>+10% vs Bank)"
          value={`${data.kpis.ai_accuracy.months_over_10pct} / ${data.kpis.ai_accuracy.n_months} mo`}
          subtitle={
            data.kpis.fbl5n_accuracy.n_months > 0
              ? `Legacy baseline: ${data.kpis.fbl5n_accuracy.months_over_10pct} / ${data.kpis.fbl5n_accuracy.n_months} mo`
              : "Past closed cycles (legacy baseline: 6 FX only)"
          }
          accent="var(--app-critical)"
        />
        <KpiCard
          label="High-Risk Alerts & Submission"
          value={`${data.kpis.high_risk_alerts} High Alert(s)`}
          subtitle={
            <ObjectStatus state={statusState(data.submission_status)}>
              {data.run.company_code}: {statusLabel(data.submission_status)}
            </ObjectStatus>
          }
          accent={data.kpis.high_risk_alerts > 0 ? "var(--app-negative)" : "var(--app-positive)"}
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

      

      {/* Proactive High-Risk Alerts */}
      <div className="surface-card">
        <div className="surface-header">
          <div>
            <Title level="H5">Proactive Cash-Risk Alerts ({data.alerts.length})</Title>
            <span className="muted">
              Triggered automatically from BP overrides, historical over-hedging drift, wide bands, and pending submissions.
            </span>
          </div>
          <Button design="Transparent" onClick={() => navigate("/hm/consolidation")}>
            Open Consolidation
          </Button>
        </div>
        {data.alerts.length === 0 ? (
          <MessageStrip design="Positive" hideCloseButton>
            No active cash-risk alerts for cycle {data.cycle}.
          </MessageStrip>
        ) : (
          <RiskAlertsTable alerts={data.alerts} onAction={handleAlertAction} />
        )}
      </div>

      {/* Hero Trend Tracking View */}
      <div className="surface-card">
        <div className="surface-header">
          <Title level="H5">
            AI vs Actuals vs BP Adjustments —{" "}
            {activeCurrency
              ? `${activeCurrency.currency} (${chartView.active ? `in ${reportingCcy}` : "Document Currency"})`
              : segment === "hedged_fx"
                ? "6 Hedged Currencies (EUR)"
                : "All Currencies incl. EUR"}
          </Title>
          <div style={{ display: "flex", alignItems: "center", gap: "1rem", flexWrap: "wrap" }}>
            {chartView.canSwitch && (
              <ReportingCurrencySwitch
                currency={reportingCcy}
                checked={chartView.active}
                disabled={!chartView.available}
                tooltip={
                  chartView.available
                    ? "Each month at the exchange rate of the forecast cycle that produced it (SAP rate tables)"
                    : "No exchange rate for some months of this currency"
                }
                onChange={chartView.setActive}
              />
            )}
            {activeCurrency && (
              <Button
                design="Transparent"
                icon="drill-down"
                onClick={() => {
                  setDrillContext({ entry_source: "hm_monitoring_chart" });
                  setDrillCcy(activeCurrency.currency);
                }}
              >
                Explain {activeCurrency.currency} Breakdown
              </Button>
            )}
          </div>
        </div>
        <div className="hero-split">
          <div className="ccy-list">
            <button
              type="button"
              className={`ccy-row-btn ${selectedScope === "PORTFOLIO" ? "selected" : ""}`}
              onClick={() => setSelectedScope("PORTFOLIO")}
            >
              <div>
                <strong>{segment === "hedged_fx" ? "6 Hedged FX" : "All incl. EUR"}</strong>
                <div className="muted">Portfolio total (EUR)</div>
              </div>
              <div style={{ textAlign: "right" }}>
                <strong>{fmtCompact(data.kpis.next_month_bp_eur, "EUR")}</strong>
                <div className="muted" style={{ display: "flex", alignItems: "center", gap: "4px", justifyContent: "flex-end" }}>
                  <span className="dot" style={{ backgroundColor: accuracyDotColor(data.kpis.ai_accuracy.accuracy_band_by_currency), marginTop: 0 }} />
                  WAPE {fmtPct(data.kpis.ai_accuracy.wape_by_currency_pct)}
                </div>
              </div>
            </button>
            {data.currencies.map((c) => (
              <button
                key={c.currency}
                type="button"
                className={`ccy-row-btn ${selectedScope === c.currency ? "selected" : ""}`}
                onClick={() => setSelectedScope(c.currency)}
              >
                <div>
                  <strong>{c.currency}</strong>{" "}
                  {c.bp_is_edited && (
                    <span style={{ color: negativeDeltaColor(c.bp_delta_pct, 0.05) ?? "var(--app-series-bp)", fontSize: "0.75rem", fontWeight: 600 }}>
                      ({fmtPct(c.bp_delta_pct, true)})
                    </span>
                  )}
                  <div className="muted">{c.confidence_tier} conf.</div>
                </div>
                <div style={{ textAlign: "right" }}>
                  <strong>{fmtCompact(c.next_month_bp_dc, c.currency)}</strong>
                  <div className="muted" style={{ display: "flex", alignItems: "center", gap: "4px", justifyContent: "flex-end" }}>
                    <span className="dot" style={{ backgroundColor: accuracyDotColor(c.ai_accuracy.accuracy_band), marginTop: 0 }} />
                    WAPE {fmtPct(c.ai_accuracy.wape_pct)}
                  </div>
                </div>
              </button>
            ))}
          </div>
          <div className="chart-stack">
            <ForecastTrendChart
              data={chartSeries}
              currency={chartView.currency}
              cutoffCycle={data.cycle}
            />
            {/* Same series as the trend chart: forecast / actual per closed month vs the 80-120 % band */}
            <ForecastEffectivenessChart
              data={chartSeries}
              currency={chartView.currency}
              bpNote={HISTORICAL_BP_NOTE}
              axisSeries={chartSeries}
            />
            {/* Second hedged exposure: next-month invoice postings (open item exposure) */}
            <ForecastEffectivenessChart
              data={invoiceSeries}
              currency={chartView.currency}
              title="Invoice postings next month (open item exposure): forecast ÷ actual per month"
              actualLabel="actual invoices posted"
              bpNote={INVOICE_BP_NOTE}
              height={200}
              // Same months as the trend chart above, although the invoice series is shorter
              axisSeries={chartSeries}
            />
          </div>
        </div>
      </div>

      {/* Hedge Effectiveness Table (Performance Indicator, Not Compliance Gate) */}
      <div className="surface-card">
        <div className="surface-header">
          <div>
            <Title level="H5">Forecast Effectiveness by Currency (Performance Indicator)</Title>
            <span className="muted">
              Closed-month tracking vs bank statements (FEBEP). Over-hedging months (&gt;+10% above actuals) carry 2× weight in asymmetric cost.
            </span>
          </div>
        </div>
        <div className="data-table-wrap">
          <table className="arcf-table">
            <thead>
              <tr>
                <th>Currency</th>
                <th>Confidence</th>
                <th className="num">Next Month AI (DC)</th>
                <th className="num">Next Month BP (DC)</th>
                <th className="num">AI WAPE</th>
                <th className="num">AI Bias</th>
                <th className="num">AI Months &gt;+10%</th>
                <th className="num">Legacy Baseline WAPE</th>
                <th className="num">Legacy Months &gt;+10%</th>
              </tr>
            </thead>
            <tbody>
              {data.currencies.map((c) => (
                <tr key={c.currency}>
                  <td><strong>{c.currency}</strong></td>
                  <td>
                    <ObjectStatus state={confidenceState(c.confidence_tier)}>
                      {c.confidence_tier}
                    </ObjectStatus>
                  </td>
                  <td className="num">{fmtAmount(c.next_month_ai_dc, c.currency)}</td>
                  <td className="num" style={{ fontWeight: c.bp_is_edited ? 700 : 400, color: c.bp_is_edited ? "var(--app-series-bp)" : undefined }}>
                    {fmtAmount(c.next_month_bp_dc, c.currency)}
                  </td>
                  <td className="num"><strong>{fmtPct(c.ai_accuracy.wape_pct)}</strong></td>
                  <td className="num">{fmtPct(c.ai_accuracy.bias_pct, true)}</td>
                  <td className="num">
                    {c.ai_accuracy.months_over_10pct} / {c.ai_accuracy.n_months}
                  </td>
                  <td className="num">{fmtPct(c.fbl5n_accuracy.wape_pct)}</td>
                  <td className="num">
                    {c.fbl5n_accuracy.n_months > 0
                      ? `${c.fbl5n_accuracy.months_over_10pct} / ${c.fbl5n_accuracy.n_months}`
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Recalculate AI Forecast Modal */}
      <Dialog
        open={recalcOpen}
        onClose={() => !recalcBusy && setRecalcOpen(false)}
        headerText={`Recalculate AI Forecast — Cycle ${data.cycle}`}
        style={{ width: "min(560px, 94vw)" }}
        footer={
          <Bar
            endContent={
              <div style={{ display: "flex", gap: "0.5rem" }}>
                <Button design="Transparent" disabled={recalcBusy} onClick={() => setRecalcOpen(false)}>
                  Close
                </Button>
                <Button
                  design="Emphasized"
                  disabled={recalcBusy}
                  onClick={() => void handleTriggerRecalculate()}
                >
                  {recalcBusy ? "Running..." : "Run New AI Forecast"}
                </Button>
              </div>
            }
          />
        }
      >
        <div className="page-stack" style={{ padding: "0.25rem 0" }}>
          <MessageStrip design="Information" hideCloseButton>
            Creates a new immutable <code>run_id</code> in SAP HANA without overwriting prior AI runs.
            Open DRAFT BP overrides are preserved while refreshing the AI baseline.
          </MessageStrip>
          <div>
            <Label>Execution Mode</Label>
            <Select
              style={{ width: "100%", marginTop: "0.25rem" }}
              onChange={(e) => {
                const v = e.detail.selectedOption?.dataset.val;
                if (v === "full_pipeline" || v === "recalibrate") setRecalcMode(v);
              }}
            >
              <Option data-val="recalibrate" selected={recalcMode === "recalibrate"}>
                Quick Recalibration (recompute the P10–P90 ranges of the stored forecast)
              </Option>
              <Option data-val="full_pipeline" selected={recalcMode === "full_pipeline"}>
                Run RPT Forecast from Derived Tables (SAP BDC Data Products → SAP-RPT-1.6)
              </Option>
            </Select>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.75rem" }}>
            <div>
              <Label>Sales Plan Method</Label>
              <Select
                style={{ width: "100%", marginTop: "0.25rem" }}
                onChange={(e) => {
                  const v = e.detail.selectedOption?.dataset.val;
                  if (v === "PLAN_ORG" || v === "C0") setRecalcVariant(v);
                }}
              >
                <Option data-val="PLAN_ORG" selected={recalcVariant === "PLAN_ORG"}>
                  PLAN_ORG (Demand Plan × α)
                </Option>
                <Option data-val="C0" selected={recalcVariant === "C0"}>
                  C0 (3-Month Trailing Average)
                </Option>
              </Select>
            </div>
            <div>
              <Label>Band Calibration Method</Label>
              <Select
                style={{ width: "100%", marginTop: "0.25rem" }}
                onChange={(e) => {
                  const v = e.detail.selectedOption?.dataset.val;
                  if (v === "rms_student_t" || v === "rms_normal" || v === "conformal_abs_z") {
                    setRecalcBand(v);
                  }
                }}
              >
                <Option data-val="rms_student_t" selected={recalcBand === "rms_student_t"}>
                  Student-t Calibrated (Default)
                </Option>
                <Option data-val="rms_normal" selected={recalcBand === "rms_normal"}>
                  Normal RMS
                </Option>
                <Option data-val="conformal_abs_z" selected={recalcBand === "conformal_abs_z"}>
                  Conformal |z|
                </Option>
              </Select>
            </div>
          </div>
          <CheckBox
            checked={recalcUnlinked}
            text="Include Unlinked Cash Receipts (12-month trailing average)"
            onChange={(e) => setRecalcUnlinked(e.target.checked)}
          />
          {recalcMode === "full_pipeline" && (
            <>
              <div>
                <Label>Cut-off Date Override (optional, YYYY-MM-DD — blank uses ARCF_DP_CYCLE_CALENDAR)</Label>
                <Input
                  style={{ width: "100%", marginTop: "0.25rem" }}
                  placeholder="e.g. 2026-08-24"
                  value={recalcCutoffDate}
                  onInput={(e) => setRecalcCutoffDate(e.target.value)}
                />
              </div>
              <CheckBox
                checked={recalcUseCache}
                text="Use HANA RPT response cache (ARCF_RPT_CACHE)"
                onChange={(e) => setRecalcUseCache(e.target.checked)}
              />
            </>
          )}
          {activeJob && (
            <div className="surface-card" style={{ background: "var(--app-surface-muted)" }}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.35rem" }}>
                <strong>{activeJob.current_step}</strong>
                <ObjectStatus state={statusState(activeJob.status)}>{activeJob.status}</ObjectStatus>
              </div>
              <ProgressIndicator value={activeJob.progress_pct} />
            </div>
          )}
        </div>
      </Dialog>

      {/* Send Nudge Modal */}
      <Dialog
        open={Boolean(nudgeAlert)}
        onClose={() => setNudgeAlert(null)}
        headerText={`Send Completion Nudge — ${nudgeAlert?.company_code ?? ""}`}
        style={{ width: "min(500px, 94vw)" }}
        footer={
          <Bar
            endContent={
              <div style={{ display: "flex", gap: "0.5rem" }}>
                <Button design="Transparent" onClick={() => setNudgeAlert(null)}>
                  Cancel
                </Button>
                <Button design="Emphasized" onClick={() => void handleSendNudge()}>
                  Send Notification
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
            value={nudgeMessage}
            onInput={(e) => setNudgeMessage(e.target.value)}
            style={{ width: "100%", marginTop: "0.35rem" }}
          />
        </div>
      </Dialog>

      <CurrencyDrilldownDialog
        open={Boolean(drillCcy)}
        cycle={data.cycle}
        currency={drillCcy}
        entryContext={drillContext}
        onClose={() => {
          setDrillCcy(null);
          setDrillContext(null);
        }}
      />
    </WorkbenchPage>
  );
}
