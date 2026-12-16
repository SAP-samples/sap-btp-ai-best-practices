import { useEffect, useState } from "react";
import {
  BusyIndicator,
  MessageStrip,
  ObjectStatus,
  Title
} from "@ui5/webcomponents-react";

import { ForecastEffectivenessChart, HISTORICAL_BP_NOTE, INVOICE_BP_NOTE } from "../../components/ForecastEffectivenessChart";
import { ForecastTrendChart } from "../../components/ForecastTrendChart";
import { KpiCard } from "../../components/KpiCard";
import { WorkbenchPage } from "../../components/WorkbenchPage";
import { ReportingCurrencySwitch } from "../../components/ReportingCurrencySwitch";
import { api } from "../../services/workbenchApi";
import { useUserSession } from "../../state/UserSessionContext";
import { useChartReportingCurrency } from "../../state/useChartReportingCurrency";
import { useReportingCurrency } from "../../state/useReportingCurrency";
import type { MonitoringData } from "../../types/workbench";
import {
  accuracyDotColor,
  confidenceState,
  fmtAmount,
  fmtCompact,
  fmtCompactRange,
  fmtMonth,
  fmtPct,
  statusLabel,
  statusState,
  nettedErrorsText
} from "../../utils/format";

export default function BpMonitoringPage() {
  const { selectedCycle, reloadToken } = useUserSession();
  const [data, setData] = useState<MonitoringData | null>(null);
  const [selectedScope, setSelectedScope] = useState<string>("PORTFOLIO");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getMonitoring(selectedCycle, "hedged_fx")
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
  }, [selectedCycle, reloadToken]);

  // Selected currency of the Receipt Tracking card (null = portfolio) and its "Show in EUR" switch.
  // Computed before the early returns below: hooks must run on every render.
  const activeCurrency =
    !data || selectedScope === "PORTFOLIO" ? null : data.currencies.find((c) => c.currency === selectedScope) ?? null;
  const reportingCcy = useReportingCurrency();
  const chartView = useChartReportingCurrency(activeCurrency?.currency ?? null, activeCurrency?.series ?? [], reportingCcy);

  if (loading) return <BusyIndicator active className="content-loading" />;
  if (error || !data) {
    return (
      <div className="floorplan-fallback">
        <MessageStrip design="Negative" hideCloseButton>
          {error ?? "Could not load monitoring data."}
        </MessageStrip>
      </div>
    );
  }

  // Series of the charts: the selected currency (converted when the switch is on) or the EUR portfolio.
  const chartSeries = activeCurrency ? chartView.convert(activeCurrency.series) : data.portfolio_series;
  const invoiceSeries = activeCurrency ? chartView.convert(activeCurrency.invoice_series) : data.portfolio_invoice_series;
  const chartCurrency = chartView.currency;

  return (
        <WorkbenchPage
      title={<>My Entity Monitoring — {data.run.company_code}</>}
      subtitle={<>Tracking actual bank receipts vs AI predictions and your submitted adjustments · Cycle{" "}
            <strong>{data.cycle}</strong> (Cut-off {data.run.cutoff_date})</>}
      status={<><ObjectStatus state={statusState(data.submission_status)}>
          {statusLabel(data.submission_status)} (v{data.submission_version})
        </ObjectStatus></>}
      kpis={<><KpiCard
          label="Expected Receipts Next Month (Hedged FX)"
          value={fmtAmount(data.kpis.next_month_bp_eur, "EUR")}
          subtitle={`AI baseline: ${fmtAmount(data.kpis.next_month_ai_eur, "EUR")}`}
          accent="var(--app-brand)"
        />
        <KpiCard
          label="AI Accuracy vs Actuals (WAPE by currency)"
          value={fmtPct(data.kpis.ai_accuracy.wape_by_currency_pct)}
          subtitle={nettedErrorsText(data.kpis.ai_accuracy, data.kpis.fbl5n_accuracy, "Legacy")}
          accent="var(--app-positive)"
        />
        <KpiCard
          label="Legacy Baseline WAPE (pre-AI process, by currency)"
          value={fmtPct(data.kpis.fbl5n_accuracy.wape_by_currency_pct)}
          subtitle={`Bias ${fmtPct(data.kpis.fbl5n_accuracy.bias_pct, true)} · AI bias ${fmtPct(
            data.kpis.ai_accuracy.bias_pct,
            true
          )}`}
        />
        <KpiCard
          label="Your Submission Status"
          value={statusLabel(data.submission_status)}
          subtitle={`${data.kpis.edited_lines} of ${data.kpis.total_lines} currencies adjusted`}
        /></>}
    >
      

      

      <div className="surface-card">
        <div className="surface-header">
          <Title level="H5">
            Receipt Tracking —{" "}
            {activeCurrency
              ? `${activeCurrency.currency} (${chartView.active ? `in ${reportingCcy}` : "Document Currency"})`
              : "6 Hedged Currencies (EUR Equiv.)"}
          </Title>
          <div style={{ display: "flex", alignItems: "center", gap: "1rem", flexWrap: "wrap" }}>
            <span className="muted">Click any currency on the left to redraw the trend chart.</span>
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
                <strong>6 Hedged FX Total</strong>
                <div className="muted">EUR equivalent</div>
              </div>
              <div style={{ textAlign: "right" }}>
                <strong>{fmtCompact(data.kpis.next_month_ai_eur, "EUR")}</strong>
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
                  {c.bp_is_edited && <span className="muted">(Edited)</span>}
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
              currency={chartCurrency}
              cutoffCycle={data.cycle}
            />
            {/* Same series as the trend chart: forecast / actual per closed month vs the 80-120 % band */}
            <ForecastEffectivenessChart
              data={chartSeries}
              currency={chartCurrency}
              bpNote={HISTORICAL_BP_NOTE}
              axisSeries={chartSeries}
            />
            {/* Second hedged exposure: next-month invoice postings (open item exposure) */}
            <ForecastEffectivenessChart
              data={invoiceSeries}
              currency={chartCurrency}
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

      <div className="surface-card">
        <div className="surface-header">
          <Title level="H5">
            Forward Monthly Buckets — {activeCurrency ? activeCurrency.currency : "Hedged FX Portfolio"}
          </Title>
          <span className="muted">Confidence naturally widens across further horizons.</span>
        </div>
        <div className="horizon-grid">
          {activeCurrency
            ? activeCurrency.horizons.map((h) => (
                <div key={h.horizon} className="horizon-card">
                  <span className="kpi-label">
                    Month +{h.horizon} · {fmtMonth(h.target_month)}
                  </span>
                  <strong style={{ fontSize: "1.2rem" }}>
                    {fmtAmount(h.ai_total_dc, activeCurrency.currency)}
                  </strong>
                  <span className="muted">
                    P10–P90: {fmtCompactRange(h.p10_dc, h.p90_dc, activeCurrency.currency)}
                  </span>
                  <ObjectStatus state={confidenceState(h.confidence_tier)}>
                    {h.confidence_tier} Confidence
                  </ObjectStatus>
                </div>
              ))
            : data.portfolio_horizons.map((h) => (
                <div key={h.horizon} className="horizon-card">
                  <span className="kpi-label">
                    Month +{h.horizon} · {fmtMonth(h.target_month)}
                  </span>
                  <strong style={{ fontSize: "1.2rem" }}>
                    {fmtAmount(h.ai_total_eur, "EUR")}
                  </strong>
                  <span className="muted">
                    P10–P90: {fmtCompactRange(h.p10_eur, h.p90_eur, "EUR")}
                    {h.band_is_approximate ? " (approximate)" : ""}
                  </span>
                  <ObjectStatus state={confidenceState(h.confidence_tier)}>
                    {h.confidence_tier} Confidence
                  </ObjectStatus>
                </div>
              ))}
        </div>
      </div>

      {data.alerts.length > 0 && (
        <div className="surface-card">
          <div className="surface-header">
            <Title level="H5">Worth Attention (Information Only)</Title>
            <span className="muted">Signals surfaced from historical payment behavior for your review.</span>
          </div>
          <div className="alert-grid">
            {data.alerts.slice(0, 4).map((a) => (
              <div key={a.id} className={`alert-card ${a.severity}`}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <strong>{a.title}</strong>
                  <ObjectStatus state={statusState(a.severity)}>{a.severity}</ObjectStatus>
                </div>
                <div className="muted">{a.signal}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </WorkbenchPage>
  );
}
