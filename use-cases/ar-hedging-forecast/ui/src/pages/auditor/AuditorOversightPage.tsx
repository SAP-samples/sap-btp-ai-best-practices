import { useEffect, useState } from "react";
import {
  BusyIndicator,
  Button,
  MessageStrip,
  ObjectStatus,
  Option,
  Select,
  Title
} from "@ui5/webcomponents-react";

import { ForecastEffectivenessChart, HISTORICAL_BP_NOTE } from "../../components/ForecastEffectivenessChart";
import { ForecastTrendChart } from "../../components/ForecastTrendChart";
import { KpiCard } from "../../components/KpiCard";
import { WorkbenchPage } from "../../components/WorkbenchPage";
import { ReportingCurrencySwitch } from "../../components/ReportingCurrencySwitch";
import { api } from "../../services/workbenchApi";
import { useUserSession } from "../../state/UserSessionContext";
import { useChartReportingCurrency } from "../../state/useChartReportingCurrency";
import { useReportingCurrency } from "../../state/useReportingCurrency";
import type { AuditAccuracyData } from "../../types/workbench";
import {
  fmtAmount,
  fmtMonth,
  fmtPct,
  fmtSignedAmount,
  negativeDeltaColor,
  statusLabel,
  statusState,
  nettedErrorsText
} from "../../utils/format";

const CURRENCY_OPTIONS = [
  { value: "ALL_FX", label: "6 Hedged FX Currencies (EUR)" },
  { value: "ALL_INCL_EUR", label: "All Currencies incl. EUR (EUR)" },
  { value: "CHF", label: "CHF (Document Currency)" },
  { value: "DKK", label: "DKK (Document Currency)" },
  { value: "GBP", label: "GBP (Document Currency)" },
  { value: "NOK", label: "NOK (Document Currency)" },
  { value: "SEK", label: "SEK (Document Currency)" },
  { value: "USD", label: "USD (Document Currency)" },
  { value: "EUR", label: "EUR (Domestic)" }
];

export default function AuditorOversightPage() {
  const { reloadToken } = useUserSession();
  const [currency, setCurrency] = useState("ALL_FX");
  const [horizon, setHorizon] = useState(1);
  const [data, setData] = useState<AuditAccuracyData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getAuditAccuracy(currency, horizon)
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
  }, [currency, horizon, reloadToken]);

  // "Show in EUR" switch of the chart card, offered for a single document currency only (the portfolio
  // filters are already in EUR). Computed before the early returns below: hooks must run on every render.
  const isPortfolio = !data || data.currency_filter === "ALL_FX" || data.currency_filter === "ALL_INCL_EUR";
  const reportingCcy = useReportingCurrency();
  const chartView = useChartReportingCurrency(isPortfolio ? null : data.unit, data?.monthly_series ?? [], reportingCcy, data?.unit ?? "EUR");

  if (loading) return <BusyIndicator active className="content-loading" />;
  if (error || !data) {
    return (
      <div className="floorplan-fallback">
        <MessageStrip design="Negative" hideCloseButton>
          {error ?? "Could not load audit accuracy data."}
        </MessageStrip>
      </div>
    );
  }

  const sb = data.override_scoreboard;

  return (
    <WorkbenchPage
      title={<>Auditor — Oversight & Accuracy Tracking</>}
      subtitle={<>Read-only independent evaluation: compare immutable AI forecasts vs BP adjustments vs actual bank receipts (FEBEP).</>}
      status={<span className="role-badge">Read-Only Oversight</span>}
      actions={
        <>
          <Button
            icon="excel-attachment"
            onClick={() => api.exportAuditOverridesXlsx(currency, horizon)}
          >
            Export Evaluations (.xlsx)
          </Button>
        </>
      }
      headerExtra={
        /* Scope of every indicator and chart on the page: currency and forecast horizon */
        <div className="workbench-page-filters">
          <Select
            onChange={(e) => {
              const v = e.detail.selectedOption?.dataset.val;
              if (v) setCurrency(v);
            }}
          >
            {CURRENCY_OPTIONS.map((opt) => (
              <Option key={opt.value} data-val={opt.value} selected={currency === opt.value}>
                {opt.label}
              </Option>
            ))}
          </Select>
          <Select
            onChange={(e) => {
              const v = Number(e.detail.selectedOption?.dataset.val);
              if (v >= 1 && v <= 4) setHorizon(v);
            }}
          >
            {[1, 2, 3, 4].map((h) => (
              <Option key={h} data-val={String(h)} selected={horizon === h}>
                Horizon: Month +{h}
              </Option>
            ))}
          </Select>
        </div>
      }
      kpis={<><KpiCard
          label="AI Model WAPE (by currency)"
          value={fmtPct(data.ai_metrics.wape_by_currency_pct)}
          subtitle={`${nettedErrorsText(data.ai_metrics, data.bp_metrics, "BP")} · Bias ${fmtPct(data.ai_metrics.bias_pct, true)} · ${data.ai_metrics.months_over_10pct}/${data.ai_metrics.n_months} mo >+10%`}
          accent="var(--app-brand)"
        />
        <KpiCard
          label="Human / BP Adjusted WAPE (by currency)"
          value={data.bp_metrics.n_months > 0 ? fmtPct(data.bp_metrics.wape_by_currency_pct) : "N/A"}
          subtitle={
            data.bp_metrics.n_months > 0
              ? `Bias ${fmtPct(data.bp_metrics.bias_pct, true)} · ${data.bp_metrics.months_over_10pct}/${data.bp_metrics.n_months} mo >+10%`
              : "BP & legacy baseline forecasts only exist for Month +1"
          }
          accent="var(--app-series-bp)"
        />
        <KpiCard
          label="AI vs Human Override Scoreboard"
          value={
            sb.total_evaluated > 0
              ? `AI ${sb.ai_closer} · BP ${sb.bp_closer}`
              : "No evaluated overrides"
          }
          subtitle={
            sb.ai_win_rate_pct !== null
              ? `AI closer in ${fmtPct(sb.ai_win_rate_pct)} of ${sb.total_evaluated} evaluated overrides`
              : "Closed months required to score overrides"
          }
          accent="var(--app-positive)"
        />
        <KpiCard
          label="P10–P90 Band Coverage"
          value={fmtPct(data.band_coverage_pct)}
          subtitle="Target empirical coverage ~80% on closed months"
        /></>}
    >
      

      

      <div className="surface-card">
        <div className="surface-header">
          <div>
            <Title level="H5">
              Cash Receipts by Month — {data.currency_filter} (Month +{data.horizon}, {chartView.currency})
            </Title>
            <span className="muted">
              Solid green = Bank actuals (FEBEP) · Dashed blue = AI forecast + P10–P90 band · Orange = BP / Human forecast
            </span>
          </div>
          {chartView.canSwitch && (
            <ReportingCurrencySwitch
              currency={reportingCcy}
              checked={chartView.active}
              disabled={!chartView.available}
              tooltip={
                chartView.available
                  ? "Each month at the exchange rate of the forecast cycle that produced it (SAP rate tables)"
                  : "No single exchange rate for some months of this currency"
              }
              onChange={chartView.setActive}
            />
          )}
        </div>
        <ForecastTrendChart
          data={chartView.convert(data.monthly_series)}
          currency={chartView.currency}
          height={350}
        />
        {/* Same series as the trend chart: forecast / actual per closed month vs the 80-120 % band */}
        <ForecastEffectivenessChart
          data={chartView.convert(data.monthly_series)}
          currency={chartView.currency}
          bpNote={HISTORICAL_BP_NOTE}
        />
      </div>

      <div className="surface-card">
        <div className="surface-header">
          <div>
            <Title level="H5">Override & Deviation Evaluation ({data.override_evaluations.length})</Title>
            <span className="muted">
              Every instance where a Business Partner or historical ERP submission differed from the AI forecast, scored against bank actuals.
            </span>
          </div>
        </div>
        <div className="data-table-wrap">
          <table className="arcf-table">
            <thead>
              <tr>
                <th>Cycle</th>
                <th>Target Month</th>
                <th>CCY</th>
                <th className="num">Actual Bank (DC)</th>
                <th className="num">AI Forecast (DC)</th>
                <th className="num">BP Forecast (DC)</th>
                <th className="num">AI Error %</th>
                <th className="num">BP Error %</th>
                <th>Verdict</th>
                <th>Logged Reason</th>
              </tr>
            </thead>
            <tbody>
              {data.override_evaluations.map((ev, idx) => (
                <tr key={`${ev.origin_cycle}-${ev.currency}-${idx}`}>
                  <td><strong>{ev.origin_cycle}</strong></td>
                  <td>{fmtMonth(ev.target_month)}</td>
                  <td><strong>{ev.currency}</strong></td>
                  <td className="num">{fmtAmount(ev.actual_dc, ev.currency)}</td>
                  <td className="num">{fmtAmount(ev.ai_forecast_dc, ev.currency)}</td>
                  <td className="num">
                    {fmtAmount(ev.bp_forecast_dc, ev.currency)}
                    <div className="muted" style={{ fontSize: "0.72rem" }}>
                      Δ <span style={{ color: negativeDeltaColor(ev.delta_dc) }}>{fmtSignedAmount(ev.delta_dc, ev.currency)}</span>
                    </div>
                  </td>
                  <td className="num">{fmtPct(ev.ai_error_pct, true)}</td>
                  <td className="num">{fmtPct(ev.bp_error_pct, true)}</td>
                  <td>
                    <ObjectStatus state={statusState(ev.verdict)}>
                      {statusLabel(ev.verdict)}
                    </ObjectStatus>
                  </td>
                  <td style={{ maxWidth: "280px" }}>{ev.reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </WorkbenchPage>
  );
}
