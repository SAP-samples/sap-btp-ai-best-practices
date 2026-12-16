import { useCallback, useEffect, useState } from "react";
import {
  Bar,
  BusyIndicator,
  Button,
  Dialog,
  MessageStrip,
  Tab,
  TabContainer,
  Title
} from "@ui5/webcomponents-react";

import { api } from "../services/workbenchApi";
import type {
  AiGuidanceResponse,
  DrilldownData,
  DrilldownEntryContext
} from "../types/workbench";
import { fmtAmount, fmtMonth, fmtPct } from "../utils/format";
import { AiGuidanceCard } from "./AiGuidanceCard";
import { AiLabel } from "./AiLabel";
import { ForecastKpiRow, HorizonForecastLine, VarianceDriverTable } from "./DrilldownForecastBlocks";
import { SourceDecompositionBar } from "./SourceDecompositionBar";

interface CurrencyDrilldownDialogProps {
  open: boolean;
  cycle: string;
  currency: string | null;
  entryContext?: DrilldownEntryContext | null;
  onClose: () => void;
}

type DrillTabKey = "horizons" | "sales_plan" | "top_accounts";

export function CurrencyDrilldownDialog({
  open,
  cycle,
  currency,
  entryContext,
  onClose
}: CurrencyDrilldownDialogProps) {
  const [data, setData] = useState<DrilldownData | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [aiResponse, setAiResponse] = useState<AiGuidanceResponse | null>(null);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<DrillTabKey>("horizons");

  const entrySource = entryContext?.entry_source ?? "hm_monitoring_chart";
  const focusAlertId = entryContext?.focus_alert_id ?? null;
  const focusAlertCategory = entryContext?.focus_alert_category ?? null;
  const focusAlertTitle = entryContext?.focus_alert_title ?? null;

  const fetchAiGuidance = useCallback(
    async (forceRefresh = false) => {
      if (!currency) return;
      setAiLoading(true);
      setAiError(null);
      try {
        const res = await api.getDrilldownAiGuidance(cycle, currency, {
          entry_source: entrySource,
          focus_alert_id: focusAlertId,
          focus_alert_category: focusAlertCategory,
          focus_alert_title: focusAlertTitle,
          force_refresh: forceRefresh
        });
        setAiResponse(res);
      } catch (err) {
        setAiError(
          err instanceof Error ? err.message : "Could not generate AI guidance for this currency."
        );
      } finally {
        setAiLoading(false);
      }
    },
    [cycle, currency, entrySource, focusAlertId, focusAlertCategory, focusAlertTitle]
  );

  useEffect(() => {
    if (!open || !currency) return;
    let cancelled = false;
    setActiveTab("horizons");
    setLoading(true);
    setError(null);
    setAiResponse(null);
    setAiError(null);
    setAiLoading(true);

    api
      .getDrilldown(cycle, currency)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    api
      .getDrilldownAiGuidance(cycle, currency, {
        entry_source: entrySource,
        focus_alert_id: focusAlertId,
        focus_alert_category: focusAlertCategory,
        focus_alert_title: focusAlertTitle,
        force_refresh: false
      })
      .then((res) => {
        if (!cancelled) setAiResponse(res);
      })
      .catch((err: Error) => {
        if (!cancelled) setAiError(err.message);
      })
      .finally(() => {
        if (!cancelled) setAiLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [open, cycle, currency, entrySource, focusAlertId, focusAlertCategory, focusAlertTitle]);

  return (
    <Dialog
      open={open}
      onClose={onClose}
      headerText={
        currency
          ? `Forecast Derivation — ${currency} (Cycle ${cycle})`
          : "Forecast Derivation"
      }
      style={{ width: "min(1060px, 95vw)" }}
      footer={
        <Bar
          endContent={
            <Button design="Emphasized" onClick={onClose}>
              Close
            </Button>
          }
        />
      }
    >
      {loading && <BusyIndicator active className="content-loading" />}
      {error && (
        <MessageStrip design="Negative" hideCloseButton>
          {error}
        </MessageStrip>
      )}
      {!loading && data && (
        <div className="page-stack" style={{ padding: "0.25rem 0" }}>
          {/* Two AI forecasts of the next month: cash receipts (value date) and invoice postings (amount). */}
          <ForecastKpiRow
            title="Cash receipts"
            valueLabel={`AI Forecast (${fmtMonth(data.target_month)})`}
            currency={data.currency}
            value={data.ai_total_dc}
            valueEur={data.ai_total_eur}
            p10={data.p10_dc}
            p33={data.p33_dc}
            p90={data.p90_dc}
            tier={data.confidence_tier}
            reason={data.confidence_reason}
            calibration={data}
            targetMonth={data.target_month}
            parts={data.components}
          />
          <ForecastKpiRow
            title="Invoice postings"
            kind="postings"
            targetMonth={data.target_month}
            valueLabel={`AI Forecast (${fmtMonth(data.target_month)})`}
            currency={data.currency}
            value={data.ai_invoices_dc}
            valueEur={data.ai_invoices_eur}
            p10={data.inv_p10_dc}
            p33={data.inv_p33_dc}
            p90={data.inv_p90_dc}
            tier={data.inv_confidence_tier}
            reason={data.inv_confidence_reason}
            calibration={{ band_k_source: data.inv_band_k_source, band_n_past: data.inv_band_n_past }}
          />

          <AiGuidanceCard
            currency={data.currency}
            response={aiResponse}
            loading={aiLoading}
            error={aiError}
            onRegenerate={() => void fetchAiGuidance(true)}
            onJumpToTab={(tab) => setActiveTab(tab)}
            accountNames={data.account_names}
          />

          <div className="surface-card">
            <Title level="H5" style={{ marginBottom: "0.65rem" }}>
              <AiLabel>AI Forecast Breakdown (4 Sources)</AiLabel>
            </Title>
            <SourceDecompositionBar components={data.components} currency={data.currency} />
          </div>

          <MessageStrip design="Information" hideCloseButton>
            {data.granularity_note}
          </MessageStrip>

          <TabContainer
            collapsed={false}
            onTabSelect={(e) => {
              const key = e.detail.tab?.dataset.tab as DrillTabKey | undefined;
              if (key) setActiveTab(key);
            }}
          >
            <Tab
              data-tab="horizons"
              text="Horizons & Uncertainty Drivers"
              selected={activeTab === "horizons"}
            >
              <div className="page-stack" style={{ paddingTop: "0.75rem" }}>
                <div className="horizon-grid">
                  {data.horizons.map((h) => (
                    <div key={h.horizon} className="horizon-card">
                      <span className="kpi-label">
                        {fmtMonth(h.target_month)} · {h.horizon === 1 ? "Next Month" : `+${h.horizon} Months`}
                      </span>
                      <HorizonForecastLine
                        label="Cash receipts"
                        currency={data.currency}
                        value={h.ai_total_dc}
                        p10={h.p10_dc}
                        p90={h.p90_dc}
                        tier={h.confidence_tier}
                      />
                      <HorizonForecastLine
                        label="Invoice postings"
                        currency={data.currency}
                        value={h.ai_invoices_dc}
                        p10={h.inv_p10_dc}
                        p90={h.inv_p90_dc}
                        tier={h.inv_confidence_tier}
                      />
                    </div>
                  ))}
                </div>
                <div className="drill-two-columns">
                  <VarianceDriverTable
                    title={`Uncertainty Variance Drivers — Cash Receipts (${fmtMonth(data.target_month)})`}
                    drivers={data.variance_drivers}
                    emptyText="No variance split stored for this run."
                  />
                  <VarianceDriverTable
                    title={`Uncertainty Variance Drivers — Invoice Postings (${fmtMonth(data.target_month)})`}
                    drivers={data.invoice_variance_drivers ?? []}
                    emptyText="No invoice postings variance split for this run (run made before it existed)."
                  />
                </div>
              </div>
            </Tab>

            <Tab
              data-tab="sales_plan"
              text={`Entity Sales Plan Context (${data.sales_org_plan_detail.length})`}
              selected={activeTab === "sales_plan"}
            >
              <div className="page-stack" style={{ paddingTop: "0.75rem" }}>
                <MessageStrip design="Information" hideCloseButton>
                  These figures show the <strong>entity-wide monthly billing demand plan</strong> across all planned
                  Sales Organizations (in EUR), not single-currency cash receipts. Most newly billed invoices are
                  collected in cash 1–2 months later, and any Sales Organization without an active demand plan in
                  the current dataset falls back to a 3-month trailing billing average.
                </MessageStrip>
                <div className="data-table-wrap">
                  {data.sales_org_plan_detail.length === 0 ? (
                    <p className="muted">No sales-org demand plan breakdown stored for this cycle.</p>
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
                        {data.sales_org_plan_detail.map((row, idx) => (
                          <tr key={`${row.sales_org}-${row.horizon_k}-${idx}`}>
                            <td><strong>{row.sales_org}</strong></td>
                            <td><strong>{fmtMonth(row.issue_month)}</strong></td>
                            <td className="num">{fmtAmount(row.plan_eur, "EUR")}</td>
                            <td className="num">{row.alpha.toFixed(2)}×</td>
                            <td className="num">{fmtAmount(row.b_eur, "EUR")}</td>
                            <td className="num">{fmtAmount(row.forecast_c_eur, "EUR")}</td>
                            <td>
                              {row.snapshot_date ?? "—"}
                              {row.snapshot_age_days != null ? ` (${row.snapshot_age_days}d old)` : ""}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </div>
              </div>
            </Tab>

            <Tab
              data-tab="top_accounts"
              text={`Open Invoices — Top Accounts (${data.open_item_accounts.length})`}
              selected={activeTab === "top_accounts"}
            >
              <div className="data-table-wrap" style={{ paddingTop: "0.75rem" }}>
                {data.open_item_accounts.length === 0 ? (
                  <p className="muted">
                    No account-level open invoice snapshot cached for this currency/cycle.
                  </p>
                ) : (
                  <table className="arcf-table compact-table">
                    <thead>
                      <tr>
                        <th>Customer (Account / Name)</th>
                        <th>Source Layer</th>
                        <th className="num">Open Items</th>
                        <th className="num">Open Amount ({data.currency})</th>
                        <th className="num">Open Amount (EUR)</th>
                        <th className="num">Share of Open AR</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.open_item_accounts.map((item) => (
                        <tr key={`${item.layer}-${item.account_id}`}>
                          <td>
                            <strong>{item.account_id}</strong>
                            {/* Customer name from SAP KNA1.NAME1 (ARCF_DP_CUSTOMER_MASTER), when loaded. */}
                            {item.account_name && (
                              <div className="muted" style={{ fontSize: "0.78rem" }}>
                                {item.account_name}
                              </div>
                            )}
                          </td>
                          <td>Open Invoices</td>
                          <td className="num">{item.item_count.toLocaleString("en-GB")}</td>
                          <td className="num">{fmtAmount(item.open_amount_dc, data.currency)}</td>
                          <td className="num">{fmtAmount(item.open_amount_eur, "EUR")}</td>
                          <td className="num">{fmtPct(item.share_of_layer_pct)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </Tab>
          </TabContainer>
        </div>
      )}
    </Dialog>
  );
}
