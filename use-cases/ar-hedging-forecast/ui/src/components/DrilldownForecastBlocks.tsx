/**
 * Building blocks of the "Forecast Derivation" dialog that show the two AI forecasts of a currency
 * side by side: cash receipts (when the money reaches the bank) and invoice postings (how much is
 * invoiced in the month, layers B + C before the invoice-to-cash step).
 *
 * - ForecastKpiRow: one row of three KPI cards (AI value, P10-P90 range, confidence), each
 *   with a "Data source" button (components/DataSourceButton.tsx).
 * - HorizonForecastLine: the value, range and confidence of one forecast inside a horizon card.
 * - VarianceDriverTable: share of the variance per uncertainty source.
 */
import { ObjectStatus, Title } from "@ui5/webcomponents-react";

import type { ConfidenceTier, VarianceDriver } from "../types/workbench";
import { bandCalibrationLabel, type BandCalibrationInfo } from "../utils/bandCalibration";
import { confidenceState, fmtAmount, fmtPct, fmtRange } from "../utils/format";
import {
  confidenceSource,
  forecastSource,
  postingsSource,
  rangeSource,
  type ForecastSourcePart,
  type RunProvenance
} from "../utils/dataSources";
import { AiLabel } from "./AiLabel";
import { DataSourceButton } from "./DataSourceButton";

interface ForecastKpiRowProps {
  /** Row caption, e.g. "Cash receipts". */
  title: string;
  /** Label of the first card, e.g. "AI Forecast (Nov 2026)". */
  valueLabel: string;
  currency: string;
  value: number | null | undefined;
  valueEur: number | null | undefined;
  p10: number | null | undefined;
  p33: number | null | undefined;
  p90: number | null | undefined;
  tier: ConfidenceTier | null | undefined;
  reason: string | null | undefined;
  calibration: BandCalibrationInfo | null;
  /** Which forecast the row shows: cash receipts (default) or invoice postings. Picks the data-source text. */
  kind?: "cash" | "postings";
  /** Target month (YYYY-MM-DD), used in the data-source text. */
  targetMonth?: string | null;
  /** Source split of the cash forecast (DrilldownData.components); empty or missing = not shown. */
  parts?: ForecastSourcePart[];
  /** Model run and cut-off date, shown at the end of each data-source popover. */
  run?: RunProvenance | null;
}

/**
 * One row of KPI cards for one forecast. Missing values show "—" (runs made before the
 * invoice range existed have no range: nothing is estimated in the screen).
 *
 * @param props see ForecastKpiRowProps.
 * @returns the captioned row.
 */
export function ForecastKpiRow(props: ForecastKpiRowProps) {
  const { title, valueLabel, currency, value, valueEur, p10, p33, p90, tier, reason, calibration } = props;
  const { kind = "cash", targetMonth, parts = [], run } = props;
  const calibrationText = bandCalibrationLabel(calibration);
  // Data-source popovers of the three tiles (utils/dataSources.ts): built from the same values the tiles show.
  const valueSource =
    kind === "cash"
      ? forecastSource({ currency, value, targetMonth, parts, run })
      : postingsSource({ currency, value, targetMonth, run });
  const rangeContent = rangeSource(
    { currency, p10, p33, p90, calibration, run },
    kind === "cash" ? undefined : "AI Postings Range (P10–P90)"
  );
  const confidenceContent = confidenceSource(tier, reason, kind === "cash" ? undefined : "AI Postings Confidence");
  return (
    <div className="forecast-kpi-row">
      <span className="forecast-kpi-row-title">{title}</span>
      <div className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label-row">
            <span className="kpi-label"><AiLabel>{valueLabel}</AiLabel></span>
            <DataSourceButton content={valueSource} />
          </span>
          <span className="kpi-value">{value == null ? "—" : fmtAmount(value, currency)}</span>
          <span className="kpi-sub">EUR equiv: {valueEur == null ? "—" : fmtAmount(valueEur, "EUR")}</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label-row">
            <span className="kpi-label"><AiLabel>P10 – P90 Range</AiLabel></span>
            <DataSourceButton content={rangeContent} />
          </span>
          <span className="kpi-value" style={{ fontSize: "1.15rem" }}>
            {fmtRange(p10, p90, currency)}
          </span>
          <span className="kpi-sub">Prudent P33: {p33 == null ? "—" : fmtAmount(p33, currency)}</span>
          {calibrationText && <span className="kpi-sub">{calibrationText}</span>}
        </div>
        <div className="kpi-card">
          <span className="kpi-label-row">
            <span className="kpi-label"><AiLabel>AI Confidence</AiLabel></span>
            <DataSourceButton content={confidenceContent} />
          </span>
          <div style={{ marginTop: "0.25rem" }}>
            {tier ? <ObjectStatus state={confidenceState(tier)}>{tier}</ObjectStatus> : <span className="muted">—</span>}
          </div>
          {reason && <span className="kpi-sub">{reason}</span>}
        </div>
      </div>
    </div>
  );
}

interface HorizonForecastLineProps {
  /** Caption, e.g. "Cash receipts". */
  label: string;
  currency: string;
  value: number | null | undefined;
  p10: number | null | undefined;
  p90: number | null | undefined;
  tier: ConfidenceTier | null | undefined;
}

/**
 * Value, range and confidence of one forecast inside a horizon card.
 *
 * @param props see HorizonForecastLineProps.
 * @returns the block.
 */
export function HorizonForecastLine({ label, currency, value, p10, p90, tier }: HorizonForecastLineProps) {
  return (
    <div className="horizon-forecast-line">
      <span className="horizon-forecast-label">{label}</span>
      <strong style={{ fontSize: "1.05rem" }}>{value == null ? "—" : fmtAmount(value, currency)}</strong>
      <span className="muted">Range: {fmtRange(p10, p90, currency)}</span>
      {tier && <ObjectStatus state={confidenceState(tier)}>{tier}</ObjectStatus>}
    </div>
  );
}

interface VarianceDriverTableProps {
  title: string;
  drivers: VarianceDriver[];
  /** Text shown instead of the table when there are no drivers. */
  emptyText: string;
}

/**
 * Share of the total variance per uncertainty source.
 *
 * @param props see VarianceDriverTableProps.
 * @returns title and table, or the empty text.
 */
export function VarianceDriverTable({ title, drivers, emptyText }: VarianceDriverTableProps) {
  return (
    <div>
      <Title level="H6" style={{ marginBottom: "0.5rem" }}>
        {title}
      </Title>
      {drivers.length === 0 ? (
        <span className="muted">{emptyText}</span>
      ) : (
        <div className="data-table-wrap">
          <table className="arcf-table compact-table">
            <thead>
              <tr>
                <th>Variance Source</th>
                <th className="num">Share of Total Variance</th>
              </tr>
            </thead>
            <tbody>
              {drivers.map((vd) => (
                <tr key={vd.key}>
                  <td>{vd.label}</td>
                  <td className="num">{fmtPct(vd.share_pct)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
