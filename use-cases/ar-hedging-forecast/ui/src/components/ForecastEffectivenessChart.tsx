/**
 * ForecastEffectivenessChart
 *
 * Companion to ForecastTrendChart. For every closed month it shows how far the
 * AI forecast and the BP forecast were from the actual bank receipts, as
 * forecast / actual x 100, against a green 80-120 % "safety band" (the hedge
 * effectiveness rule for committed exposures).
 *
 * Each forecast is drawn as a thin stem that starts at the 100 % line and ends
 * in a dot at the month's ratio (a "lollipop"). AI is blue, BP is orange, the
 * same colours as the trend chart. Dots outside the band get a red ring.
 *
 * The y axis fits the data (see effectivenessAxis): at least 60-140 %, at most
 * 0-300 %. Only ratios beyond 0-300 % are clipped to the edge, with the real
 * value printed next to the dot.
 *
 * The x axis uses every month of the series (closed and open) plus, when
 * `axisSeries` is given, every month of that series (the trend chart's), and
 * the same margins, y-axis width and point placement as ForecastTrendChart, so
 * when the charts are stacked the months line up. The invoice-posting series
 * has fewer months than the cash series; without `axisSeries` its chart would
 * start and end at other months. That is why the stems are drawn
 * from the axis scales in a <Customized> layer and not as Recharts Bars: Bars
 * would switch the x axis to band placement and shift every month sideways.
 */

import {
  CartesianGrid,
  ComposedChart,
  Customized,
  Line,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";

import type { TimeSeriesPoint } from "../types/workbench";
import { fmtCompact, fmtMonth } from "../utils/format";
import {
  EFFECTIVENESS_BAND,
  axisMonths,
  buildEffectivenessRows,
  effectivenessAxis,
  effectivenessMonthKind,
  summarizeEffectiveness,
  type EffectivenessAxis,
  type EffectivenessMonthKind,
  type EffectivenessRow,
  type EffectivenessSummary
} from "../utils/forecastEffectiveness";
import { AiLabel } from "./AiLabel";

/**
 * Caption for pages whose closed-month BP values come from the historical
 * submissions of the pre-AI process (legacy baseline), not from BP edits in this app.
 */
export const HISTORICAL_BP_NOTE =
  "BP values for closed months are the legacy baseline (pre-AI process): the expected settlement exposure, i.e. SAP open balance + linear estimate + BP adjustment; BP edits in this app apply to the open month.";

/** Caption for the invoice-posting view: where its BP and actual values come from. */
export const INVOICE_BP_NOTE =
  "BP values are the BP's expected invoice postings for next month (no USD rows). Actual = third-party invoices posted in the month.";

const AI_COLOR = "var(--app-brand)";
const BP_COLOR = "var(--app-series-bp)";
const BAND_COLOR = "var(--app-positive)";
const OUT_OF_BAND_COLOR = "var(--app-negative)";

interface ForecastEffectivenessChartProps {
  /** Same monthly series that feeds ForecastTrendChart. */
  data: TimeSeriesPoint[];
  /** Currency of the amounts in the series, used only in the tooltip. */
  currency: string;
  /** Chart height in px (default 240). */
  height?: number;
  /** Optional note on where the BP values come from, shown under the chart. */
  bpNote?: string;
  /** Chart title (default: the cash-receipt view). */
  title?: string;
  /** What the actual is, used in the caption and empty state (default: actual bank receipts). */
  actualLabel?: string;
  /**
   * Series of the chart this one is stacked under (the trend chart). Its months
   * are added to the x axis so all stacked charts show the same months.
   */
  axisSeries?: TimeSeriesPoint[];
}

/** Title of the y axis: what the percentages are. */
const Y_AXIS_LABEL = "Forecast ÷ actual (%)";

/** One x-axis category: a month of the axis plus its series point and effectiveness row, if any. */
interface ChartDatum {
  monthLabel: string;
  target_month: string;
  /** Point of the chart's own series for this month; null when the series has none. */
  point: TimeSeriesPoint | null;
  /** Effectiveness row; only closed months (with an actual) have one. */
  row: EffectivenessRow | null;
  /** Closed, open (no actual yet) or no forecast; drives the tooltip text. */
  kind: EffectivenessMonthKind;
  /**
   * Constant 100 for every month. It feeds an invisible Line whose only job is
   * to give the Tooltip a data point to hover; the stems are drawn separately.
   */
  tooltipAnchor: number;
}

/** Pixel distance between the AI and BP stems of the same month. */
const STEM_SPACING_PX = 10;

/** Scale and position Recharts exposes on its axis maps (only what is used here). */
interface AxisWithScale {
  scale: (value: string | number) => number | undefined;
  /** Left pixel of the plot area (x axis only). */
  x?: number;
  /** Width in pixels of the plot area (x axis only). */
  width?: number;
}

/** Rough pixel width of a clipped-value label such as "503%" at font size 10. */
const LABEL_WIDTH_PX = 28;

/** Props Recharts injects into a <Customized> element, plus our own. */
interface StemsLayerProps {
  xAxisMap?: Record<string, AxisWithScale>;
  yAxisMap?: Record<string, AxisWithScale>;
  chartData: ChartDatum[];
  axis: EffectivenessAxis;
  showBp: boolean;
}

/** Format a ratio in % with one decimal (e.g. "70.7 %"). */
function fmtRatio(ratio: number | null | undefined): string {
  return ratio === null || ratio === undefined ? "—" : `${ratio.toFixed(1)} %`;
}

/**
 * Draw one stem: a vertical line from the 100 % line to the ratio and a dot
 * at the ratio. Out-of-band dots get a red ring. A ratio outside the axis
 * range is drawn at the edge with its real value printed beside the dot
 * (AI to the left, BP to the right, so two labels of a month never overlap).
 */
function Stem({
  cx,
  y100,
  yDot,
  ratio,
  inBand,
  clipped,
  color,
  labelSide
}: {
  cx: number;
  y100: number;
  yDot: number;
  ratio: number;
  inBand: boolean;
  clipped: boolean;
  color: string;
  labelSide: "left" | "right";
}) {
  // Text sits 11 px from the dot centre, on the requested side.
  return (
    <g>
      <line x1={cx} x2={cx} y1={y100} y2={yDot} stroke={color} strokeWidth={2.5} />
      {!inBand && <circle cx={cx} cy={yDot} r={8} fill="none" stroke={OUT_OF_BAND_COLOR} strokeWidth={2} />}
      <circle cx={cx} cy={yDot} r={4.5} fill={color} stroke="var(--app-surface)" strokeWidth={1} />
      {clipped && (
        <text
          x={labelSide === "left" ? cx - 11 : cx + 11}
          y={yDot + 4}
          textAnchor={labelSide === "left" ? "end" : "start"}
          fontSize={10}
          fontWeight={600}
          fill={OUT_OF_BAND_COLOR}
        >
          {Math.round(ratio)}%
        </text>
      )}
    </g>
  );
}

/**
 * Pick the side for a clipped-value label: the preferred side, unless the
 * label would leave the plot area (first or last month), then the other side.
 */
function labelSideFor(
  cx: number,
  preferred: "left" | "right",
  plotLeft: number,
  plotRight: number
): "left" | "right" {
  if (preferred === "left" && cx - 11 - LABEL_WIDTH_PX < plotLeft) return "right";
  if (preferred === "right" && cx + 11 + LABEL_WIDTH_PX > plotRight) return "left";
  return preferred;
}

/**
 * Layer rendered through Recharts <Customized>: reads the x and y scales of
 * the chart and draws the AI and BP stems of every closed month. The x
 * position is the month's point on the axis (the same point the trend chart
 * uses); AI sits a few pixels left of it and BP a few pixels right.
 */
function StemsLayer({ xAxisMap, yAxisMap, chartData, axis, showBp }: StemsLayerProps) {
  const xAxis = xAxisMap ? Object.values(xAxisMap)[0] : undefined;
  const yAxis = yAxisMap ? Object.values(yAxisMap)[0] : undefined;
  if (!xAxis || !yAxis) return null;

  const y100 = yAxis.scale(100);
  if (y100 === undefined) return null;
  /** Pixel y of a ratio, clipped to the axis range. */
  const yOf = (ratio: number) => yAxis.scale(Math.min(axis.max, Math.max(axis.min, ratio))) ?? y100;
  const isClipped = (ratio: number) => ratio > axis.max || ratio < axis.min;
  const aiOffset = showBp ? -STEM_SPACING_PX / 2 : 0;
  const bpOffset = STEM_SPACING_PX / 2;
  const plotLeft = xAxis.x ?? -Infinity;
  const plotRight = xAxis.x !== undefined && xAxis.width !== undefined ? xAxis.x + xAxis.width : Infinity;

  return (
    <g className="eff-stems">
      {chartData.map((d) => {
        const row = d.row;
        const x = xAxis.scale(d.monthLabel);
        if (!row || x === undefined) return null;
        return (
          <g key={d.target_month}>
            <Stem
              cx={x + aiOffset}
              y100={y100}
              yDot={yOf(row.ai_ratio)}
              ratio={row.ai_ratio}
              inBand={row.ai_in_band}
              clipped={isClipped(row.ai_ratio)}
              color={AI_COLOR}
              labelSide={labelSideFor(x + aiOffset, "left", plotLeft, plotRight)}
            />
            {showBp && row.bp_ratio !== null && (
              <Stem
                cx={x + bpOffset}
                y100={y100}
                yDot={yOf(row.bp_ratio)}
                ratio={row.bp_ratio}
                inBand={row.bp_in_band === true}
                clipped={isClipped(row.bp_ratio)}
                color={BP_COLOR}
                labelSide={labelSideFor(x + bpOffset, "right", plotLeft, plotRight)}
              />
            )}
          </g>
        );
      })}
    </g>
  );
}

/** Props of the custom tooltip (subset of what Recharts passes). */
interface EffTooltipProps {
  active?: boolean;
  payload?: Array<{ payload?: ChartDatum }>;
  currency: string;
}

/**
 * Tooltip, by month kind:
 * - closed month: actual, both forecasts with their ratio, and in/out of band;
 * - open month: "No actual yet" plus the AI and BP forecast amounts, so the
 *   value the BP committed is visible although no stem can be drawn;
 * - month without a point in the series: "No forecast for this month".
 */
function EffectivenessTooltip({ active, payload, currency }: EffTooltipProps) {
  const datum = payload?.[0]?.payload;
  if (!active || !datum) return null;
  if (datum.kind === "no_forecast") {
    return (
      <div className="eff-tooltip">
        <strong>{datum.monthLabel}</strong>
        <div className="muted">No forecast for this month</div>
      </div>
    );
  }
  if (datum.kind === "open" && datum.point) {
    const pt = datum.point;
    return (
      <div className="eff-tooltip">
        <strong>{datum.monthLabel}</strong>
        <div className="muted">No actual yet</div>
        <div style={{ color: AI_COLOR }}>AI: {fmtCompact(pt.ai_forecast, currency)}</div>
        <div style={{ color: BP_COLOR }}>
          BP: {pt.bp_forecast === null ? "no BP value" : fmtCompact(pt.bp_forecast, currency)}
        </div>
      </div>
    );
  }
  const row = datum.row;
  const bandText = (inBand: boolean | null) =>
    inBand === null ? "" : inBand ? " · in band" : " · out of band";
  return (
    <div className="eff-tooltip">
      <strong>{datum.monthLabel}</strong>
      {row ? (
        <>
          <div>Actual: {fmtCompact(row.actual, currency)}</div>
          <div style={{ color: AI_COLOR }}>
            AI: {fmtCompact(row.ai_forecast, currency)} · {fmtRatio(row.ai_ratio)}
            {bandText(row.ai_in_band)}
          </div>
          <div style={{ color: BP_COLOR }}>
            BP:{" "}
            {row.bp_forecast === null
              ? "no BP value"
              : `${fmtCompact(row.bp_forecast, currency)} · ${fmtRatio(row.bp_ratio)}${bandText(row.bp_in_band)}`}
          </div>
        </>
      ) : (
        <div className="muted">No actual yet</div>
      )}
    </div>
  );
}

/** One summary chip with an AI value and a BP value. */
function SummaryChip({
  label,
  ai,
  bp,
  hint
}: {
  label: string;
  ai: string;
  bp: string | null;
  /** Optional hover text explaining how the values are computed. */
  hint?: string;
}) {
  return (
    <span className="eff-chip" title={hint}>
      {label}: <strong style={{ color: AI_COLOR }}>AI {ai}</strong>
      {bp !== null && (
        <>
          {" "}vs <strong style={{ color: BP_COLOR }}>BP {bp}</strong>
        </>
      )}
    </span>
  );
}

/** "6/10" style count, or "—" when there are no months. */
function fmtCount(s: EffectivenessSummary): string {
  return s.n_months === 0 ? "—" : `${s.n_in_band}/${s.n_months}`;
}

export function ForecastEffectivenessChart({
  data,
  currency,
  height = 240,
  bpNote,
  title = "Cash receipts next month (settlement exposure): forecast ÷ actual per month",
  actualLabel = "actual bank receipts (FEBEP)",
  axisSeries
}: ForecastEffectivenessChartProps) {
  // Effectiveness rows exist only for closed months (actual > 0).
  const rows = buildEffectivenessRows(data);
  const rowByMonth = new Map(rows.map((r) => [r.target_month, r]));
  // The older month-end model is drawn, but it does not count in the summary.
  const summary = summarizeEffectiveness(rows.filter((r) => !r.is_month_end_model));
  const hasBp = summary.bp.n_months > 0;
  // Y range that fits the data (at least 60-140 %, at most 0-300 %).
  const axis = effectivenessAxis(rows);

  // X axis = months of this series plus those of the trend chart above (axisSeries),
  // so every stacked chart shows the same months at the same x positions.
  const pointByMonth = new Map(data.map((pt) => [pt.target_month, pt]));
  const chartData: ChartDatum[] = axisMonths(axisSeries, data).map((month) => {
    const point = pointByMonth.get(month) ?? null;
    const row = rowByMonth.get(month) ?? null;
    return {
      monthLabel: fmtMonth(month),
      target_month: month,
      point,
      row,
      kind: effectivenessMonthKind(point, row),
      tooltipAnchor: 100
    };
  });

  return (
    <div className="eff-chart">
      <div className="eff-chart-header">
        <strong>
          {title} (green band = {EFFECTIVENESS_BAND.low}–{EFFECTIVENESS_BAND.high} %)
        </strong>
        <div className="eff-chip-row">
          <SummaryChip
            label="Months in band"
            ai={fmtCount(summary.ai)}
            bp={hasBp ? fmtCount(summary.bp) : null}
          />
          <SummaryChip
            label="Share of months in band"
            hint="Months inside the band ÷ closed months with that forecast. It is not an accuracy percentage."
            ai={summary.ai.score_pct === null ? "—" : `${summary.ai.score_pct.toFixed(0)} %`}
            bp={hasBp && summary.bp.score_pct !== null ? `${summary.bp.score_pct.toFixed(0)} %` : null}
          />
          <SummaryChip
            label="Mean distance from 100 %"
            hint={
              `Average of |forecast ÷ actual − 100| over the closed months that have each forecast: ` +
              `AI ${summary.ai.n_months} month(s)` +
              (hasBp ? `, BP ${summary.bp.n_months} month(s).` : ".")
            }
            ai={
              summary.ai.mean_abs_distance_pts === null
                ? "—"
                : `${summary.ai.mean_abs_distance_pts.toFixed(1)} pts`
            }
            bp={
              hasBp && summary.bp.mean_abs_distance_pts !== null
                ? `${summary.bp.mean_abs_distance_pts.toFixed(1)} pts`
                : null
            }
          />
        </div>
      </div>

      {rows.length === 0 ? (
        <div className="muted eff-empty">
          No closed month with {actualLabel} yet, so effectiveness cannot be measured.
        </div>
      ) : (
        <div style={{ width: "100%", height }}>
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart
              data={chartData}
              margin={{ top: 16, right: 20, left: 6, bottom: 4 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="var(--app-border)" vertical={false} />
              <ReferenceArea
                y1={EFFECTIVENESS_BAND.low}
                y2={EFFECTIVENESS_BAND.high}
                fill={BAND_COLOR}
                fillOpacity={0.12}
                stroke="none"
                ifOverflow="hidden"
              />
              <ReferenceLine y={100} stroke="var(--app-text-muted)" strokeDasharray="4 4" />
              <XAxis dataKey="monthLabel" tick={{ fontSize: 12, fill: "var(--app-text-muted)" }} />
              <YAxis
                domain={[axis.min, axis.max]}
                ticks={axis.ticks}
                allowDataOverflow
                tickFormatter={(v: number) => `${v}%`}
                tick={{ fontSize: 12, fill: "var(--app-text-muted)" }}
                // Same width as the trend chart's y axis, so the plot areas line up;
                // the rotated title fits in the space left of the tick labels.
                width={78}
                label={{
                  value: Y_AXIS_LABEL,
                  angle: -90,
                  position: "insideLeft",
                  style: { textAnchor: "middle", fontSize: 11, fill: "var(--app-text-muted)" }
                }}
              />
              <Tooltip
                cursor={{ stroke: "var(--app-text-muted)", strokeOpacity: 0.3 }}
                content={<EffectivenessTooltip currency={currency} />}
              />
              {/* Invisible line: gives the tooltip a point per month; the stems are drawn below */}
              <Line
                dataKey="tooltipAnchor"
                stroke="none"
                dot={false}
                activeDot={false}
                legendType="none"
                isAnimationActive={false}
              />
              <Customized component={<StemsLayer chartData={chartData} axis={axis} showBp={hasBp} />} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      )}

      <div className="muted eff-caption">
        <span>
          <span className="eff-legend-dot" style={{ backgroundColor: AI_COLOR }} /> <AiLabel>AI forecast</AiLabel>{" "}
          {hasBp && (
            <>
              <span className="eff-legend-dot" style={{ backgroundColor: BP_COLOR }} /> BP forecast{" "}
            </>
          )}
          <span className="eff-legend-ring" /> outside the band
        </span>
        <span>
          Effectiveness = forecast ÷ {actualLabel}. Inside {EFFECTIVENESS_BAND.low}–
          {EFFECTIVENESS_BAND.high} % counts as effective; above 100 % = over-hedged, below = under-hedged.
        </span>
        {!hasBp && <span>No BP forecast is available for these closed months, so only the AI forecast is shown.</span>}
        {hasBp && bpNote && <span>{bpNote}</span>}
      </div>
    </div>
  );
}
