import {
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";

import type { TimeSeriesPoint } from "../types/workbench";
import { bandCalibrationLabel } from "../utils/bandCalibration";
import { fmtCompact, fmtCompactRange, fmtMonth } from "../utils/format";
import { aiLegendFormatter } from "./AiLabel";

interface ForecastTrendChartProps {
  data: TimeSeriesPoint[];
  currency: string;
  cutoffCycle?: string;
  height?: number;
}

export function ForecastTrendChart({
  data,
  currency,
  cutoffCycle,
  height = 330
}: ForecastTrendChartProps) {
  const chartData = data.map((pt) => {
    const p10 = pt.p10 ?? pt.ai_forecast;
    const p90 = pt.p90 ?? pt.ai_forecast;
    return {
      ...pt,
      monthLabel: fmtMonth(pt.target_month),
      bandBase: Math.max(0, p10),
      bandSpan: Math.max(0, p90 - p10)
    };
  });

  const cutoffLabel = cutoffCycle
    ? chartData.find((d) => d.origin_cycle === cutoffCycle)?.monthLabel
    : undefined;

  // Months of the older model that forecast from the last day of the month.
  const monthEndLabels = chartData.filter((d) => d.is_month_end_model).map((d) => d.monthLabel);
  const hasApproximateBand = data.some((pt) => pt.band_is_approximate);

  return (
    <div>
      <div style={{ width: "100%", height }}>
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={chartData} margin={{ top: 12, right: 20, left: 6, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--app-border)" />
            <XAxis dataKey="monthLabel" tick={{ fontSize: 12, fill: "var(--app-text-muted)" }} />
            <YAxis
              tickFormatter={(v: number) => fmtCompact(v, currency)}
              tick={{ fontSize: 12, fill: "var(--app-text-muted)" }}
              width={78}
            />
            <Tooltip
              formatter={(value: unknown, name: string, item: { payload?: TimeSeriesPoint }) => {
                if (name === "bandBase" || name === "bandSpan") return [null, null];
                if (name === "AI Forecast" && item?.payload) {
                  const p = item.payload;
                  const calib = bandCalibrationLabel(p);
                  const rangeStr =
                    p.p10 != null && p.p90 != null
                      ? ` (${p.band_is_approximate ? "approximate " : ""}P10–P90: ${fmtCompactRange(p.p10, p.p90, currency)}${calib ? `; ${calib}` : ""})`
                      : " (no P10–P90 range)";
                  return [`${fmtCompact(Number(value), currency)}${rangeStr}`, name];
                }
                return [fmtCompact(Number(value), currency), name];
              }}
              contentStyle={{
                borderRadius: "8px",
                border: "1px solid var(--app-border)",
                fontSize: "0.82rem"
              }}
            />
            {/* AI series get the AI marker in the legend (components/AiLabel.tsx) */}
            <Legend wrapperStyle={{ fontSize: "0.8rem" }} formatter={aiLegendFormatter} />

            {/* Shaded P10-P90 uncertainty band around AI Forecast (omitted from legend) */}
            <Area
              type="monotone"
              dataKey="bandBase"
              stackId="band"
              stroke="none"
              fill="transparent"
              legendType="none"
              isAnimationActive={false}
            />
            <Area
              type="monotone"
              dataKey="bandSpan"
              stackId="band"
              stroke="none"
              fill="var(--app-brand)"
              fillOpacity={0.14}
              legendType="none"
              isAnimationActive={false}
            />

            {cutoffLabel && (
              <ReferenceLine
                x={cutoffLabel}
                stroke="var(--app-text-muted)"
                strokeDasharray="4 4"
                label={{ value: "Active Forecast", position: "top", fill: "var(--app-text-muted)", fontSize: 11 }}
              />
            )}

            {monthEndLabels.map((label) => (
              <ReferenceLine
                key={label}
                x={label}
                stroke="var(--app-text-muted)"
                strokeDasharray="2 4"
                label={{ value: "Month-end model", position: "insideTop", fill: "var(--app-text-muted)", fontSize: 11 }}
              />
            ))}

            <Line
              type="monotone"
              dataKey="actual"
              name="Actual Bank Receipts (FEBEP)"
              stroke="var(--app-positive)"
              strokeWidth={2.5}
              dot={{ r: 3.5 }}
              connectNulls={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="ai_forecast"
              name="AI Forecast"
              stroke="var(--app-brand)"
              strokeWidth={2.4}
              strokeDasharray="6 3"
              dot={{ r: 3.5 }}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="bp_forecast"
              name="BP Forecast (closed months: legacy baseline, pre-AI process)"
              stroke="var(--app-series-bp)"
              strokeWidth={2}
              dot={{ r: 4, fill: "var(--app-series-bp)" }}
              connectNulls={false}
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <div className="muted" style={{ textAlign: "right", fontSize: "0.75rem", marginTop: "0.2rem" }}>
        Shaded blue area: the AI P10–P90 range. Its width is learned from the errors of earlier
        forecasts; hover a month to see how many were available.
        {hasApproximateBand &&
          " Months marked approximate in the tooltip add up the ranges of the currencies, which is too wide."}
        {monthEndLabels.length > 0 &&
          " The month-end model (older, forecast from the last day of the month) is drawn but left out of every indicator."}
      </div>
    </div>
  );
}
