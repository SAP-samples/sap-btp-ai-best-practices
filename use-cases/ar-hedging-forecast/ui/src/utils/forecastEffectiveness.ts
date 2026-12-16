/**
 * Forecast effectiveness against the 80-120 % rule.
 *
 * Treasury judges a hedge of committed exposures as effective when the
 * hedged amount stays between 80 % and 120 % of what really happened. Here the
 * hedged amount is the cash-receipt forecast and the real exposure is the
 * actual bank receipts (FEBEP) of the same month:
 *
 *   effectiveness % = forecast / actual x 100
 *
 * Example: forecast 9.0 M, actual 10.0 M -> 90 %, inside the band (effective).
 * Forecast 15.2 M, actual 21.5 M -> 70.7 %, outside the band (under-hedged).
 *
 * Above 100 % means the forecast was too high (over-hedged); below 100 % means
 * it was too low (under-hedged).
 *
 * This module has no runtime imports so it can run in the browser and under
 * `node --test` without a bundler.
 */

import type { TimeSeriesPoint } from "../types/workbench";

/** Lower and upper limit (in %) of the effectiveness band. Both limits count as inside. */
export const EFFECTIVENESS_BAND = { low: 80, high: 120 } as const;

/** One closed month with the effectiveness of the AI and BP forecasts. */
export interface EffectivenessRow {
  /** Forecast cycle that produced the month +1 forecast (YYYY-MM). */
  origin_cycle: string;
  /** Month the forecast is for (YYYY-MM). */
  target_month: string;
  /** Actual bank receipts (FEBEP) of the month; always > 0 in a row. */
  actual: number;
  /** AI forecast amount. */
  ai_forecast: number;
  /** BP forecast amount, or null when the month has no BP value. */
  bp_forecast: number | null;
  /** AI forecast / actual x 100. */
  ai_ratio: number;
  /** BP forecast / actual x 100, or null when there is no BP value. */
  bp_ratio: number | null;
  /** True when the AI ratio is inside 80-120 %. */
  ai_in_band: boolean;
  /** True when the BP ratio is inside 80-120 %; null when there is no BP value. */
  bp_in_band: boolean | null;
  /** Older model that forecast from the last day of the month; not counted in the summary. */
  is_month_end_model: boolean;
}

/** Summary of one forecast source (AI or BP) across the closed months. */
export interface EffectivenessSummary {
  /** Number of closed months with a ratio for this source. */
  n_months: number;
  /** Number of those months inside the 80-120 % band. */
  n_in_band: number;
  /**
   * Effectiveness score: each month scores 100 when inside the band and 0
   * when outside; this is the average (n_in_band / n_months x 100).
   * Null when there are no months.
   */
  score_pct: number | null;
  /** Average distance from 100 % in percentage points (mean |ratio - 100|). Null when there are no months. */
  mean_abs_distance_pts: number | null;
}

/**
 * Compute forecast / actual x 100.
 *
 * @param forecast Forecast amount (may be null or undefined).
 * @param actual   Actual bank receipts (may be null or undefined).
 * @returns The ratio in %, or null when a value is missing or the actual is
 *          zero or negative (the ratio has no meaning then).
 */
export function effectivenessRatioPct(
  forecast: number | null | undefined,
  actual: number | null | undefined
): number | null {
  if (forecast === null || forecast === undefined || Number.isNaN(forecast)) return null;
  if (actual === null || actual === undefined || Number.isNaN(actual) || actual <= 0) return null;
  return (forecast / actual) * 100;
}

/**
 * Check whether a ratio sits inside the 80-120 % band (limits included).
 *
 * @param ratioPct Effectiveness ratio in %.
 * @returns True when 80 <= ratio <= 120.
 */
export function isInBand(ratioPct: number): boolean {
  return ratioPct >= EFFECTIVENESS_BAND.low && ratioPct <= EFFECTIVENESS_BAND.high;
}

/**
 * Turn a monthly series into effectiveness rows.
 *
 * Months without an actual (open or future months) or with an actual of zero
 * or less are left out: their ratio is undefined, and counting them as misses
 * would distort the score.
 *
 * @param series Monthly points as sent by the monitoring and audit endpoints.
 * @returns One row per closed month, sorted by target month.
 */
export function buildEffectivenessRows(series: TimeSeriesPoint[]): EffectivenessRow[] {
  const rows: EffectivenessRow[] = [];
  for (const pt of series) {
    const aiRatio = effectivenessRatioPct(pt.ai_forecast, pt.actual);
    if (aiRatio === null || pt.actual === null) continue;
    const bpRatio = effectivenessRatioPct(pt.bp_forecast, pt.actual);
    rows.push({
      origin_cycle: pt.origin_cycle,
      target_month: pt.target_month,
      actual: pt.actual,
      ai_forecast: pt.ai_forecast,
      bp_forecast: pt.bp_forecast,
      ai_ratio: aiRatio,
      bp_ratio: bpRatio,
      ai_in_band: isInBand(aiRatio),
      bp_in_band: bpRatio === null ? null : isInBand(bpRatio),
      is_month_end_model: pt.is_month_end_model ?? false
    });
  }
  return rows.sort((a, b) => a.target_month.localeCompare(b.target_month));
}

/**
 * Summarise a list of ratios (one source) into counts, score and distance.
 *
 * @param ratios Effectiveness ratios in %.
 * @returns The summary; score and distance are null when the list is empty.
 */
function summarizeRatios(ratios: number[]): EffectivenessSummary {
  const n = ratios.length;
  if (n === 0) {
    return { n_months: 0, n_in_band: 0, score_pct: null, mean_abs_distance_pts: null };
  }
  const inBand = ratios.filter(isInBand).length;
  const distance = ratios.reduce((acc, r) => acc + Math.abs(r - 100), 0) / n;
  return {
    n_months: n,
    n_in_band: inBand,
    score_pct: (inBand / n) * 100,
    mean_abs_distance_pts: distance
  };
}

/**
 * Limits of the chart's y axis (in %).
 *
 * - `minLow` / `minHigh`: the axis always shows at least 60-140 %, so the
 *   80-120 % band keeps a readable size even when every month is close to 100 %.
 * - `floor` / `ceiling`: the axis never goes below 0 % or above 300 %. A single
 *   extreme month (e.g. forecast 6x the actual) would otherwise squash all other
 *   months into a thin line; values beyond the ceiling are clipped and labelled.
 * - `headroom`: extra points above the highest and below the lowest value, so
 *   the dot and its out-of-band ring are not cut by the plot edge.
 */
export const EFFECTIVENESS_AXIS_LIMITS = {
  floor: 0,
  ceiling: 300,
  minLow: 60,
  minHigh: 140,
  headroom: 5
} as const;

/** Y-axis range and tick values for the effectiveness chart. */
export interface EffectivenessAxis {
  /** Lowest value shown (%). */
  min: number;
  /** Highest value shown (%). */
  max: number;
  /** Tick values (%), ascending; always includes 100. */
  ticks: number[];
}

/**
 * Compute a y-axis range that fits the AI and BP ratios of the given rows.
 *
 * The range covers every ratio plus a little headroom, never less than
 * 60-140 % and never beyond 0-300 %. The tick step (20, 25 or 50 points) grows
 * with the range so the axis keeps about 5-8 ticks, and the range is rounded
 * to whole steps.
 *
 * Example: ratios between 72 % and 180 % -> needed range 60-185 % (span 125),
 * so ticks every 25 and the range is rounded out to 50-200 %.
 *
 * @param rows Rows from buildEffectivenessRows.
 * @returns The axis range and ticks.
 */
export function effectivenessAxis(rows: EffectivenessRow[]): EffectivenessAxis {
  const L = EFFECTIVENESS_AXIS_LIMITS;
  const ratios = rows.flatMap((r) => (r.bp_ratio === null ? [r.ai_ratio] : [r.ai_ratio, r.bp_ratio]));

  const high = Math.min(L.ceiling, Math.max(L.minHigh, ...ratios.map((r) => r + L.headroom)));
  const low = Math.max(L.floor, Math.min(L.minLow, ...ratios.map((r) => r - L.headroom)));

  const span = high - low;
  const step = span <= 120 ? 20 : span <= 200 ? 25 : 50;
  const min = Math.max(L.floor, Math.floor(low / step) * step);
  const max = Math.min(L.ceiling, Math.ceil(high / step) * step);

  const ticks: number[] = [];
  for (let v = min; v <= max; v += step) ticks.push(v);
  if (!ticks.includes(100)) ticks.push(100);
  ticks.sort((a, b) => a - b);

  return { min, max, ticks };
}

/**
 * Summarise the AI and BP effectiveness separately.
 *
 * BP is counted only over months that have a BP value, so the AI and BP
 * month counts can differ (e.g. "AI 6/10 vs BP 5/9").
 *
 * @param rows Rows from buildEffectivenessRows.
 * @returns `{ ai, bp }` summaries.
 */
export function summarizeEffectiveness(rows: EffectivenessRow[]): {
  ai: EffectivenessSummary;
  bp: EffectivenessSummary;
} {
  return {
    ai: summarizeRatios(rows.map((r) => r.ai_ratio)),
    bp: summarizeRatios(rows.flatMap((r) => (r.bp_ratio === null ? [] : [r.bp_ratio])))
  };
}

/**
 * X-axis months for an effectiveness chart that is stacked under the trend chart.
 *
 * The trend chart shows every month of the cash series (closed, open and the
 * forward horizons). The invoice-posting series only has the months for which
 * an AI invoice forecast exists, so on its own it would start and end at other
 * months. Using the union of both lists keeps the stacked charts on the same
 * months, so a month sits at the same x position in every chart.
 *
 * @param axisSeries Series of the chart the axis must line up with (usually the
 *                   trend-chart series); undefined means "use only `data`".
 * @param data       The chart's own series.
 * @returns Distinct target months (YYYY-MM), ascending.
 */
export function axisMonths(
  axisSeries: Pick<TimeSeriesPoint, "target_month">[] | undefined,
  data: Pick<TimeSeriesPoint, "target_month">[]
): string[] {
  const months = new Set<string>();
  for (const pt of axisSeries ?? []) months.add(pt.target_month);
  for (const pt of data) months.add(pt.target_month);
  return [...months].sort((a, b) => a.localeCompare(b));
}

/**
 * What the chart can say about one x-axis month.
 *
 * - `closed`: the month has an actual, so it has an effectiveness row (a stem).
 * - `open`: the series has a forecast for the month but no actual yet (the
 *   open month, a future month, or an actual that is not loaded yet).
 * - `no_forecast`: the series has no point at all for the month. Example: on
 *   the invoice-posting chart, Nov 2025 to Jan 2026 are closed months, but no
 *   AI invoice forecast was stored for them.
 */
export type EffectivenessMonthKind = "closed" | "open" | "no_forecast";

/**
 * Classify a month for the chart tooltip.
 *
 * @param point The series point of the month, or null/undefined when the series has none.
 * @param row   The effectiveness row of the month, or null/undefined when it has none.
 * @returns The month kind (see EffectivenessMonthKind).
 */
export function effectivenessMonthKind(
  point: TimeSeriesPoint | null | undefined,
  row: EffectivenessRow | null | undefined
): EffectivenessMonthKind {
  if (row) return "closed";
  return point ? "open" : "no_forecast";
}
