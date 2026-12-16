/**
 * Reporting-currency switch helpers.
 *
 * The API stores and returns amounts in document currency (CHF, DKK, GBP, ...). The screens can switch
 * them to the reporting currency (environment variable REPORTING_CURRENCY of the API, default EUR).
 * The API gives the rate with each line or chart point as `fx_rate_to_reporting`: the rate of the cycle
 * month stored on the forecast line (SAP TCURR via ARCF_FX_RATE_MONTHLY). The switched amounts therefore
 * equal the EUR figures the app already shows elsewhere (grid, "6 Hedged FX Total").
 */

import type { TimeSeriesPoint } from "../types/workbench";

/** Reporting currency used when the session has not loaded yet (the hook is state/useReportingCurrency.ts). */
export const DEFAULT_REPORTING_CURRENCY = "EUR";

/**
 * Convert one amount with a rate, keeping missing values missing.
 *
 * @param value amount in document currency (null/undefined stays as is).
 * @param rate  units of reporting currency per unit of document currency.
 * @returns the converted amount, or the input when it is missing.
 */
export function convertAmount<T extends number | null | undefined>(value: T, rate: number): T {
  if (value === null || value === undefined || Number.isNaN(value)) return value;
  return (value * rate) as T;
}

/**
 * True when every point of a series carries a usable reporting rate (the switch can be offered).
 *
 * @param points chart points from the monitoring payload.
 */
export function seriesHasReportingRates(points: TimeSeriesPoint[]): boolean {
  return points.length > 0 && points.every((p) => typeof p.fx_rate_to_reporting === "number" && p.fx_rate_to_reporting > 0);
}

/**
 * Convert a chart series to the reporting currency, point by point.
 *
 * Each point uses its own rate (the run that produced it), like the stored EUR portfolio series. Forecast,
 * actual and band are multiplied by the same rate, so ratios such as forecast ÷ actual do not change.
 *
 * @param points  series in document currency.
 * @param enabled false returns the series unchanged.
 * @returns a new array of converted points (the input is not modified). Points without a rate are returned
 *          unchanged; callers only enable the switch when `seriesHasReportingRates` is true.
 */
export function convertSeries(points: TimeSeriesPoint[], enabled: boolean): TimeSeriesPoint[] {
  if (!enabled) return points;
  return points.map((p) => {
    const rate = p.fx_rate_to_reporting;
    if (typeof rate !== "number" || !(rate > 0)) return p;
    return {
      ...p,
      actual: convertAmount(p.actual, rate),
      ai_forecast: convertAmount(p.ai_forecast, rate),
      bp_forecast: convertAmount(p.bp_forecast, rate),
      fbl5n_baseline: convertAmount(p.fbl5n_baseline, rate),
      p10: convertAmount(p.p10, rate),
      p90: convertAmount(p.p90, rate)
    };
  });
}
