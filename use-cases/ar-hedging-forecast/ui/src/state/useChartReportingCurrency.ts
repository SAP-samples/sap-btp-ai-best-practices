/**
 * State of the "Show in EUR" switch of the Receipt Tracking charts (BP monitoring, HM monitoring, Auditor
 * oversight).
 *
 * A single-currency chart is drawn in document currency (CHF, DKK, ...). With the switch on, every point is
 * multiplied by its own `fx_rate_to_reporting` (the cycle-month rate stored on the forecast line), so the
 * chart shows the same EUR amounts as the portfolio totals. Forecast ÷ actual ratios do not change because
 * both sides use the same rate. Portfolio views are already in EUR: the switch is not offered there.
 */

import { useState } from "react";

import type { TimeSeriesPoint } from "../types/workbench";
import { convertSeries, seriesHasReportingRates } from "../utils/reportingCurrency";

/** What a page needs to draw the switch and the charts. */
export interface ChartReportingView {
  /** True when the switch is shown (single-currency view, currency not already the reporting one). */
  canSwitch: boolean;
  /** True when every point has a rate (otherwise the switch is disabled). */
  available: boolean;
  /** True when the charts are drawn in the reporting currency. */
  active: boolean;
  /** Turn the switch on or off. */
  setActive: (on: boolean) => void;
  /** Currency of the charts. */
  currency: string;
  /** Converts a series when the switch is on; returns it unchanged otherwise. */
  convert: (points: TimeSeriesPoint[]) => TimeSeriesPoint[];
}

/**
 * Switch state and conversion for one chart card.
 *
 * @param docCurrency   currency of the single-currency view, or null for a portfolio view (already EUR).
 * @param series        cash series of the view (decides whether rates are available).
 * @param reportingCcy  reporting currency (REPORTING_CURRENCY of the API).
 * @param portfolioCcy  currency of the portfolio view (default "EUR").
 * @returns the view; the switch state is kept when the user picks another currency.
 */
export function useChartReportingCurrency(
  docCurrency: string | null,
  series: TimeSeriesPoint[],
  reportingCcy: string,
  portfolioCcy = "EUR"
): ChartReportingView {
  const [on, setOn] = useState(false);
  const canSwitch = docCurrency !== null && docCurrency !== reportingCcy;
  const available = canSwitch && seriesHasReportingRates(series);
  const active = on && available;
  return {
    canSwitch,
    available,
    active,
    setActive: setOn,
    currency: docCurrency === null ? portfolioCcy : active ? reportingCcy : docCurrency,
    convert: (points) => convertSeries(points, active)
  };
}
