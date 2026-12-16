/**
 * Tests of the customer names added to the AI text and of the reporting-currency conversion of chart series.
 *
 * Run from ui/:
 *   npm test
 */
import test from "node:test";
import assert from "node:assert/strict";

import { withCustomerNames } from "../src/utils/customerNames.ts";
import { convertSeries, seriesHasReportingRates } from "../src/utils/reportingCurrency.ts";
import type { TimeSeriesPoint } from "../src/types/workbench.ts";

const NAMES = { "0100000001": "Example Customer A", "0100000002": "Example Customer B" };

test("known account numbers get their name, unknown ones stay as they are", () => {
  const text = "Confirm timing for accounts 0100000001 (CHF 1.17M open), 0100000002 and 0100000009.";
  assert.equal(
    withCustomerNames(text, NAMES),
    "Confirm timing for accounts 0100000001 (Example Customer A) (CHF 1.17M open), 0100000002 (Example Customer B) and 0100000009."
  );
});

test("numbers without leading zeros are found, amounts and named accounts are left alone", () => {
  assert.equal(withCustomerNames("account 100000001", NAMES), "account 100000001 (Example Customer A)");
  assert.equal(withCustomerNames("CHF 4.43M and 7.4%", NAMES), "CHF 4.43M and 7.4%");
  const already = "0100000001 (Example Customer A) pays late";
  assert.equal(withCustomerNames(already, NAMES), already);
  assert.equal(withCustomerNames("0100000001", undefined), "0100000001");
});

const point = (over: Partial<TimeSeriesPoint>): TimeSeriesPoint => ({
  origin_cycle: "2026-09",
  target_month: "2026-10",
  actual: 100,
  ai_forecast: 110,
  bp_forecast: null,
  fbl5n_baseline: 90,
  p10: 80,
  p90: 140,
  fx_rate_to_reporting: 2,
  ...over
});

test("each point is converted with its own rate and ratios do not change", () => {
  const series = [point({}), point({ target_month: "2026-11", fx_rate_to_reporting: 0.5 })];
  const out = convertSeries(series, true);
  assert.deepEqual([out[0].actual, out[0].ai_forecast, out[0].bp_forecast, out[0].p10, out[0].p90], [200, 220, null, 160, 280]);
  assert.equal(out[1].ai_forecast, 55);
  assert.equal(out[0].ai_forecast / (out[0].actual as number), 110 / 100);
  assert.equal(series[0].ai_forecast, 110, "the input is not modified");
  assert.equal(convertSeries(series, false), series);
});

test("the switch is offered only when every point has a rate", () => {
  assert.equal(seriesHasReportingRates([point({})]), true);
  assert.equal(seriesHasReportingRates([point({}), point({ fx_rate_to_reporting: null })]), false);
  assert.equal(seriesHasReportingRates([]), false);
});
