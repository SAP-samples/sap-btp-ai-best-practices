/**
 * Tests of the text that shows the forecast errors.
 *
 * Run from ui/:
 *   npm test
 */
import test from "node:test";
import assert from "node:assert/strict";

import type { AccuracyMetrics } from "../src/types/workbench.ts";
import { nettedErrorsText } from "../src/utils/format.ts";
import { buildEffectivenessRows } from "../src/utils/forecastEffectiveness.ts";

/** Errors with the fields the text reads. */
function metrics(wape_pct: number | null, matched_months: number, n_months: number): AccuracyMetrics {
  return {
    n_months, matched_months, wape_pct, actual_total: 0, forecast_total: 0, bias_pct: 0, asym_cost: 0, months_over_10pct: 0,
    max_excess_pct: 0, accuracy_band: "good", wape_by_currency_pct: wape_pct, asym_cost_by_currency: 0, accuracy_band_by_currency: "good"
  };
}

test("both forecasts and the months they share", () => {
  assert.equal(
    nettedErrorsText(metrics(9.6, 6, 6), metrics(28.1, 6, 6), "Legacy"),
    "Netted over currencies: AI 9.6% · Legacy 28.1% (6 months with both)"
  );
});

test("the AI alone when the other forecast does not exist", () => {
  assert.match(nettedErrorsText(metrics(9.6, 0, 7), metrics(null, 0, 0), "Legacy"), /9\.6% \(7 closed months; no Legacy values\)/);
});

test("the month-end model is marked in the effectiveness rows", () => {
  const base = { origin_cycle: "2026-07", target_month: "2026-08", actual: 10, ai_forecast: 9, bp_forecast: null, fbl5n_baseline: null, p10: null, p90: null };
  assert.deepEqual(
    buildEffectivenessRows([{ ...base, is_month_end_model: true }, { ...base, target_month: "2026-09" }]).map((r) => r.is_month_end_model),
    [true, false]
  );
});
