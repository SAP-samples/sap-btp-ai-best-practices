/**
 * Tests of the forecast effectiveness calculation (forecast / actual vs the
 * 80-120 % band) used by ForecastEffectivenessChart.
 *
 * Run from ui/:
 *   npm test
 */
import test from "node:test";
import assert from "node:assert/strict";

import {
  axisMonths,
  buildEffectivenessRows,
  effectivenessAxis,
  effectivenessMonthKind,
  effectivenessRatioPct,
  isInBand,
  summarizeEffectiveness
} from "../src/utils/forecastEffectiveness.ts";
import type { TimeSeriesPoint } from "../src/types/workbench.ts";

/** Build a minimal monthly point; only the fields the calculation reads matter. */
function point(
  target_month: string,
  actual: number | null,
  ai_forecast: number,
  bp_forecast: number | null
): TimeSeriesPoint {
  return {
    origin_cycle: target_month,
    target_month,
    actual,
    ai_forecast,
    bp_forecast,
    fbl5n_baseline: null,
    p10: null,
    p90: null
  };
}

test("ratio is forecast / actual x 100", () => {
  assert.equal(effectivenessRatioPct(9, 10), 90);
  assert.ok(Math.abs((effectivenessRatioPct(15.2, 21.5) ?? 0) - 70.6977) < 1e-3);
});

test("ratio is null for missing values and zero or negative actuals", () => {
  assert.equal(effectivenessRatioPct(null, 10), null);
  assert.equal(effectivenessRatioPct(5, null), null);
  assert.equal(effectivenessRatioPct(5, 0), null);
  assert.equal(effectivenessRatioPct(5, -3), null);
});

test("band limits 80 and 120 count as inside", () => {
  assert.equal(isInBand(80), true);
  assert.equal(isInBand(120), true);
  assert.equal(isInBand(100), true);
  assert.equal(isInBand(79.9), false);
  assert.equal(isInBand(120.1), false);
});

test("rows skip months without an actual or with a zero actual", () => {
  const rows = buildEffectivenessRows([
    point("2026-02", 10, 9, 13),
    point("2026-01", 0, 5, 5),
    point("2026-03", null, 7, null)
  ]);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].target_month, "2026-02");
  assert.equal(rows[0].ai_ratio, 90);
  assert.equal(rows[0].ai_in_band, true);
  assert.equal(rows[0].bp_ratio, 130);
  assert.equal(rows[0].bp_in_band, false);
});

test("rows are sorted by target month", () => {
  const rows = buildEffectivenessRows([point("2026-03", 10, 10, null), point("2025-12", 10, 10, null)]);
  assert.deepEqual(
    rows.map((r) => r.target_month),
    ["2025-12", "2026-03"]
  );
});

test("summary counts AI and BP separately when BP is missing for some months", () => {
  const rows = buildEffectivenessRows([
    point("2026-01", 100, 90, 110), // AI 90 in, BP 110 in
    point("2026-02", 100, 150, 70), // AI 150 out, BP 70 out
    point("2026-03", 100, 105, null) // AI 105 in, no BP
  ]);
  const s = summarizeEffectiveness(rows);
  assert.equal(s.ai.n_months, 3);
  assert.equal(s.ai.n_in_band, 2);
  assert.ok(Math.abs((s.ai.score_pct ?? 0) - 66.6667) < 1e-3);
  assert.ok(Math.abs((s.ai.mean_abs_distance_pts ?? 0) - (10 + 50 + 5) / 3) < 1e-9);
  assert.equal(s.bp.n_months, 2);
  assert.equal(s.bp.n_in_band, 1);
  assert.equal(s.bp.score_pct, 50);
  assert.ok(Math.abs((s.bp.mean_abs_distance_pts ?? 0) - 20) < 1e-9);
});

test("summary of no months has null score and distance", () => {
  const s = summarizeEffectiveness([]);
  assert.deepEqual(s.ai, { n_months: 0, n_in_band: 0, score_pct: null, mean_abs_distance_pts: null });
  assert.deepEqual(s.bp, { n_months: 0, n_in_band: 0, score_pct: null, mean_abs_distance_pts: null });
});

test("axis keeps at least 60-140 % when every month is close to 100 %", () => {
  const axis = effectivenessAxis(buildEffectivenessRows([point("2026-01", 100, 98, 103)]));
  assert.equal(axis.min, 60);
  assert.equal(axis.max, 140);
  assert.deepEqual(axis.ticks, [60, 80, 100, 120, 140]);
});

test("axis grows to fit a high ratio instead of cutting it", () => {
  // AI 72 %, BP 180 %: needs 60-185 %, span 125 -> step 25, rounded out to 50-200 %
  const axis = effectivenessAxis(buildEffectivenessRows([point("2026-01", 100, 72, 180)]));
  assert.equal(axis.min, 50);
  assert.equal(axis.max, 200);
  assert.deepEqual(axis.ticks, [50, 75, 100, 125, 150, 175, 200]);
});

test("axis stops at 0-300 % for extreme ratios and always includes 100", () => {
  const axis = effectivenessAxis(buildEffectivenessRows([point("2026-01", 100, 20, 650)]));
  assert.equal(axis.min, 0);
  assert.equal(axis.max, 300);
  assert.ok(axis.ticks.includes(100));
  assert.equal(axis.ticks[axis.ticks.length - 1], 300);
});

test("axis of no rows is the minimum 60-140 % range", () => {
  const axis = effectivenessAxis([]);
  assert.equal(axis.min, 60);
  assert.equal(axis.max, 140);
});

test("axis months are the sorted union of the trend series and the chart's own series", () => {
  const trend = [point("2025-11", 1, 1, null), point("2025-12", 1, 1, null), point("2026-02", 1, 1, null)];
  const invoices = [point("2026-02", 1, 1, null), point("2026-03", 1, 1, null)];
  assert.deepEqual(axisMonths(trend, invoices), ["2025-11", "2025-12", "2026-02", "2026-03"]);
});

test("axis months without a trend series are the chart's own months, sorted and distinct", () => {
  const data = [point("2026-03", 1, 1, null), point("2026-01", 1, 1, null), point("2026-03", 1, 1, null)];
  assert.deepEqual(axisMonths(undefined, data), ["2026-01", "2026-03"]);
  assert.deepEqual(axisMonths([], []), []);
});

test("month kind separates closed months, months without actual and months without forecast", () => {
  const closed = point("2026-02", 100, 90, null);
  const open = point("2026-09", null, 90, 95);
  const [row] = buildEffectivenessRows([closed]);
  assert.equal(effectivenessMonthKind(closed, row), "closed");
  assert.equal(effectivenessMonthKind(open, null), "open");
  assert.equal(effectivenessMonthKind(undefined, null), "no_forecast");
});
