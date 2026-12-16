/**
 * Tests of the "Data source" popover texts (src/utils/dataSources.ts).
 *
 * The texts must only restate stored values and say so when a value is missing.
 *
 * Run from ui/:
 *   npm test
 */
import test from "node:test";
import assert from "node:assert/strict";

import type { SubmissionLine } from "../src/types/workbench.ts";
import {
  aiTotalSource,
  confidenceSource,
  forecastSource,
  lineSourceParts,
  postingsSource,
  provenanceText,
  rangeSource,
  SOURCE_LABELS
} from "../src/utils/dataSources.ts";

/** Minimal submission line: only the fields the builders read are meaningful. */
function line(over: Partial<SubmissionLine>): SubmissionLine {
  return {
    currency: "CHF",
    is_hedged_fx: true,
    ai_open_invoices: 0,
    ai_open_orders: 0,
    ai_sales_plan: 0,
    ai_unlinked_cash: 0,
    ai_baseline_dc: 0,
    ai_total_eur: 0,
    ...over
  } as SubmissionLine;
}

test("provenance: id is shortened, missing parts are left out", () => {
  assert.equal(
    provenanceText({ run_id: "01bc929c-f8a7-4e66", cutoff_date: "2026-10-27" }),
    "Model run 01bc929c, using data up to the cut-off date 2026-10-27."
  );
  assert.equal(provenanceText({ run_id: "abcdef123456" }), "Model run abcdef12.");
  assert.equal(provenanceText({ cutoff_date: "2026-10-27" }), "Data up to the cut-off date 2026-10-27.");
  assert.equal(provenanceText(null), null);
});

test("forecast: lists every source with its share and the run", () => {
  const parts = lineSourceParts(
    line({ ai_open_invoices: 75, ai_open_orders: 20, ai_sales_plan: 5, ai_unlinked_cash: 0 })
  );
  const c = forecastSource({ currency: "CHF", value: 100, parts, run: { run_id: "12345678x", cutoff_date: "2026-10-27" } });
  assert.equal(c.title, "AI Forecast");
  assert.match(c.paragraphs[0], /added up from 4 sources/);
  assert.deepEqual(
    c.rows?.map((r) => r.label),
    [SOURCE_LABELS.open_invoices, SOURCE_LABELS.open_orders, SOURCE_LABELS.sales_plan, SOURCE_LABELS.unlinked_cash]
  );
  assert.match(c.rows?.[0].value ?? "", /75\.0 %/);
  assert.match(c.paragraphs.at(-1) ?? "", /Model run 12345678/);
});

test("forecast: missing value or split is said, not guessed", () => {
  const none = forecastSource({ currency: "CHF", value: null, parts: [] });
  assert.match(none.paragraphs[0], /No AI forecast is stored/);
  assert.equal(none.rows, undefined);
  const noSplit = forecastSource({ currency: "CHF", value: 10, parts: [] });
  assert.match(noSplit.paragraphs[0], /split by source is not stored/);
});

test("forecast: zero total gives no percentages instead of NaN", () => {
  const c = forecastSource({ currency: "CHF", value: 0, parts: lineSourceParts(line({})) });
  assert.ok(c.rows?.every((r) => !/NaN|%/.test(r.value)));
});

test("range: explains P10/P90/P33 and adds the calibration text", () => {
  const c = rangeSource({
    currency: "CHF",
    p10: 80,
    p33: 95,
    p90: 120,
    calibration: { band_k_source: "EXACT", band_n_past: 7 }
  });
  assert.match(c.paragraphs[0], /8 of 10 months/);
  assert.match(c.paragraphs[1], /Prudent P33/);
  assert.ok(c.paragraphs.includes("Calibrated on 7 earlier forecasts."));
});

test("range: missing bounds are said", () => {
  const c = rangeSource({ currency: "CHF", p10: null, p90: 120 });
  assert.match(c.paragraphs[0], /No P10–P90 range is stored/);
  assert.equal(c.paragraphs.length, 1);
});

test("confidence: tier with stored reason, or a clear missing text", () => {
  const c = confidenceSource("Medium", "Moderate dispersion.");
  assert.match(c.paragraphs[0], /Confidence is Medium/);
  assert.equal(c.paragraphs[1], "Reason stored with the forecast: Moderate dispersion.");
  assert.match(confidenceSource(null, null).paragraphs[0], /No confidence tier is stored/);
  assert.match(confidenceSource("Low", "").paragraphs[1], /No reason text is stored/);
});

test("postings: value or missing text", () => {
  assert.match(postingsSource({ currency: "CHF", value: 50 }).paragraphs[0], /new invoices/);
  assert.match(postingsSource({ currency: "CHF", value: null }).paragraphs[0], /No AI invoice postings/);
});

test("AI total: sums the EUR values of the hedged lines only", () => {
  const lines = [
    line({ currency: "CHF", ai_baseline_dc: 100, ai_total_eur: 105 }),
    line({ currency: "GBP", ai_baseline_dc: 50, ai_total_eur: 58 }),
    line({ currency: "EUR", is_hedged_fx: false, ai_baseline_dc: 900, ai_total_eur: 900 })
  ];
  const hedged = aiTotalSource(lines, true, null, "2026-10");
  assert.deepEqual(hedged.rows?.map((r) => r.label), ["CHF", "GBP"]);
  assert.match(hedged.paragraphs[0], /2 hedged foreign currencies/);
  assert.match(hedged.paragraphs[0], /cycle 2026-10/);
  assert.match(hedged.paragraphs[0], /163/);
  assert.equal(aiTotalSource(lines, false).rows?.length, 3);
  assert.match(aiTotalSource([], true).paragraphs[0], /No hedged foreign currencies/);
});
