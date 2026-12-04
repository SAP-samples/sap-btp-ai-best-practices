/** Exact regression checks for client-provided EUR token rates. */

import assert from "node:assert/strict";
import test from "node:test";

import {
  annualQualityReportCost,
  tokenCostEur,
  usageCostEur
} from "../src/modules/usage-cost.js";

test("prices one million tokens in each billable category", () => {
  assert.equal(tokenCostEur(1_000_000, "input_tokens"), 0.38);
  assert.equal(tokenCostEur(1_000_000, "cache_read_input_tokens"), 0.043);
  assert.equal(tokenCostEur(1_000_000, "cache_write_input_tokens"), 0.54);
  assert.equal(tokenCostEur(1_000_000, "output_tokens"), 1.68);
});

test("sums only the four categories without double-counting aggregate totals", () => {
  assert.equal(usageCostEur({
    input_tokens: 1_000_000,
    cache_read_input_tokens: 1_000_000,
    cache_write_input_tokens: 1_000_000,
    output_tokens: 1_000_000,
    input_total_tokens: 99_000_000,
    total_tokens: 100_000_000
  }), 2.643);
});

test("projects 2,000 reports from observed extraction events", () => {
  const annual = annualQualityReportCost([
    {
      group: "quality_report_extraction",
      event_count: 2,
      input_tokens: 1_000_000,
      cache_read_input_tokens: 1_000_000,
      cache_write_input_tokens: 1_000_000,
      output_tokens: 1_000_000
    }
  ]);
  assert.equal(annual, 2643);
  assert.equal(annualQualityReportCost([]), null);
});
