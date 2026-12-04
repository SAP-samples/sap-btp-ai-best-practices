/** Regression checks for estimated-cost Chart.js data transformations. */

import assert from "node:assert/strict";
import test from "node:test";

import {
  usageOperationChartSpec,
  usageProductChartHeight,
  usageProductChartSpec,
  usageTimeseriesChartSpec
} from "../src/modules/usage-chart-data.js";

const LUNA = "gpt-5.6-luna";
const TERRA = "gpt-5.6-terra";

test("builds model-labelled EUR input and output bars with four category colours", () => {
  const spec = usageTimeseriesChartSpec([
    {
      day: "2026-08-20", model: LUNA, input_tokens: 10,
      cache_read_input_tokens: 20, cache_write_input_tokens: 30, output_tokens: 40
    },
    {
      day: "2026-08-20", model: TERRA, input_tokens: 50,
      cache_read_input_tokens: 60, cache_write_input_tokens: 70, output_tokens: 80
    }
  ]);

  assert.deepEqual(spec.labels, [
    ["2026-08-20", LUNA, "Input"],
    ["2026-08-20", LUNA, "Output"],
    ["2026-08-20", TERRA, "Input"],
    ["2026-08-20", TERRA, "Output"]
  ]);
  assert.equal(spec.datasets.length, 4);
  assert.deepEqual(spec.datasets[2].data, [30 * 0.54 / 1_000_000, 0, 70 * 0.54 / 1_000_000, 0]);
  assert.deepEqual(spec.datasets[3].data, [0, 40 * 1.68 / 1_000_000, 0, 80 * 1.68 / 1_000_000]);
  assert.ok(spec.datasets.every((dataset) => dataset.stack === "cost"));
  assert.equal(spec.currency, "EUR");
});

test("stacks the four token categories for every operation", () => {
  const spec = usageOperationChartSpec([
    {
      group: "kg_agent_turn", input_tokens: 10, cache_read_input_tokens: 20,
      cache_write_input_tokens: 30, output_tokens: 40
    }
  ]);

  assert.deepEqual(spec.labels, ["KG agent turn"]);
  assert.equal(spec.horizontal, true);
  assert.equal(spec.stacked, true);
  assert.equal(spec.datasets.length, 4);
  assert.ok(spec.datasets.every((dataset) => dataset.stack === "cost"));
  assert.equal(spec.currency, "EUR");
});

test("builds model-labelled, zero-filled product stacks", () => {
  const spec = usageProductChartSpec([
    {
      group: "product-a", model: LUNA, total_tokens: 100,
      input_tokens: 10, cache_read_input_tokens: 20,
      cache_write_input_tokens: 30, output_tokens: 40
    },
    {
      group: "unattributed", model: TERRA, total_tokens: 200,
      input_tokens: 50, cache_read_input_tokens: 60,
      cache_write_input_tokens: 70, output_tokens: 20
    }
  ]);

  assert.deepEqual(spec.labels, [
    ["unattributed", LUNA],
    ["unattributed", TERRA],
    ["product-a", LUNA],
    ["product-a", TERRA]
  ]);
  assert.equal(spec.datasets.length, 4);
  assert.deepEqual(spec.datasets[0].data, [0, 50 * 0.38 / 1_000_000, 10 * 0.38 / 1_000_000, 0]);
  assert.ok(spec.datasets.every((dataset) => dataset.stack === undefined));
  assert.equal(spec.modelCount, 2);
  assert.equal(spec.productCount, 2);
  assert.equal(spec.currency, "EUR");
  assert.equal(usageProductChartHeight(2, spec.modelCount), 320);
});

test("derives chart series and height from newly reported models", () => {
  const futureModel = "future-model";
  const spec = usageProductChartSpec([
    {
      group: "product-a", model: futureModel, total_tokens: 10,
      input_tokens: 1, cache_read_input_tokens: 2,
      cache_write_input_tokens: 3, output_tokens: 4
    }
  ]);

  assert.equal(spec.modelCount, 1);
  assert.equal(spec.datasets.length, 4);
  assert.deepEqual(spec.labels, [["product-a", futureModel]]);
  assert.equal(usageProductChartHeight(1, spec.modelCount), 320);
});
