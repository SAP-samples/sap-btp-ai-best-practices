/** Regression checks for portfolio product-table sorting. */

import assert from "node:assert/strict";
import test from "node:test";

import { sortProducts } from "../src/modules/product-sort.js";

const PRODUCTS = [
  { model_id: "10", supplier: null, category: "Tops", readiness: { is_ready: false, critical_gaps: 6, non_critical_gaps: 30 } },
  { model_id: "2", supplier: "Zulu", category: "Bottoms", readiness: { is_ready: true, critical_gaps: 0, non_critical_gaps: 4 } },
  { model_id: "30", supplier: "alpha", category: "Accessories", readiness: { is_ready: false, critical_gaps: 2, non_critical_gaps: 12 } }
];

test("sorts text naturally in both directions and keeps blanks last", () => {
  assert.deepEqual(
    sortProducts(PRODUCTS, "supplier", "Ascending").map((item) => item.model_id),
    ["30", "2", "10"]
  );
  assert.deepEqual(
    sortProducts(PRODUCTS, "supplier", "Descending").map((item) => item.model_id),
    ["2", "30", "10"]
  );
});

test("sorts model, status, and checklist gaps numerically", () => {
  assert.deepEqual(
    sortProducts(PRODUCTS, "model", "Ascending").map((item) => item.model_id),
    ["2", "10", "30"]
  );
  assert.deepEqual(
    sortProducts(PRODUCTS, "status", "Descending").map((item) => item.model_id),
    ["2", "10", "30"]
  );
  assert.deepEqual(
    sortProducts(PRODUCTS, "critical_gaps", "Ascending").map((item) => item.readiness.critical_gaps),
    [0, 2, 6]
  );
  assert.deepEqual(
    sortProducts(PRODUCTS, "non_critical_gaps", "Ascending").map((item) => item.readiness.non_critical_gaps),
    [4, 12, 30]
  );
});
