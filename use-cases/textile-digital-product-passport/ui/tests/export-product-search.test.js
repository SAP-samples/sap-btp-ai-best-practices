/** Regression checks for DPP export product-search selection. */

import assert from "node:assert/strict";
import test from "node:test";

import {
  findProductByMaterialCode,
  productSearchLabel
} from "../src/modules/export-product-search.js";

const PRODUCTS = [
  { model_id: "3171012200402", name: "Coka-PL, 402" },
  { model_id: "3171012200403", name: null }
];

test("selects only an exact material code and keeps a readable suggestion label", () => {
  assert.equal(productSearchLabel(PRODUCTS[0]), "Coka-PL, 402 (3171012200402)");
  assert.equal(productSearchLabel(PRODUCTS[1]), "3171012200403");
  assert.equal(findProductByMaterialCode(PRODUCTS, " 3171012200402 ").model_id, "3171012200402");
  assert.equal(findProductByMaterialCode(PRODUCTS, "Coka-PL"), null);
});
