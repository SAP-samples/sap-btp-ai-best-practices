/**
 * Tests of the currency-formatted amount box helpers (BP edit dialogs).
 *
 * Run from ui/:
 *   npm test
 */
import test from "node:test";
import assert from "node:assert/strict";

import { formatAmountInput, parseAmountInput } from "../src/utils/format.ts";

test("amounts are shown with thousands separators and at most 2 decimals", () => {
  assert.equal(formatAmountInput(4025295), "4,025,295");
  assert.equal(formatAmountInput(1234.5), "1,234.5");
  assert.equal(formatAmountInput(1234.5678), "1,234.57");
  assert.equal(formatAmountInput(-400000), "-400,000");
  assert.equal(formatAmountInput(null), "");
});

test("typed amounts are read back with separators, symbols and spaces", () => {
  assert.equal(parseAmountInput("4,025,295"), 4025295);
  assert.equal(parseAmountInput("CHF 4,025,295.50"), 4025295.5);
  assert.equal(parseAmountInput("€ 1 234"), 1234);
  assert.equal(parseAmountInput("-400,000"), -400000);
  assert.equal(parseAmountInput(""), null);
  assert.equal(parseAmountInput("abc"), null);
  assert.equal(parseAmountInput("1.2.3"), null);
  assert.equal(parseAmountInput(formatAmountInput(987654.32)), 987654.32);
});
