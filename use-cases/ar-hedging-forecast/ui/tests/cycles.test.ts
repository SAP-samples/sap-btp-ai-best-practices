/**
 * Tests of the cycle that a page opens with.
 *
 * Run from ui/:
 *   npm test
 */
import test from "node:test";
import assert from "node:assert/strict";

import { defaultCycle, keepOrDefaultCycle } from "../src/utils/cycles.ts";

const CYCLES = [
  { origin_cycle: "2026-11", is_historical: true },
  { origin_cycle: "2026-10", is_historical: false },
  { origin_cycle: "2026-09", is_historical: false },
  { origin_cycle: "2026-08", is_historical: true }
];

test("the newest open cycle is the default one", () => {
  assert.equal(defaultCycle(CYCLES), "2026-10");
});

test("with every cycle closed, the newest one", () => {
  assert.equal(defaultCycle(CYCLES.map((c) => ({ ...c, is_historical: true }))), "2026-11");
  assert.equal(defaultCycle([]), "");
});

test("the cycle on screen is kept while it is in the list", () => {
  assert.equal(keepOrDefaultCycle("2026-08", CYCLES), "2026-08");
  assert.equal(keepOrDefaultCycle("", CYCLES), "2026-10");
  assert.equal(keepOrDefaultCycle("2025-01", CYCLES), "2026-10");
});
