/**
 * Tests of the Business Partner Review form rules (src/utils/reviewForm.ts).
 *
 * Run from ui/:
 *   npm test
 */
import test from "node:test";
import assert from "node:assert/strict";

import type { SubmissionLine } from "../src/types/workbench.ts";
import { cashBlockState, invoicesBlockState, sameAmount, saveState } from "../src/utils/reviewForm.ts";

/** Saved line still at the AI values: cash 1,000, invoice postings 800, no reasons. */
function line(overrides: Partial<SubmissionLine> = {}): SubmissionLine {
  return {
    bp_value_dc: 1000,
    bp_reason: null,
    ai_invoices_dc: 800,
    bp_invoices_dc: 800,
    bp_invoices_reason: null,
    ...overrides
  } as SubmissionLine;
}

test("amounts within half a cent are equal; null only equals null", () => {
  assert.equal(sameAmount(10, 10.004), true);
  assert.equal(sameAmount(10, 10.01), false);
  assert.equal(sameAmount(null, null), true);
  assert.equal(sameAmount(null, 0), false);
});

test("untouched form: nothing dirty, Save off without a message", () => {
  const cash = cashBlockState(line(), { amountDc: 1000, reason: "" });
  const inv = invoicesBlockState(line(), { amountDc: 800, reason: "" });
  assert.equal(cash.dirty, false);
  assert.equal(inv.dirty, false);
  assert.deepEqual(saveState(true, cash, inv), { canSave: false, blocker: null });
});

test("cash changed with a 4-character reason: Save off and the message says why", () => {
  const cash = cashBlockState(line(), { amountDc: 900, reason: "test" });
  const inv = invoicesBlockState(line(), { amountDc: 800, reason: "" });
  const state = saveState(true, cash, inv);
  assert.equal(state.canSave, false);
  assert.equal(state.blocker, "Cash receipts: the business reason needs at least 5 characters (4 typed).");
});

test("cash changed with a 5-character reason: Save on", () => {
  const cash = cashBlockState(line(), { amountDc: 900, reason: "tests" });
  const inv = invoicesBlockState(line(), { amountDc: 800, reason: "" });
  assert.deepEqual(saveState(true, cash, inv), { canSave: true, blocker: null });
});

test("cash reason only (same amount) still counts as a change and needs 5 characters", () => {
  const cash = cashBlockState(line(), { amountDc: 1000, reason: "Confirmed with the customer" });
  assert.equal(cash.dirty, true);
  assert.equal(cash.error, null);
});

test("invoice postings at the AI value need no reason", () => {
  const inv = invoicesBlockState(line({ bp_invoices_dc: 950, bp_invoices_reason: "Large order" }), {
    amountDc: 800,
    reason: ""
  });
  assert.equal(inv.dirty, true);
  assert.equal(inv.needsReason, false);
  assert.equal(inv.error, null);
});

test("invoice postings different from AI need a 5-character reason", () => {
  const inv = invoicesBlockState(line(), { amountDc: 850, reason: "abc" });
  assert.equal(inv.needsReason, true);
  assert.equal(inv.error, "Invoice postings: the business reason needs at least 5 characters (3 typed).");
  const cash = cashBlockState(line(), { amountDc: 1000, reason: "" });
  assert.equal(saveState(true, cash, inv).blocker, inv.error);
});

test("empty amount blocks the save of that block", () => {
  const inv = invoicesBlockState(line(), { amountDc: null, reason: "Customer stops ordering" });
  assert.equal(inv.error, "Invoice postings: enter an amount of 0 or more.");
});

test("an error in an untouched block does not block the other", () => {
  // Cash untouched (no reason saved, so its rule is unmet), invoice postings validly changed.
  const cash = cashBlockState(line(), { amountDc: 1000, reason: "" });
  const inv = invoicesBlockState(line(), { amountDc: 850, reason: "New distributor" });
  assert.notEqual(cash.error, null);
  assert.deepEqual(saveState(true, cash, inv), { canSave: true, blocker: null });
});

test("a submitted forecast cannot be saved", () => {
  const cash = cashBlockState(line(), { amountDc: 900, reason: "tests" });
  const inv = invoicesBlockState(line(), { amountDc: 800, reason: "" });
  assert.equal(saveState(false, cash, inv).canSave, false);
});
