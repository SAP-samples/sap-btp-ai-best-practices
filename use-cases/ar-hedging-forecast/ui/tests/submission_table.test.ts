/**
 * Tests of the helpers of the compact BP Submission table and of the abbreviated range it shows.
 *
 * Run from ui/:
 *   npm test
 */
import test from "node:test";
import assert from "node:assert/strict";

import { fmtCompactRange, fmtRange } from "../src/utils/format.ts";
import { lineStatusTooltip, scopeLabel } from "../src/utils/submissionTable.ts";

test("scope label joins AR/AP, business group and third/ICA in one cell", () => {
  assert.equal(scopeLabel({ ar_ap: "AR", bg: "1000", ica_third: "Third" }), "AR · 1000 · Third");
  assert.equal(scopeLabel({ ar_ap: "AR", bg: " ", ica_third: "ICA" }), "AR · ICA");
});

test("status tooltip gives the status text and the reason of an edited value", () => {
  assert.equal(lineStatusTooltip(false, "ignored"), "AI-Prefilled");
  assert.equal(lineStatusTooltip(true, null), "Edited by BP");
  assert.equal(lineStatusTooltip(true, "  "), "Edited by BP");
  assert.equal(lineStatusTooltip(true, "Customer pays early"), "Edited by BP: Customer pays early");
  assert.equal(lineStatusTooltip(false, null, "AI Accepted"), "AI Accepted");
  assert.equal(lineStatusTooltip(true, "Late payment", "AI Accepted"), "Edited by BP: Late payment");
});

test("range cell shows the abbreviated range and keeps the exact range for the tooltip", () => {
  assert.equal(fmtCompactRange(3_393_689, 5_456_901, "CHF"), "CHF 3.39M – 5.46M");
  assert.equal(fmtRange(3_393_689, 5_456_901, "CHF"), "CHF 3,393,689 – 5,456,901");
  assert.equal(fmtCompactRange(10_399, 1_278_413, "NOK"), "NOK 10K – 1.28M");
  assert.equal(fmtCompactRange(null, null, "USD"), "—");
});
