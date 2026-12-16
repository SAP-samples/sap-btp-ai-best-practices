/**
 * Tests of the cash-risk alert ordering (src/utils/alerts.ts).
 *
 * Run from ui/:
 *   npm test
 */
import test from "node:test";
import assert from "node:assert/strict";

import type { RiskAlert } from "../src/types/workbench.ts";
import { alertScopeLabel, hasDocumentCurrencyExposure, severityState, sortAlerts } from "../src/utils/alerts.ts";

/** Minimal alert: only id, severity and exposure matter for the order. */
function alert(id: string, severity: RiskAlert["severity"], exposure_eur: number): RiskAlert {
  return { id, severity, exposure_eur } as RiskAlert;
}

test("severity first, then largest exposure", () => {
  const sorted = sortAlerts([
    alert("m-small", "MEDIUM", 10),
    alert("h-small", "HIGH", 5),
    alert("l", "LOW", 999),
    alert("m-big", "MEDIUM", 500),
    alert("h-big", "HIGH", 50)
  ]);
  assert.deepEqual(sorted.map((a) => a.id), ["h-big", "h-small", "m-big", "m-small", "l"]);
});

test("ties keep the API order and the input is not changed", () => {
  const input = [alert("a", "MEDIUM", 1), alert("b", "MEDIUM", 1)];
  const sorted = sortAlerts(input);
  assert.deepEqual(sorted.map((a) => a.id), ["a", "b"]);
  assert.notEqual(sorted, input);
});

test("empty list", () => {
  assert.deepEqual(sortAlerts([]), []);
});

test("portfolio alert codes get readable names and no document-currency exposure", () => {
  assert.equal(alertScopeLabel("ALL_FX"), "All hedged currencies");
  assert.equal(alertScopeLabel("CHF"), "CHF");
  assert.equal(hasDocumentCurrencyExposure("ALL_FX"), false);
  assert.equal(hasDocumentCurrencyExposure("EUR"), false);
  assert.equal(hasDocumentCurrencyExposure("GBP"), true);
});

test("severity colours: HIGH red, MEDIUM orange, LOW blue", () => {
  assert.equal(severityState("HIGH"), "Negative");
  assert.equal(severityState("MEDIUM"), "Critical");
  assert.equal(severityState("LOW"), "Information");
  assert.equal(severityState("OTHER"), "None");
});
