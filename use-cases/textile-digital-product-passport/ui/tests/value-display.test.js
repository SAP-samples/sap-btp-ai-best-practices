/** Regression checks for structured DPP value formatting. */

import assert from "node:assert/strict";
import test from "node:test";

import {
  formatCompactValue,
  formatFieldValue,
  formatVariantAvailability,
  formatVariantAvailabilitySummary,
  formatVariantOption
} from "../src/modules/value-display.js";

test("formats aligned fibre values and details without object coercion", () => {
  const output = formatFieldValue(
    ["Lyocell", "Cotton"],
    [
      { component_code: "15957830", component_position: 1, fibre_code: "CLY" },
      { component_code: "15957830", component_position: 1, fibre_code: "CO" }
    ]
  );

  assert.match(output, /- Lyocell/);
  assert.match(output, /- Fibre code: CLY/);
  assert.match(output, /- Cotton/);
  assert.doesNotMatch(output, /\[object Object\]/);
});

test("formats care instructions as labelled nested lists", () => {
  const output = formatFieldValue(
    [
      {
        role: "wash",
        label: "Gentle process 30° C",
        internal_code: "03",
        standard_code: "3"
      }
    ]
  );

  assert.match(output, /- Wash: Gentle process 30° C/);
  assert.match(output, /- Internal code: 03/);
  assert.match(output, /- Standard code: 3/);
  assert.doesNotMatch(output, /\[object Object\]/);
});

test("formats provisional code evidence compactly", () => {
  assert.equal(formatCompactValue({ code: "10" }), "Code: 10");
});

test("formats declared component names below the material count", () => {
  const output = formatFieldValue(1, {
    components: [{
      component_code: "15957830",
      component_description: "Woven SYN Mix Vertical Stri"
    }]
  }, "count");

  assert.match(output, /^1 count/);
  assert.match(output, /Component description: Woven SYN Mix Vertical Stri/);
});

test("formats complete and partial product-variant options", () => {
  assert.equal(
    formatVariantOption({
      identifier: "3942253700536003",
      size: "XS",
      ean: "7670446251538"
    }),
    "3942253700536003 · Size XS · EAN 7670446251538"
  );
  assert.equal(
    formatVariantOption({ identifier: "3942253700536003", size: "XS" }),
    "3942253700536003 · Size XS"
  );
});

test("formats sibling variant availability without copying field values", () => {
  assert.equal(
    formatVariantAvailability([
      { variant_id: "3252815300420001", size: "M" },
      { variant_id: "3252815300420002", size: "L" }
    ]),
    "3252815300420001 · Size M; 3252815300420002 · Size L"
  );
});

test("summarises sibling variant availability as count and sizes", () => {
  assert.equal(
    formatVariantAvailabilitySummary([
      { variant_id: "3252815300420001", size: "M" },
      { variant_id: "3252815300420002", size: "L" }
    ]),
    "Set on 2 variants (M, L) — select one to view"
  );
  assert.equal(
    formatVariantAvailabilitySummary([{ variant_id: "3252815300420001" }]),
    "Set on 1 variant — select one to view"
  );
  assert.equal(formatVariantAvailabilitySummary([]), "");
});

test("formats nested Differences care arrays recursively", () => {
  const output = formatFieldValue([
    [
      { role: "wash", label: "Gentle process 30° C" },
      { role: "bleach", label: "Do not bleach" }
    ],
    [
      { role: "wash", label: "Normal process 30° C" },
      { role: "bleach", label: "Do not bleach" }
    ]
  ]);

  assert.match(output, /Wash: Gentle process 30° C/);
  assert.match(output, /Wash: Normal process 30° C/);
  assert.match(output, /Evidence set 1/);
  assert.doesNotMatch(output, /- - /);
  assert.doesNotMatch(output, /\[object Object\]/);
});

test("formats header-less structured list entries once per line", () => {
  const pilling = [
    { interval: "125 rubs", grade: "3-4", component: "1.1 Knitted fabric" },
    { interval: "2000 rubs", grade: "2", verdict: "failed" }
  ];
  assert.equal(
    formatFieldValue(pilling, { report_number: "00.0000001" }, "grade"),
    "- Interval: 125 rubs; Grade: 3-4; Component: 1.1 Knitted fabric\n" +
      "- Interval: 2000 rubs; Grade: 2; Verdict: failed"
  );
});
