/** Regression checks for exact missing-field disclosure in checklist cards. */

import assert from "node:assert/strict";
import test from "node:test";

import { criticalGapNames } from "../src/modules/field-status.js";

const SECTIONS = [
  {
    fields: [
      {
        field_id: "F013",
        name: "Brand / Trade Name",
        authoritative: { critical: true, blocking: true },
        evidence: {
          current: { critical: true, blocking: true },
          printed_label: { critical: true, blocking: true },
          differences: { critical: true, blocking: true }
        }
      },
      {
        field_id: "F016",
        name: "CN Code / TARIC",
        authoritative: { critical: false, blocking: false },
        evidence: {
          current: { critical: false, blocking: false },
          printed_label: { critical: false, blocking: false },
          differences: { critical: false, blocking: false }
        }
      }
    ]
  }
];

test("returns exact blocking field names and excludes non-critical gaps", () => {
  assert.deepEqual(criticalGapNames(SECTIONS, "authoritative"), ["Brand / Trade Name"]);
  assert.deepEqual(criticalGapNames(SECTIONS, "current"), ["Brand / Trade Name"]);
  assert.deepEqual(criticalGapNames(SECTIONS, "printed_label"), ["Brand / Trade Name"]);
  assert.deepEqual(criticalGapNames([], "differences"), []);
});

test("reads blocking state for the quality_report evidence card", () => {
  const sections = [
    {
      fields: [
        {
          field_id: "F034",
          name: "Azo Dyes / Restricted Colourants",
          authoritative: { critical: true, blocking: false },
          evidence: { quality_report: { critical: true, blocking: true } }
        }
      ]
    }
  ];
  assert.deepEqual(criticalGapNames(sections, "quality_report"), [
    "Azo Dyes / Restricted Colourants"
  ]);
});
