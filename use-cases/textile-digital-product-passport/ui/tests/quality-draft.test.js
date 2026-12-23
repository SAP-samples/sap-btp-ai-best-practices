/** Regression checks for detecting unsaved quality-review corrections. */

import assert from "node:assert/strict";
import test from "node:test";

import { parseMaterialIds, pendingDraftCorrection } from "../src/modules/quality-draft.js";

const DRAFT = { report_number: "QR-100", material_ids: ["1234567890123", "12345678"] };

test("parseMaterialIds trims tokens and drops empties", () => {
  assert.deepEqual(parseMaterialIds(" 1, ,2 ,, 3 "), ["1", "2", "3"]);
  assert.deepEqual(parseMaterialIds(""), []);
  assert.deepEqual(parseMaterialIds(undefined), []);
});

test("no edits means no pending correction", () => {
  assert.equal(pendingDraftCorrection(DRAFT, "QR-100", "1234567890123, 12345678"), null);
});

test("spacing and order differences are not edits", () => {
  assert.equal(pendingDraftCorrection(DRAFT, " QR-100 ", "12345678,1234567890123"), null);
});

test("blank report number keeps the stored one and is not an edit", () => {
  assert.equal(pendingDraftCorrection(DRAFT, "  ", "1234567890123, 12345678"), null);
});

test("changed report number is returned with current materials", () => {
  assert.deepEqual(pendingDraftCorrection(DRAFT, "QR-200", "1234567890123, 12345678"), {
    report_number: "QR-200",
    material_ids: ["1234567890123", "12345678"]
  });
});

test("changed material codes are returned; blank report number becomes null", () => {
  assert.deepEqual(pendingDraftCorrection(DRAFT, "", "1234567890123"), {
    report_number: null,
    material_ids: ["1234567890123"]
  });
});

test("clearing all material codes is an edit", () => {
  assert.deepEqual(pendingDraftCorrection(DRAFT, "QR-100", ""), {
    report_number: "QR-100",
    material_ids: []
  });
});

test("missing draft treats any typed value as an edit", () => {
  assert.deepEqual(pendingDraftCorrection(null, "QR-1", ""), {
    report_number: "QR-1",
    material_ids: []
  });
  assert.equal(pendingDraftCorrection(null, "", ""), null);
});

test("draftReviewText lists the finding and every review warning", async () => {
  const { draftReviewText } = await import("../src/modules/quality-draft.js");
  assert.equal(draftReviewText(null), "");
  assert.equal(draftReviewText({ finding: null, review_warnings: [] }), "");
  assert.equal(
    draftReviewText({ finding: "2 products resolved.", review_warnings: ["A is failed but n.d."] }),
    "2 products resolved.\nCheck: A is failed but n.d."
  );
});
