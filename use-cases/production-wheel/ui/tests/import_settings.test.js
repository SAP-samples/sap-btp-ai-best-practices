/**
 * Extraction settings helpers for the Datasets page and the assistant's cards.
 * Run with: npm test
 */
import test from "node:test";
import assert from "node:assert/strict";
import {
  datasetDropdownLabel,
  datasetHorizonText,
  datasetMetaSubtitle,
  datasetReviewSummaryItems,
  importDecisionNote,
  modeledCodes,
  modeledRowCount,
  pendingImportContext,
  settingLines,
} from "../src/workspace/import_settings.js";

const inventory = {
  codes: [{ code: "01W", rows: 4 }, { code: "02W", rows: 3 }, { code: "16W", rows: 5 }],
  unrecognized: [{ value: "999.Not possible to determine", rows: 2 }],
  total_rows: 14,
};

test("modeled codes follow defaults, explicit lists and the all-available keyword", () => {
  assert.deepEqual(modeledCodes({}, inventory), ["01W", "02W"]);
  assert.deepEqual(modeledCodes({ modeled_frequencies: ["04W"] }, inventory), ["04W"]);
  assert.deepEqual(modeledCodes({ modeled_frequencies: "all_available" }, inventory), ["01W", "02W", "16W"]);
  assert.deepEqual(modeledRowCount({ modeled_frequencies: "all_available" }, inventory), { modeled: 12, total: 14 });
  assert.deepEqual(modeledRowCount({}, inventory), { modeled: 7, total: 14 });
});

test("setting lines show defaults, detected source horizon, mismatch warnings and applied values", () => {
  const lines = settingLines({ modeled_frequencies: "all_available", demand_days: 240 }, inventory);
  assert.equal(lines[0], "Production frequencies: all 3 codes in the workbook (01W, 02W, 16W) (applied)");
  assert.equal(lines[1], "Demand days: 240 (applied)");
  assert.equal(settingLines({ demand_days: 240 }, null, "proposed")[1], "Demand days: 240 (proposed)");
  assert.equal(lines[3], "Canonical factor: 0.90 (default)");
  assert.equal(settingLines({})[0], "Production frequencies: 01W / 02W (default)");
  const detected = settingLines({}, inventory, "applied", 130);
  assert.equal(detected[1], "Demand days: 130 (detected from workbook)");
  assert.equal(detected[2], "Productive weeks: 26 (at 5 days/week; plant profile days/week applies at optimization)");
  const mismatched = settingLines({ demand_days: 125 }, inventory, "proposed", 130);
  assert.equal(mismatched[1], "Demand days: 125 (proposed — differs from workbook's 130 days)");
});

test("dataset horizon and provenance helpers format snapshots, review header and dropdown labels", () => {
  const ds = {
    dataset_id: "ds-1",
    name: "PL01 Dec",
    status: "published",
    metadata: {
      plant: "PL01",
      settings: { demand_days: 130, modeled_frequencies: ["01W", "02W"], canonical_factor: 0.9 },
      parameter_sources: {
        demand_days: "source_total_divided_by_daily_demand",
        modeled_frequencies: "default",
        canonical_factor: "default",
      },
    },
  };
  assert.equal(datasetHorizonText(ds), "130 demand days");
  assert.equal(datasetMetaSubtitle(ds), "published · PL01 · 130 demand days · ds-1");
  assert.equal(datasetDropdownLabel(ds), "PL01 Dec (130 demand days)");
  assert.deepEqual(datasetReviewSummaryItems(ds), [
    { label: "Plant", value: "PL01" },
    { label: "Demand horizon", value: "130 demand days", note: "Detected from workbook" },
    { label: "Production frequencies", value: "01W, 02W", note: "Default" },
    { label: "Batch factor", value: "0.9", note: "Default" },
  ]);
  assert.equal(datasetHorizonText({ metadata: {} }), "");
  assert.equal(datasetDropdownLabel({ dataset_id: "ds-2", name: "Plain" }), "Plain");
});

test("the pending import reaches the assistant only from the Datasets page", () => {
  const pending = { preview_id: "p", primary_filename: "wheel.xlsx" };
  assert.equal(pendingImportContext({ page: "datasets" }, pending), pending);
  assert.equal(pendingImportContext({ page: "workspace" }, pending), null);
  assert.equal(pendingImportContext({ page: "datasets" }, null), null);
});

test("decision notes tell the assistant what the planner did", () => {
  const proposal = { primary_filename: "wheel.xlsx", overrides: { demand_days: 240 } };
  assert.match(importDecisionNote(proposal, true), /^\[Applied in UI\] .*"demand_days":240/);
  assert.match(importDecisionNote(proposal, false), /^\[Rejected in UI\]/);
});
