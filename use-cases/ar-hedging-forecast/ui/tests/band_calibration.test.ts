/**
 * Tests of the range calibration text shown in the forecast tooltips.
 *
 * Run from ui/:
 *   npm test
 */
import test from "node:test";
import assert from "node:assert/strict";

import { bandCalibrationLabel } from "../src/utils/bandCalibration.ts";

test("no range gives no text", () => {
  assert.equal(bandCalibrationLabel(null), "");
  assert.equal(bandCalibrationLabel({ band_k_source: null }), "");
});

test("default width is never called calibrated", () => {
  const t = bandCalibrationLabel({ band_k_source: "PRIOR", band_n_past: 0 });
  assert.match(t, /Default width/);
  assert.doesNotMatch(t, /^Calibrated/);
});

test("exact calibration names the count and the borrowed forecasts", () => {
  assert.equal(
    bandCalibrationLabel({ band_k_source: "EXACT", band_n_past: 9, band_n_donor: 9 }),
    "Calibrated on 9 earlier forecasts (9 of them from the forecast without sales plan)"
  );
  assert.equal(bandCalibrationLabel({ band_k_source: "EXACT", band_n_past: 6, band_n_donor: 0 }),
    "Calibrated on 6 earlier forecasts");
});

test("shrunk calibration says it is partial", () => {
  assert.match(bandCalibrationLabel({ band_k_source: "SHRUNK_EXACT", band_n_past: 3 }), /^Partly calibrated: 3/);
  assert.match(bandCalibrationLabel({ band_k_source: "SHRUNK_SEG", band_n_past: 0 }), /other currencies/);
});
