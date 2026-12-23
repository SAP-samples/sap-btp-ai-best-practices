/**
 * Tests for ui/src/pages/shared/documentPreview.js (finding F22-04866).
 *
 * Run from the repository root:
 *   npm --prefix ui test
 */
import test from "node:test";
import assert from "node:assert/strict";

import { previewMode } from "../src/pages/shared/documentPreview.js";

test("only PDF, PNG and JPEG documents open inline", () => {
  assert.equal(previewMode("application/pdf"), "open");
  assert.equal(previewMode("image/png"), "open");
  assert.equal(previewMode("IMAGE/JPEG; charset=binary"), "open");
});

test("active or unknown content is downloaded, never opened", () => {
  for (const type of ["text/html", "image/svg+xml", "application/xhtml+xml", "text/xml", "application/javascript", "", undefined]) {
    assert.equal(previewMode(type), "download", String(type));
  }
});
