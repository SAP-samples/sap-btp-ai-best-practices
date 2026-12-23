/**
 * Tests for ui/src/utils/html.js (escaping data before innerHTML).
 *
 * Run from the ui folder:
 *   npm test
 */
import test from "node:test";
import assert from "node:assert/strict";

import { escapeHtml } from "../src/utils/html.js";

test("markup and attribute quotes are escaped", () => {
  assert.equal(
    escapeHtml(`<img src=x onerror="alert(1)">'&\``),
    "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;&#39;&amp;&#96;"
  );
});

test("plain values pass through and null becomes empty", () => {
  assert.equal(escapeHtml("NEW HAVEN"), "NEW HAVEN");
  assert.equal(escapeHtml(42), "42");
  assert.equal(escapeHtml(null), "");
  assert.equal(escapeHtml(undefined), "");
});
