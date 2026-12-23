/**
 * Tests for ui/src/modules/session.js helpers.
 *
 * Run from the repository root:
 *   npm --prefix ui test
 */
import test from "node:test";
import assert from "node:assert/strict";

import { initialsFor } from "../src/modules/session.js";

test("initials are derived from names, emails and ids", () => {
  assert.equal(initialsFor("Jane Doe"), "JD");
  assert.equal(initialsFor("jane.doe@example.com"), "JD");
  assert.equal(initialsFor("local-developer"), "LD");
  assert.equal(initialsFor(""), "");
});
