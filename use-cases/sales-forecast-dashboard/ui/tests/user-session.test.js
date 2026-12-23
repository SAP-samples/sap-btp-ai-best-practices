/**
 * Tests for ui/src/modules/user-session.js (shellbar initials).
 *
 * Run from the ui folder:
 *   npm test
 */
import test from "node:test";
import assert from "node:assert/strict";

import { initialsFor } from "../src/modules/user-session.js";

test("initials come from the display name, email or logon name", () => {
  assert.equal(initialsFor("Jane Doe"), "JD");
  assert.equal(initialsFor("jane.doe@example.com"), "JD");
  assert.equal(initialsFor("Local Developer"), "LD");
  assert.equal(initialsFor("public"), "P");
  assert.equal(initialsFor(""), "");
  assert.equal(initialsFor(undefined), "");
});
