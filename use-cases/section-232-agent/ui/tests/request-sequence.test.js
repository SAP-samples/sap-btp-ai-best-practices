/**
 * Tests for the request-sequence guard used by the product detail page.
 *
 * Run:
 *   cd ui && node --test tests/request-sequence.test.js
 */
import assert from "node:assert/strict";
import test from "node:test";

import { createRequestSequence } from "../src/modules/request-sequence.js";

test("a late response for another item is stale", () => {
  const sequence = createRequestSequence();
  const forItemA = sequence.begin("A");
  // The user opens item B before A's response arrives.
  sequence.invalidate();
  const forItemB = sequence.begin("B");

  assert.equal(sequence.isCurrent(forItemA, "B"), false);
  assert.equal(sequence.isCurrent(forItemB, "B"), true);
});

test("only the most recent request for the same item applies", () => {
  const sequence = createRequestSequence();
  const first = sequence.begin("A");
  const second = sequence.begin("A");

  assert.equal(sequence.isCurrent(first, "A"), false);
  assert.equal(sequence.isCurrent(second, "A"), true);
});

test("invalidate makes responses of an earlier visit stale, even for the same item", () => {
  const sequence = createRequestSequence();
  const ticket = sequence.begin("A");
  sequence.invalidate();

  assert.equal(sequence.isCurrent(ticket, "A"), false);
});

test("a ticket is stale once the open item changed", () => {
  const sequence = createRequestSequence();
  const ticket = sequence.begin("A");

  assert.equal(sequence.isCurrent(ticket, "B"), false);
  assert.equal(sequence.isCurrent(undefined, "A"), false);
});
