/** Regression checks for usage date ranges and the no-content reset API. */

import assert from "node:assert/strict";
import test from "node:test";

import { buildUsageDateRange } from "../src/modules/usage-range.js";
import { resetUsage } from "../src/services/api.js";

const NOW = "2026-08-20T10:00:00.000Z";

test("builds all-time and rolling UTC ranges for every supported unit", () => {
  assert.deepEqual(buildUsageDateRange(7, "all", NOW), {});
  assert.equal(buildUsageDateRange(7, "day", NOW).from, "2026-08-13T10:00:00.000Z");
  assert.equal(buildUsageDateRange(2, "week", NOW).from, "2026-08-06T10:00:00.000Z");
  assert.equal(buildUsageDateRange(1, "month", NOW).from, "2026-07-20T10:00:00.000Z");
  assert.equal(buildUsageDateRange(1, "year", NOW).from, "2025-08-20T10:00:00.000Z");
  assert.equal(buildUsageDateRange(1, "day", NOW).to, NOW);
});

test("rejects invalid rolling ranges", () => {
  assert.throws(() => buildUsageDateRange(0, "day", NOW), /positive integer/);
  assert.throws(() => buildUsageDateRange(1, "hour", NOW), /Unsupported/);
});

test("reset accepts an HTTP 204 response without sending a key", async () => {
  const calls = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (url, options) => {
    calls.push({ url, options });
    return { ok: true, status: 204 };
  };

  try {
    assert.equal(await resetUsage(), null);
  } finally {
    globalThis.fetch = originalFetch;
  }

  assert.equal(calls.length, 1);
  assert.equal(calls[0].options.method, "DELETE");
  assert.ok(!("X-API-Key" in calls[0].options.headers));
  assert.equal(calls[0].options.headers["X-Requested-With"], "XMLHttpRequest");
});
