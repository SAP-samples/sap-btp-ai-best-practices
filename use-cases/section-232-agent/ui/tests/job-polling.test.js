/**
 * Tests for the bounded job polling in ui/src/services/api.js.
 *
 * Run from the repository root:
 *   npm --prefix ui test
 */
import test from "node:test";
import assert from "node:assert/strict";

import { JOB_POLL_MAX_INTERVAL_MS, pollClassificationJob } from "../src/services/api.js";

function fakeTime() {
  let current = 0;
  return {
    now: () => current,
    sleepImpl: async (ms) => {
      current += ms;
    }
  };
}

test("polling returns the terminal job", async () => {
  const time = fakeTime();
  const statuses = ["queued", "running", "completed"];
  const job = await pollClassificationJob("job-1", {
    ...time,
    requestImpl: async () => ({ status: statuses.shift() })
  });
  assert.equal(job.status, "completed");
});

test("polling stops after the maximum duration", async () => {
  const time = fakeTime();
  await assert.rejects(
    pollClassificationJob("job-1", { ...time, maxDurationMs: 10000, requestImpl: async () => ({ status: "running" }) }),
    (error) => error.code === "poll_timeout"
  );
});

test("polling stops when the signal is aborted", async () => {
  const time = fakeTime();
  const controller = new AbortController();
  let calls = 0;
  await assert.rejects(
    pollClassificationJob("job-1", {
      ...time,
      signal: controller.signal,
      requestImpl: async () => {
        calls += 1;
        if (calls === 2) controller.abort();
        return { status: "running" };
      }
    }),
    (error) => error.name === "AbortError"
  );
  assert.equal(calls, 2);
});

test("failure backoff never exceeds the maximum interval", async () => {
  const pauses = [];
  let calls = 0;
  const error = Object.assign(new Error("unavailable"), { status: 503 });
  await assert.rejects(
    pollClassificationJob("job-1", {
      intervalMs: 4000,
      maxConsecutiveFailures: 4,
      now: () => 0,
      sleepImpl: async (ms) => pauses.push(ms),
      requestImpl: async () => {
        calls += 1;
        throw error;
      }
    })
  );
  assert.equal(calls, 4);
  assert.ok(pauses.every((ms) => ms <= JOB_POLL_MAX_INTERVAL_MS));
});
