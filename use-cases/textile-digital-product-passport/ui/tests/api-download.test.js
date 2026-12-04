/** Regression check for authenticated DPP downloads. */

import assert from "node:assert/strict";
import test from "node:test";

import { downloadDpp } from "../src/services/api.js";

test("downloads through fetch with authentication and every export option", async () => {
  const calls = [];
  const anchor = {
    clickCalled: false,
    removeCalled: false,
    click() { this.clickCalled = true; },
    remove() { this.removeCalled = true; }
  };
  const original = {
    fetch: globalThis.fetch,
    document: globalThis.document,
    createObjectURL: URL.createObjectURL,
    revokeObjectURL: URL.revokeObjectURL
  };

  globalThis.fetch = async (url, options) => {
    calls.push({ url, options });
    return {
      ok: true,
      headers: { get: () => 'attachment; filename="named-dpp.json"' },
      blob: async () => new Blob(["{}"], { type: "application/json" })
    };
  };
  globalThis.document = {
    createElement: () => anchor,
    body: { appendChild() {} }
  };
  URL.createObjectURL = () => "blob:test";
  URL.revokeObjectURL = () => {};

  try {
    await downloadDpp("3252815300420", {
      view: "current",
      envelope: true,
      includeMissing: true
    });
  } finally {
    globalThis.fetch = original.fetch;
    globalThis.document = original.document;
    URL.createObjectURL = original.createObjectURL;
    URL.revokeObjectURL = original.revokeObjectURL;
  }

  assert.equal(calls.length, 1);
  assert.match(calls[0].url, /envelope=true/);
  assert.match(calls[0].url, /include_missing=true/);
  assert.match(calls[0].url, /download=true/);
  assert.ok("X-API-Key" in calls[0].options.headers);
  assert.equal(anchor.download, "named-dpp.json");
  assert.equal(anchor.clickCalled, true);
  assert.equal(anchor.removeCalled, true);
});
