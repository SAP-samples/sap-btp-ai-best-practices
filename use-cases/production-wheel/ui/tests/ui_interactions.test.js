/**
 * DOM-level interaction tests for Settings (constraint layout, Deactivate/Activate,
 * Remove button, feasibility progress & order) and Optimizer workspace (parallel
 * loading & non-misleading loading states).
 * Run with: node --test ui/tests/ui_interactions.test.js
 */
import test from "node:test";
import assert from "node:assert/strict";
import { JSDOM } from "jsdom";

/** Install jsdom globals for one test and return a cleanup callback. */
function installDom() {
  const dom = new JSDOM("<!doctype html><html><body><main id=\"main\"></main></body></html>", {
    url: "http://127.0.0.1:5173/#settings",
  });
  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    HTMLElement: globalThis.HTMLElement,
    Node: globalThis.Node,
    CustomEvent: globalThis.CustomEvent,
    Event: globalThis.Event,
    EventTarget: globalThis.EventTarget,
    fetch: globalThis.fetch,
    localStorage: globalThis.localStorage,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
  };
  globalThis.window = dom.window;
  globalThis.document = dom.window.document;
  globalThis.HTMLElement = dom.window.HTMLElement;
  globalThis.Node = dom.window.Node;
  globalThis.CustomEvent = dom.window.CustomEvent;
  globalThis.Event = dom.window.Event;
  globalThis.EventTarget = dom.window.EventTarget;
  globalThis.localStorage = dom.window.localStorage;
  globalThis.requestAnimationFrame = (cb) => setTimeout(cb, 0);
  globalThis.cancelAnimationFrame = (id) => clearTimeout(id);
  dom.window.confirm = () => true;
  // Chart.js checks canvas.getContext; Optimizer tests only inspect DOM states/requests.
  dom.window.HTMLCanvasElement.prototype.getContext = () => null;
  const restore = () => {
    dom.window.close();
    for (const [key, value] of Object.entries(saved)) globalThis[key] = value;
  };
  return { dom, main: dom.window.document.querySelector("#main"), restore };
}

/** Build a lightweight app harness matching main.js's contract. */
function createApp(initialState = {}) {
  const errors = [];
  const state = { context_id: "ctx", ...initialState };
  const events = new EventTarget();
  return {
    state,
    events,
    errors,
    loading: (promise) => promise,
    select: (patch) => {
      Object.assign(state, patch);
      events.dispatchEvent(new Event("selection"));
    },
    fail: (error) => errors.push(error),
    clearNotice: () => {},
    openAssistant: () => {},
    askAssistant: () => {},
  };
}

/** Respond with JSON from a fetch mock. */
const jsonResponse = (body, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

/** Wait until queued microtasks/promises settle. */
const flush = () => new Promise((resolve) => setTimeout(resolve, 25));

test("ruleSummary and profileSummary reflect deactivated constraints cleanly", async () => {
  const { ruleSummary } = await import("../src/workspace/proposals.js");
  const { profileSummary } = await import("../src/workspace/settings.js");
  const active = { constraint_id: "C1", kind: "group_rule", scope: { plant: "PL02" }, description: "Rule 1", enabled: true };
  const paused = { constraint_id: "C2", kind: "group_rule", scope: { plant: "PL02" }, description: "Rule 2", enabled: false };
  assert.doesNotMatch(ruleSummary(active).meta, /Deactivated/);
  assert.match(ruleSummary(paused).meta, /Deactivated/);
  const summary = profileSummary({
    name: "PL02 Profile",
    plant: "PL02",
    revision: 3,
    settings: { demand_days_per_week: 5, pv_mode: "OPTIMIZED", coverage_basis: "ADJUSTED_GROUP" },
    rules: [active, paused],
  });
  assert.match(summary, /Fixed constraints: Rule 1 \(1 deactivated\)\./);
  assert.doesNotMatch(summary, /Rule 2/);
});

test("Settings orders feasibility above constraints, shows progress, toggles constraints, and keeps filling-cap check enabled", async () => {
  const { main, restore } = installDom();
  try {
    const { mountSettings } = await import("../src/workspace/settings.js");
    const defaults = {
      settings: {
        demand_days_per_week: 5,
        pv_mode: "OPTIMIZED",
        coverage_basis: "ADJUSTED_GROUP",
        runner_thresholds: { high_max_days: 10, low_min_days: 80, high_max_ratio: 3, low_min_ratio: 10 },
        runner_basis: "reference",
        cycle_stock_policy: {
          mode: "single",
          high_min_days: 0,
          medium_min_days: 20,
          low_min_days: 40,
          medium_batch_factor: 0.5,
          max_days: 200,
          mixed_groups_only: true,
          max_days_enforcement: "filling_roc_with_exceptions",
        },
        homogeneity_policy: { mode: "off", volume_weight: 1, pck_weight: 0.35, max_macro_degradation_pct: 3 },
        matrix_mode: "DIAGNOSTIC",
        volume_matching: "nearest_class",
        maximum_group_size: 7,
        sap_settings: {
          calendar_frequency_code: "02W",
          calendar_lot_size: "PK",
          calendar_reset_lot_size: "EX",
          calendar_reset_text: "Reset",
          apo_default_pv: "PV - 1",
          abc_cycle_days: { A: 5, B: 10, C: 20, unclassified: null },
        },
      },
      matrix_rows: [{ volume_a: "1", volume_b: "1", status: "Y" }],
      rules: [],
    };
    const profile = {
      ...defaults,
      profile_id: "p1",
      name: "PL02 Main",
      plant: "PL02",
      revision: 2,
      rules: [
        {
          constraint_id: "R1",
          kind: "group_rule",
          scope: { plant: "PL02" },
          description: "Very long constraint description to verify action buttons stay intact",
          source_text: "planner wording",
          enabled: true,
        },
      ],
    };
    let resolveFeasibility;
    const changePayloads = [];
    globalThis.fetch = async (url, init = {}) => {
      const path = String(url).replace(/^https?:\/\/[^/]+/, "");
      if (path === "/api/plant-profile-help") return jsonResponse({});
      if (path === "/api/ai-model-settings") return jsonResponse({ models: [{ name: "m1", label: "Model 1" }], model: "m1", revision: 1 });
      if (path === "/api/plant-profile-defaults") return jsonResponse(defaults);
      if (path === "/api/plant-profiles") return jsonResponse({ profiles: [structuredClone(profile)] });
      if (path === "/api/plant-profiles/p1/changes" && init.method === "POST") {
        const body = JSON.parse(init.body);
        changePayloads.push(body);
        profile.rules[0].enabled = body.change.enabled;
        profile.revision += 1;
        return jsonResponse(structuredClone(profile));
      }
      if (path === "/api/plant-profiles/p1/feasibility") {
        return new Promise((resolve) => {
          resolveFeasibility = () => resolve(jsonResponse({
            status: "feasible",
            blocking: false,
            summary: "Feasible across all 1 dataset(s).",
            elapsed_seconds: 1.2,
            datasets: [{ dataset_name: "Dec", status: "feasible", min_achievable_peak_pct: 65, min_achievable_spread_pct: 12 }],
          }));
        });
      }
      throw new Error(`Unexpected fetch: ${path}`);
    };
    const app = createApp({ plant_profile_id: "p1" });
    const dispose = mountSettings(main, app);
    await flush();

    // Order: #constraint-feasibility must appear before #constraint-list in DOM order.
    const feasPanel = main.querySelector("#constraint-feasibility");
    const list = main.querySelector("#constraint-list");
    assert.ok(feasPanel.compareDocumentPosition(list) & Node.DOCUMENT_POSITION_FOLLOWING);

    // Clear action buttons without clipping.
    const toggleBtn = list.querySelector(".constraint-toggle");
    const removeBtn = list.querySelector(".constraint-remove");
    assert.equal(toggleBtn.textContent, "Deactivate");
    assert.equal(removeBtn.textContent, "Remove");
    assert.equal(list.querySelector(".constraint-status-badge").textContent, "Active");

    // Click Deactivate -> POST set_constraint_enabled false -> UI switches to Activate + Deactivated badge.
    toggleBtn.click();
    await flush();
    assert.deepEqual(changePayloads[0], {
      revision: 2,
      change: { action: "set_constraint_enabled", constraint_id: "R1", enabled: false },
    });
    assert.equal(list.querySelector(".constraint-toggle").textContent, "Activate");
    assert.equal(list.querySelector(".constraint-status-badge").textContent, "Deactivated");
    assert.ok(list.querySelector(".constraint-item.inactive"));
    assert.match(main.querySelector("#constraint-status").textContent, /deactivated.*revision 3/i);

    // Even with 0 active rules, filling_roc_with_exceptions keeps Check feasibility enabled!
    const feasBtn = main.querySelector("#constraints-feasibility");
    assert.equal(feasBtn.disabled, false);
    feasBtn.click();
    await flush();
    assert.equal(feasBtn.disabled, true);
    assert.equal(feasBtn.loading, true);
    assert.equal(feasBtn.textContent, "Checking feasibility…");
    assert.ok(feasPanel.querySelector(".inline-loading ui5-busy-indicator"));
    assert.match(feasPanel.textContent, /Checking active rules across all published datasets of plant PL02/);

    resolveFeasibility();
    await flush();
    assert.equal(feasBtn.loading, false);
    assert.equal(feasBtn.disabled, false);
    assert.equal(feasBtn.textContent, "Check feasibility across datasets");
    assert.match(feasPanel.textContent, /Feasible across all 1 dataset/);
    assert.deepEqual(app.errors, []);
    dispose();
  } finally {
    restore();
  }
});

test("Optimizer workspace parallelizes dataset/run requests and shows clear loading notices", async () => {
  const { main, restore } = installDom();
  try {
    const { mountOptimizer } = await import("../src/workspace/optimizer.js");
    let resolveDraft, resolveRuns, resolveRun, resolveResults, resolveScenarios;
    const called = [];
    const profile = {
      profile_id: "p1",
      name: "E2OP",
      plant: "E2OP",
      revision: 1,
      settings: { demand_days_per_week: 5, pv_mode: "OPTIMIZED", coverage_basis: "ADJUSTED_GROUP", matrix_mode: "DIAGNOSTIC", volume_matching: "nearest_class", maximum_group_size: 5 },
      rules: [],
    };
    const dataset = { dataset_id: "d1", name: "27Q1", status: "published", metadata: { plant: "E2OP", settings: { demand_days: 130 } } };
    globalThis.fetch = async (url, init = {}) => {
      const path = String(url).replace(/^https?:\/\/[^/]+/, "");
      called.push(`${init.method || "GET"} ${path}`);
      if (path === "/api/configuration-help") return jsonResponse({});
      if (path === "/api/datasets") return jsonResponse({ items: [dataset] });
      if (path === "/api/plant-profiles?include_matrix=false") return jsonResponse({ profiles: [profile] });
      if (path === "/api/run-drafts" && init.method === "POST") {
        return new Promise((resolve) => {
          resolveDraft = () => resolve(jsonResponse({
            draft_id: "dr1", dataset_id: "d1", plant_profile_id: "p1", plant_profile: profile,
            revision: 1, title: "", budget: {}, request: { config: {}, scope: [], constraints: [] },
          }));
        });
      }
      if (path === "/api/run-drafts/dr1/profile-status") return jsonResponse(null);
      if (path.startsWith("/api/runs?dataset_id=d1")) {
        return new Promise((resolve) => {
          resolveRuns = () => resolve(jsonResponse({
            items: [{ run_id: "r1", title: "27Q1", status: "completed", stage: "completed", results_ready: true }],
          }));
        });
      }
      if (path === "/api/runs/r1") {
        return new Promise((resolve) => {
          resolveRun = () => resolve(jsonResponse({ run_id: "r1", status: "completed", stage: "completed", results_ready: true }));
        });
      }
      if (path === "/api/runs/r1/results") {
        return new Promise((resolve) => {
          resolveResults = () => resolve(jsonResponse({ points: [] }));
        });
      }
      if (path === "/api/runs/r1/decision-scenarios") {
        return new Promise((resolve) => {
          resolveScenarios = () => resolve(jsonResponse({ points: [], selection: null }));
        });
      }
      if (path === "/api/runs/r1/sap-settings/readiness") return jsonResponse({ available: true, tabs: [], suggestions: [] });
      throw new Error(`Unexpected fetch: ${init.method || "GET"} ${path}`);
    };
    const app = createApp();
    const dispose = mountOptimizer(main, app);
    await flush();

    // Selecting profile + dataset immediately starts BOTH POST /api/run-drafts and GET /api/runs in parallel.
    const profileSelect = main.querySelector("#workspace-profile");
    const datasetSelect = main.querySelector("#workspace-dataset");
    profileSelect.value = "p1";
    profileSelect.dispatchEvent(new Event("change"));
    datasetSelect.value = "d1";
    datasetSelect.dispatchEvent(new Event("change"));
    await flush();
    assert.ok(called.includes("POST /api/run-drafts"));
    assert.ok(called.some((entry) => entry.startsWith("GET /api/runs?dataset_id=d1")));
    assert.match(main.querySelector("#run-list").textContent, /Loading available runs/);
    assert.equal(main.querySelector("#draft-revision").textContent, "Loading draft…");
    resolveDraft();
    resolveRuns();
    await flush();

    // Clicking a completed run immediately shows loading indicators (not the empty-frontier prompt)
    // and fires GET /runs/r1, /results, and /decision-scenarios in parallel.
    const runBtn = main.querySelector("#run-list .dataset-choice");
    runBtn.click();
    await flush();
    assert.ok(called.includes("GET /api/runs/r1"));
    assert.ok(called.includes("GET /api/runs/r1/results"));
    assert.ok(called.includes("GET /api/runs/r1/decision-scenarios"));
    assert.equal(main.querySelector("#frontier-empty").hidden, true);
    assert.equal(main.querySelector("#frontier-loading").hidden, false);
    assert.match(main.querySelector("#frontier-loading").textContent, /Loading frontier results/);
    assert.match(main.querySelector("#decision-table").textContent, /Loading decision scenarios/);
    assert.match(main.querySelector("#run-status").textContent, /Loading run status/);
    assert.match(main.querySelector("#sap-settings").textContent, /Loading SAP settings/);

    resolveRun();
    resolveResults();
    resolveScenarios();
    await flush();
    assert.equal(main.querySelector("#frontier-loading").hidden, true);
    assert.equal(main.querySelector("#frontier-empty").hidden, false);
    assert.match(main.querySelector("#frontier-empty").textContent, /No frontier points were published/);
    assert.deepEqual(app.errors, []);
    dispose();
  } finally {
    restore();
  }
});
