/* Product detail: critical-checklist summaries and complete field evidence. */
import "@ui5/webcomponents/dist/Title.js";
import "@ui5/webcomponents/dist/Text.js";
import "@ui5/webcomponents/dist/Label.js";
import "@ui5/webcomponents/dist/Button.js";
import "@ui5/webcomponents/dist/Select.js";
import "@ui5/webcomponents/dist/Option.js";
import "@ui5/webcomponents/dist/Panel.js";
import "@ui5/webcomponents/dist/BusyIndicator.js";
import "@ui5/webcomponents/dist/Table.js";
import "@ui5/webcomponents/dist/TableHeaderRow.js";
import "@ui5/webcomponents/dist/TableHeaderCell.js";
import "@ui5/webcomponents/dist/TableRow.js";
import "@ui5/webcomponents/dist/TableCell.js";

import { getReadinessComparison, resolveProduct } from "../../services/api.js";
import {
  criticalGapNames,
  renderEvidenceComparison
} from "../../modules/field-status.js";
import { mountAgentChat } from "../../modules/agent-chat.js";
import { pageRouter } from "../../modules/router.js";
import {
  formatCompactValue,
  formatVariantOption
} from "../../modules/value-display.js";

// Page-scoped state (reset on every init since HTML is re-injected).
const state = { modelId: null, variantId: "" };
const EVIDENCE = [
  { key: "authoritative", label: "Authoritative (combined)" },
  { key: "current", label: "S/4" },
  { key: "printed_label", label: "Label supplier export" },
  { key: "quality_report", label: "Quality Report" },
  { key: "differences", label: "Differences" }
];

export default async function initProductPage() {
  state.modelId = window.routeContext?.params?.modelId || null;
  state.variantId = "";

  if (!state.modelId) {
    document.getElementById("product-subtitle").textContent = "No product selected.";
    return;
  }

  setText("product-title", `Product ${state.modelId}`);

  // Chat scoped to the current model (or variant when one is chosen).
  const chat = mountAgentChat(document.getElementById("chat-rail"), {
    getSubject: () =>
      state.variantId
        ? { type: "variant", id: state.variantId }
        : { type: "model", id: state.modelId },
    evidenceView: "differences"
  });

  document.getElementById("back-btn").addEventListener("click", () =>
    pageRouter.navigate("/portfolio")
  );

  const variantSelect = document.getElementById("variant-select");
  variantSelect.addEventListener("change", (event) => {
    state.variantId = event.detail.selectedOption.value || "";
    chat.refreshSubjectLabel();
    refresh();
  });

  document.getElementById("export-btn").addEventListener("click", onExport);

  await Promise.all([populateVariants(), refresh()]);
}

async function populateVariants() {
  // Keep hierarchy discovery independent from the selected evidence view.
  try {
    const resolved = await resolveProduct(state.modelId);
    const select = document.getElementById("variant-select");
    const variants = (resolved.matches || [])
      .filter((item) => item.subject_type === "variant")
      .sort((left, right) => left.identifier.localeCompare(right.identifier));
    for (const variant of variants) {
      const option = document.createElement("ui5-option");
      option.value = variant.identifier;
      option.textContent = formatVariantOption(variant);
      select.appendChild(option);
    }
  } catch (error) {
    console.warn("Variant lookup skipped:", error.message);
  }
}

async function refresh() {
  const busy = document.getElementById("fields-busy");
  if (busy) busy.active = true;
  try {
    const comparison = await getReadinessComparison(state.modelId, {
      variantId: state.variantId || undefined
    });
    const overall = comparison.overall || {};
    const sections = comparison.sections || [];
    renderReadinessSummary(overall, sections);

    // Header: show the real product name/brand, and an identity line with
    // supplier/category, rather than only the model id.
    const identity = comparison.identity || {};
    const displayName = formatCompactValue(identity.name);
    setText(
      "product-title",
      displayName ? `${displayName} (${state.modelId})` : `Product ${state.modelId}`
    );
    const identityBits = [
      identity.brand ? `Brand: ${formatCompactValue(identity.brand)}` : null,
      identity.division ? `Division: ${formatCompactValue(identity.division)}` : null,
      identity.supplier ? `Supplier: ${formatCompactValue(identity.supplier)}` : null,
      identity.category ? `Category: ${formatCompactValue(identity.category)}` : null
    ].filter(Boolean);
    setText("product-identity", identityBits.join("  ·  "));
    setText(
      "product-subtitle",
      `Comparing all evidence${state.variantId ? ` · variant ${state.variantId}` : ""}`
    );

    renderEvidenceComparison(
      document.getElementById("field-status"),
      sections
    );
  } catch (error) {
    console.error("Product readiness failed:", error);
    setText("product-subtitle", `Error: ${error.message}`);
  } finally {
    if (busy) busy.active = false;
  }
}

/** Render Ready/Blocked cards with the exact missing critical field names. */
function renderReadinessSummary(overall, sections) {
  const container = document.getElementById("readiness-caption");
  container.innerHTML = "";
  for (const item of EVIDENCE) {
    const summary = overall[item.key] || {};
    const missing = criticalGapNames(sections, item.key);
    const row = document.createElement("div");
    row.className = `evidence-summary__row ${
      summary.is_ready ? "evidence-summary__row--ready" : "evidence-summary__row--blocked"
    }`;
    row.innerHTML = `
      <strong>${item.label}</strong>
      <span class="evidence-summary__state">${summary.is_ready ? "Ready" : "Blocked"}</span>
      <span>${summary.critical_present ?? 0}/${summary.critical_total ?? 0} critical present</span>
      <span>${summary.critical_gaps ?? 0} critical gaps · ${summary.non_critical_gaps ?? 0} other gaps</span>
    `;
    if (missing.length) {
      const alert = document.createElement("span");
      alert.className = "evidence-summary__missing";
      alert.textContent = `Missing: ${missing.join(", ")}`;
      row.appendChild(alert);
    }
    container.appendChild(row);
  }
}

function setText(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = value ?? "";
}

/** Open the export page with the current model and variant preselected. */
function onExport() {
  const params = new URLSearchParams({ model_id: state.modelId });
  if (state.variantId) params.set("variant_id", state.variantId);
  pageRouter.navigate(`/export?${params}`);
}
