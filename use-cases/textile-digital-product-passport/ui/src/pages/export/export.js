/* DPP export page: search for a product, preview the clean or governed JSON,
   and download it. Reuses /products and /dpp/{id}/export. */
import "@ui5/webcomponents/dist/Title.js";
import "@ui5/webcomponents/dist/Text.js";
import "@ui5/webcomponents/dist/Label.js";
import "@ui5/webcomponents/dist/Button.js";
import "@ui5/webcomponents/dist/Input.js";
import "@ui5/webcomponents/dist/features/InputSuggestions.js";
import "@ui5/webcomponents/dist/Select.js";
import "@ui5/webcomponents/dist/Option.js";
import "@ui5/webcomponents/dist/CheckBox.js";
import "@ui5/webcomponents/dist/Panel.js";

import {
  listProducts,
  resolveProduct,
  exportDpp,
  downloadDpp,
  startBatchExport,
  getBatchExportJob,
  downloadBatchExport
} from "../../services/api.js";
import { formatVariantOption } from "../../modules/value-display.js";
import {
  findProductByMaterialCode,
  productSearchLabel
} from "../../modules/export-product-search.js";

const SEARCH_LIMIT = 50;
const POLL_MS = 1500;
const EXPORT_TERMINAL = new Set(["SUCCEEDED", "FAILED"]);
// selected: model_ids ticked for batch export, persisted across searches.
const state = { products: [], modelId: "", selected: new Set(), exportPoll: null };

/** Initialise product search, dependent controls, and export actions. */
export default async function initExportPage() {
  clearInterval(state.exportPoll);
  Object.assign(state, {
    products: [], modelId: "", selected: new Set(), exportPoll: null
  });
  const query = new URLSearchParams(window.location.search);
  const input = document.getElementById("product-search");
  input.addEventListener("input", () => {
    if (input.value !== state.modelId) {
      input.replaceChildren();
      state.products = [];
      clearSelectedProduct();
      setSearchStatus("");
    }
  });
  input.addEventListener("selection-change", (event) => {
    const modelId = event.detail.item?.dataset.modelId || "";
    if (modelId) {
      input.value = modelId;
      selectProduct(modelId);
    }
  });
  document.getElementById("product-search-btn").addEventListener("click", () =>
    searchProducts()
  );

  const modelId = query.get("model_id") || "";
  input.value = modelId;
  if (modelId) await searchProducts(query.get("variant_id") || "", false);
  document.getElementById("preview-btn").addEventListener("click", onPreview);
  document.getElementById("download-btn").addEventListener("click", onDownload);
  document
    .getElementById("select-all-btn")
    .addEventListener("click", onToggleSelectAll);
  document
    .getElementById("export-selected-btn")
    .addEventListener("click", onExportSelected);
  document
    .getElementById("export-all-btn")
    .addEventListener("click", onExportAll);
  updateSelectedCount();
}

/** Search the complete catalog on demand and expose at most 50 suggestions. */
async function searchProducts(preselectedVariant = "", showSuggestions = true) {
  const input = document.getElementById("product-search");
  const button = document.getElementById("product-search-btn");
  const search = input.value.trim();
  if (!search) {
    state.products = [];
    input.replaceChildren();
    clearSelectedProduct();
    return;
  }
  button.loading = true;
  try {
    const data = await listProducts({ search, limit: SEARCH_LIMIT });
    state.products = data.products || [];
    input.replaceChildren(...state.products.map(productSuggestion));
    renderBatchResults();
    const product = findProductByMaterialCode(state.products, search);
    if (product) {
      await selectProduct(product.model_id, preselectedVariant);
    } else {
      clearSelectedProduct();
    }
    setSearchStatus(searchStatus(data.total || 0, state.products.length));
    input.open = showSuggestions && !product && state.products.length > 0;
  } catch (error) {
    console.error("Product list failed:", error);
    setSearchStatus(`Search failed: ${error.message}`);
  } finally {
    button.loading = false;
  }
}

/** Create one searchable UI5 suggestion without interpolating external data. */
function productSuggestion(product) {
  const suggestion = document.createElement("ui5-suggestion-item");
  suggestion.dataset.modelId = product.model_id;
  suggestion.text = productSearchLabel(product);
  suggestion.additionalText = product.model_id;
  return suggestion;
}

/** Commit a selected product and refresh its dependent variant list. */
async function selectProduct(modelId, preselectedVariant = "") {
  if (modelId === state.modelId && !preselectedVariant) return;
  state.modelId = modelId;
  document.getElementById("product-search").open = false;
  setDependentControls(true);
  await populateVariants(modelId, preselectedVariant);
}

/** Clear the selected product whenever free typing no longer identifies one. */
function clearSelectedProduct() {
  state.modelId = "";
  document.getElementById("export-variant").innerHTML =
    `<ui5-option value="">Model (all variants)</ui5-option>`;
  setDependentControls(false);
}

/** Enable evidence and variant choices only for an identified product. */
function setDependentControls(enabled) {
  document.getElementById("export-view").disabled = !enabled;
  document.getElementById("export-variant").disabled = !enabled;
}

/** Render the server-side result count without storing the complete catalog. */
function setSearchStatus(text) {
  document.getElementById("product-search-status").textContent = text;
}

/** Describe bounded suggestions when a broad search matches more than 50 rows. */
function searchStatus(total, returned) {
  if (!total) return "No matching products.";
  if (total > returned) return `${total} matches; refine the search to see more than ${returned}.`;
  return `${total} matching product${total === 1 ? "" : "s"}.`;
}

/** Populate variants for one selected model, preserving an optional deep link. */
async function populateVariants(modelId, preselectedVariant = "") {
  const select = document.getElementById("export-variant");
  select.innerHTML = `<ui5-option value="">Model (all variants)</ui5-option>`;
  try {
    const resolved = await resolveProduct(modelId);
    if (modelId !== state.modelId) return;
    const variants = (resolved.matches || [])
      .filter((item) => item.subject_type === "variant")
      .sort((left, right) => left.identifier.localeCompare(right.identifier));
    for (const variant of variants) {
      const option = document.createElement("ui5-option");
      option.value = variant.identifier;
      option.textContent = formatVariantOption(variant);
      option.selected = variant.identifier === preselectedVariant;
      select.appendChild(option);
    }
  } catch (error) {
    console.error("Variant list failed:", error);
  }
}

/** Read the selected export inputs from the page state and controls. */
function currentOptions() {
  return {
    modelId: state.modelId,
    variantId: document.getElementById("export-variant").selectedOption?.value,
    view: document.getElementById("export-view").selectedOption?.value || "authoritative",
    envelope: document.getElementById("envelope-cb").checked,
    includeMissing: document.getElementById("missing-cb").checked
  };
}

/** Render the selected DPP JSON in the preview panel. */
async function onPreview() {
  const { modelId, variantId, view, envelope, includeMissing } = currentOptions();
  const preview = document.getElementById("export-preview");
  if (!modelId) {
    preview.textContent = "Choose a product first.";
    return;
  }
  const button = document.getElementById("preview-btn");
  button.loading = true;
  preview.textContent = "Loading…";
  try {
    const doc = await exportDpp(modelId, {
      view,
      variantId,
      envelope,
      includeMissing
    });
    preview.textContent = JSON.stringify(doc, null, 2);
  } catch (error) {
    preview.textContent = `Error: ${error.message}`;
  } finally {
    button.loading = false;
  }
}

/** Download the selected DPP JSON attachment. */
async function onDownload() {
  const { modelId, variantId, view, envelope, includeMissing } = currentOptions();
  if (!modelId) return;
  const button = document.getElementById("download-btn");
  const preview = document.getElementById("export-preview");
  button.loading = true;
  try {
    await downloadDpp(modelId, { view, variantId, envelope, includeMissing });
  } catch (error) {
    preview.textContent = `Download failed: ${error.message}`;
  } finally {
    button.loading = false;
  }
}

/* --------------------------- batch export --------------------------- */

/** Render current search results as a checkbox list, preserving selection. */
function renderBatchResults() {
  const container = document.getElementById("batch-results");
  container.innerHTML = "";
  if (!state.products.length) {
    const hint = document.createElement("ui5-text");
    hint.textContent = "Search above to list products to select.";
    container.appendChild(hint);
    updateSelectAllLabel();
    return;
  }
  for (const product of state.products) {
    const row = document.createElement("label");
    row.className = "batch-row";
    const box = document.createElement("input");
    box.type = "checkbox";
    box.value = product.model_id;
    box.checked = state.selected.has(product.model_id);
    box.addEventListener("change", () => {
      if (box.checked) state.selected.add(product.model_id);
      else state.selected.delete(product.model_id);
      updateSelectedCount();
    });
    const text = document.createElement("span");
    text.textContent = productSearchLabel(product);
    row.append(box, text);
    container.appendChild(row);
  }
  updateSelectAllLabel();
}

/** Reflect the selection size on the "Export selected" button. */
function updateSelectedCount() {
  const button = document.getElementById("export-selected-btn");
  const count = state.selected.size;
  button.textContent = `Export selected (${count})`;
  button.disabled = count === 0;
  updateSelectAllLabel();
}

/** Whether every currently-listed product is already selected. */
function allListedSelected() {
  return (
    state.products.length > 0 &&
    state.products.every((product) => state.selected.has(product.model_id))
  );
}

/** Toggle the select-all button between "Select all" and "Clear selection". */
function updateSelectAllLabel() {
  const button = document.getElementById("select-all-btn");
  button.disabled = state.products.length === 0;
  button.textContent = allListedSelected() ? "Clear selection" : "Select all";
}

/** Tick or untick every product in the current search results at once. */
function onToggleSelectAll() {
  if (allListedSelected()) {
    for (const product of state.products) state.selected.delete(product.model_id);
  } else {
    for (const product of state.products) state.selected.add(product.model_id);
  }
  renderBatchResults();
  updateSelectedCount();
}

/** Read the batch-panel export options (independent of the single-product row). */
function batchOptions() {
  return {
    view: document.getElementById("batch-view").selectedOption?.value || "authoritative",
    envelope: document.getElementById("batch-envelope-cb").checked,
    include_missing: document.getElementById("batch-missing-cb").checked
  };
}

/** Start a zip export for the ticked products and poll it to completion. */
async function onExportSelected() {
  if (!state.selected.size) return;
  await runBatchExport(
    { model_ids: [...state.selected], ...batchOptions() },
    document.getElementById("export-selected-btn")
  );
}

/** Start a zip export for the entire database after an explicit confirmation. */
async function onExportAll() {
  if (!window.confirm("Export every product's DPP into one zip? This may take a while.")) {
    return;
  }
  await runBatchExport(
    { all_products: true, ...batchOptions() },
    document.getElementById("export-all-btn")
  );
}

/** Kick off a batch-export job and poll it, downloading the zip when ready. */
async function runBatchExport(body, button) {
  clearInterval(state.exportPoll);
  button.loading = true;
  setBatchStatus("Starting export…");
  let jobId;
  try {
    const job = await startBatchExport(body);
    jobId = job.job_id;
  } catch (error) {
    button.loading = false;
    setBatchStatus(`Export failed to start: ${error.message}`);
    return;
  }
  let settled = false;
  state.exportPoll = setInterval(async () => {
    try {
      const job = await getBatchExportJob(jobId);
      setBatchStatus(
        `Status: ${job.status} (${job.progress_current}/${job.progress_total || "?"})`
      );
      if (!EXPORT_TERMINAL.has(job.status)) return;
      if (settled) return; // ponytail: overlapping in-flight ticks; first terminal wins
      settled = true;
      clearInterval(state.exportPoll);
      button.loading = false;
      if (job.status === "SUCCEEDED") {
        setBatchStatus(
          `Exported ${job.product_count} product(s)` +
            (job.error_count ? `, ${job.error_count} skipped` : "") +
            ". Downloading zip…"
        );
        await downloadBatchExport(jobId);
      } else {
        setBatchStatus(`Export failed: ${job.error_message || "no detail"}`);
      }
    } catch (error) {
      clearInterval(state.exportPoll);
      button.loading = false;
      setBatchStatus(`Error: ${error.message}`);
    }
  }, POLL_MS);
}

function setBatchStatus(text) {
  const el = document.getElementById("batch-status");
  if (el) el.textContent = text ?? "";
}
