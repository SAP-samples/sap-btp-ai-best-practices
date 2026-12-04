/* Estimated LLM cost dashboard over the existing token aggregation endpoints. */
import "@ui5/webcomponents/dist/Title.js";
import "@ui5/webcomponents/dist/Text.js";
import "@ui5/webcomponents/dist/Panel.js";
import "@ui5/webcomponents/dist/Button.js";
import "@ui5/webcomponents/dist/Label.js";
import "@ui5/webcomponents/dist/Option.js";
import "@ui5/webcomponents/dist/Select.js";
import "@ui5/webcomponents/dist/StepInput.js";

import {
  usageSummary,
  usageByOperation,
  usageByProduct,
  usageTimeseries,
  resetUsage
} from "../../services/api.js";
import { barDatasets } from "../../modules/charts.js";
import { buildUsageDateRange } from "../../modules/usage-range.js";
import {
  usageOperationChartSpec,
  usageProductChartHeight,
  usageProductChartSpec,
  usageTimeseriesChartSpec
} from "../../modules/usage-chart-data.js";
import {
  annualQualityReportCost,
  formatEstimatedEur,
  tokenCostEur,
  usageCostEur
} from "../../modules/usage-cost.js";

/** Initialize the filter/reset controls and load the complete usage dashboard. */
export default async function initUsagePage() {
  const unit = document.getElementById("usage-range-unit");
  const amount = document.getElementById("usage-range-value");
  const reset = document.getElementById("usage-reset-btn");

  unit.addEventListener("change", async () => {
    toggleRangeAmount();
    await loadUsage(currentRange());
  });
  amount.addEventListener("change", async () => {
    amount.value = Math.max(1, Math.trunc(Number(amount.value) || 1));
    await loadUsage(currentRange());
  });
  reset.addEventListener("click", onResetUsage);

  toggleRangeAmount();
  await loadUsage(currentRange());
}

/** Load every dashboard widget with one shared date filter. */
async function loadUsage(filters) {
  await Promise.all([
    loadSummary(filters),
    loadTimeseries(filters),
    loadByOperation(filters),
    loadByProduct(filters)
  ]);
}

/** Return the active rolling range, or an empty all-time filter. */
function currentRange() {
  const unit = document.getElementById("usage-range-unit").selectedOption?.value || "all";
  const amount = document.getElementById("usage-range-value").value;
  return buildUsageDateRange(amount, unit);
}

/** Show and enable the quantity input only for a rolling unit. */
function toggleRangeAmount() {
  const allTime = document.getElementById("usage-range-unit").selectedOption?.value === "all";
  document.getElementById("usage-range-quantity").hidden = allTime;
  document.getElementById("usage-range-value").disabled = allTime;
}

/** Confirm and permanently clear the HANA usage history behind cost estimates. */
async function onResetUsage() {
  if (!window.confirm(
    "Permanently delete the HANA usage history behind these cost estimates? " +
      "New model calls will continue counting."
  )) return;

  const button = document.getElementById("usage-reset-btn");
  button.loading = true;
  button.disabled = true;
  try {
    await resetUsage();
    await loadUsage(currentRange());
  } catch (error) {
    console.error("Cost history reset failed:", error);
    window.alert("Cost history could not be reset. Please try again.");
  } finally {
    button.loading = false;
    button.disabled = false;
  }
}

/** Load and render the summary tiles. */
async function loadSummary(filters) {
  try {
    const data = await usageSummary(filters);
    setText("tile-total", formatEstimatedEur(usageCostEur(data)));
    setText("tile-raw-input", formatEstimatedEur(
      tokenCostEur(data.input_tokens, "input_tokens")
    ));
    setText("tile-cache-read", formatEstimatedEur(
      tokenCostEur(data.cache_read_input_tokens, "cache_read_input_tokens")
    ));
    setText("tile-cache-write", formatEstimatedEur(
      tokenCostEur(data.cache_write_input_tokens, "cache_write_input_tokens")
    ));
    setText("tile-output", formatEstimatedEur(
      tokenCostEur(data.output_tokens, "output_tokens")
    ));
    setText("tile-calls", Number(data.event_count || 0).toLocaleString());
  } catch (error) {
    console.error("Usage summary failed:", error);
  }
}

/** Load and render daily model-specific estimated-cost bars. */
async function loadTimeseries(filters) {
  try {
    const data = await usageTimeseries(filters);
    barDatasets(
      document.getElementById("usage-timeseries"),
      usageTimeseriesChartSpec(data.points || [])
    );
  } catch (error) {
    console.error("Usage timeseries failed:", error);
  }
}

/** Load and render four-category cost plus the annual report scenario. */
async function loadByOperation(filters) {
  try {
    const data = await usageByOperation(filters);
    const annual = annualQualityReportCost(data.groups || []);
    setText(
      "tile-annual",
      annual === null ? "Insufficient data" : formatEstimatedEur(annual)
    );
    barDatasets(
      document.getElementById("usage-by-operation"),
      usageOperationChartSpec(data.groups || [])
    );
  } catch (error) {
    console.error("Usage by-operation failed:", error);
  }
}

/** Load and render model-labelled estimated cost for every product. */
async function loadByProduct(filters) {
  try {
    const data = await usageByProduct(filters);
    const spec = usageProductChartSpec(data.groups || []);
    const canvas = document.getElementById("usage-by-product");
    canvas.parentElement.style.height = `${usageProductChartHeight(
      spec.productCount,
      spec.modelCount
    )}px`;
    barDatasets(canvas, spec);
  } catch (error) {
    console.error("Usage by-product failed:", error);
  }
}

/** Replace one dashboard element's text when the element is present. */
function setText(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = value ?? "–";
}
