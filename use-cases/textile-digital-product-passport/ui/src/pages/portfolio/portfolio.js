/* Portfolio readiness dashboard: aggregate KPIs, per-section bars, product table. */
import "@ui5/webcomponents/dist/Title.js";
import "@ui5/webcomponents/dist/Text.js";
import "@ui5/webcomponents/dist/Panel.js";
import "@ui5/webcomponents/dist/BusyIndicator.js";
import "@ui5/webcomponents/dist/Input.js";
import "@ui5/webcomponents/dist/Table.js";
import "@ui5/webcomponents/dist/TableHeaderRow.js";
import "@ui5/webcomponents/dist/TableHeaderCell.js";
import "@ui5/webcomponents/dist/TableRow.js";
import "@ui5/webcomponents/dist/TableCell.js";
import "@ui5/webcomponents/dist/Label.js";
import "@ui5/webcomponents/dist/Select.js";
import "@ui5/webcomponents/dist/Option.js";

import { getPortfolioReadiness } from "../../services/api.js";
import { barDatasets } from "../../modules/charts.js";
import { mountAgentChat } from "../../modules/agent-chat.js";
import { sortProducts } from "../../modules/product-sort.js";
import { pageRouter } from "../../modules/router.js";
import { formatCompactValue } from "../../modules/value-display.js";

const PAGE_SIZE = 50;
let portfolioProducts = [];
let productSort = { key: null, direction: "Ascending" };
let productSearch = "";
let productPage = 0;
let matchedTotal = 0;
// Evidence view the KPIs and product rows are computed against. "authoritative"
// combines each field from its client-assigned source.
let portfolioView = "authoritative";

export default async function initPortfolioPage() {
  // Portfolio chat has no single product subject.
  mountAgentChat(document.getElementById("chat-rail"), { getSubject: () => null });
  portfolioProducts = [];
  productSort = { key: null, direction: "Ascending" };
  productSearch = "";
  productPage = 0;
  matchedTotal = 0;
  portfolioView = "authoritative";
  setupProductSorting();
  setupProductSearch();
  setupProductPagination();

  const refreshBtn = document.getElementById("refresh-btn");
  refreshBtn?.addEventListener("click", () => {
    productPage = 0;
    load(true);
  });

  const viewSelect = document.getElementById("portfolio-view");
  viewSelect?.addEventListener("change", (event) => {
    portfolioView = event.detail?.selectedOption?.value || "authoritative";
    productPage = 0;
    load(false);
  });

  await load(false);
}

// One response carries both aggregate metrics and product rows. refresh=true
// forces the backend to rebuild its cached portfolio snapshot.
/** Load the aggregate dashboard and one server-paged product result set. */
async function load(refresh) {
  const refreshBtn = document.getElementById("refresh-btn");
  const busy = document.getElementById("products-busy");
  if (refreshBtn) refreshBtn.loading = true;
  if (busy) busy.active = true;
  try {
    const data = await getPortfolioReadiness({
      view: portfolioView,
      offset: productPage * PAGE_SIZE,
      limit: PAGE_SIZE,
      search: productSearch || undefined,
      refresh: refresh || undefined
    });
    renderAggregate(data);
    renderProducts(data);
  } catch (error) {
    console.error("Portfolio load failed:", error);
  } finally {
    if (refreshBtn) refreshBtn.loading = false;
    if (busy) busy.active = false;
  }
}

/** Render portfolio-wide KPI tiles and the per-section chart. */
function renderAggregate(data) {
  setText("tile-products", data.products_total);
  setText("tile-ready", data.ready_products);
  setText("tile-blocked", data.blocked_products);
  setText("tile-critical-gaps", data.critical_gaps);
  setText("tile-other-gaps", data.non_critical_gaps);
  setText("tile-variant-gaps", data.variant_critical_gaps ?? 0);
  setText("portfolio-freshness", freshnessLabel(data.built_at));

  const sections = data.by_section || [];
  barDatasets(document.getElementById("section-bars"), {
    labels: sections.map((s) => s.section),
    datasets: [
      {
        label: "Critical gaps",
        data: sections.map((section) => section.critical_gaps),
        backgroundColor: "#b91c1c"
      },
      {
        label: "Other gaps",
        data: sections.map((section) => section.non_critical_gaps),
        backgroundColor: "#94a3b8"
      }
    ],
    horizontal: true,
    stacked: true
  });
}

/** Replace the product table rows with the bounded portfolio response page. */
function renderProducts(data) {
  portfolioProducts = [...(data.products || [])];
  matchedTotal = data.matched_total ?? data.products_total ?? 0;
  renderProductRows();
  renderPagination();
}

/** Render product rows in the active column-sort order. */
function renderProductRows() {
  const table = document.getElementById("products-table");
  const products = productSort.key
    ? sortProducts(portfolioProducts, productSort.key, productSort.direction)
    : portfolioProducts;
  // Clear any previously rendered rows (keeps the header row intact).
  table.querySelectorAll("ui5-table-row").forEach((row) => row.remove());
  for (const product of products) {
    table.appendChild(productRow(product));
  }
  if (products.length === 0) {
    const empty = document.createElement("ui5-table-row");
    const message = productSearch
      ? "No products match your search."
      : "No products found.";
    empty.innerHTML = `<ui5-table-cell>${message}</ui5-table-cell>`;
    table.appendChild(empty);
  }
}

/** Run a server-side catalog search only when the Search button is pressed. */
function setupProductSearch() {
  document.getElementById("product-search-btn")?.addEventListener("click", () => {
    productSearch = document.getElementById("product-search").value.trim();
    productPage = 0;
    load(false);
  });
}

/** Bind the fixed 50-item page controls to the current server-side result set. */
function setupProductPagination() {
  document.getElementById("products-prev-btn")?.addEventListener("click", () => {
    if (productPage === 0) return;
    productPage -= 1;
    load(false);
  });
  document.getElementById("products-next-btn")?.addEventListener("click", () => {
    if ((productPage + 1) * PAGE_SIZE >= matchedTotal) return;
    productPage += 1;
    load(false);
  });
}

/** Render the active range and disable pagination directions with no rows. */
function renderPagination() {
  const previous = document.getElementById("products-prev-btn");
  const next = document.getElementById("products-next-btn");
  const status = document.getElementById("products-page-status");
  const first = matchedTotal ? productPage * PAGE_SIZE + 1 : 0;
  const last = Math.min((productPage + 1) * PAGE_SIZE, matchedTotal);
  previous.disabled = productPage === 0;
  next.disabled = last >= matchedTotal;
  status.textContent = matchedTotal
    ? `${first}–${last} of ${matchedTotal}`
    : "No matching products";
}

/** Bind each visible column label to ascending/descending table sorting. */
function setupProductSorting() {
  document
    .querySelectorAll("#products-table ui5-table-header-cell[data-sort-key]")
    .forEach((header) => {
      header.querySelector("button")?.addEventListener("click", () => {
        const key = header.dataset.sortKey;
        productSort = {
          key,
          direction:
            productSort.key === key && productSort.direction === "Ascending"
              ? "Descending"
              : "Ascending"
        };
        document
          .querySelectorAll("#products-table ui5-table-header-cell[data-sort-key]")
          .forEach((cell) => {
            cell.sortIndicator = cell.dataset.sortKey === key
              ? productSort.direction
              : "None";
          });
        renderProductRows();
      });
    });
}

function freshnessLabel(builtAt) {
  if (!builtAt) return "";
  try {
    return `Data as of ${new Date(builtAt).toLocaleString()}`;
  } catch {
    return "";
  }
}

function productRow(product) {
  const row = document.createElement("ui5-table-row");
  row.setAttribute("interactive", "");
  const summary = product.readiness || {};

  const model = document.createElement("ui5-table-cell");
  model.textContent = product.model_id;
  const supplier = document.createElement("ui5-table-cell");
  supplier.textContent = formatCompactValue(product.supplier) || "—";
  const category = document.createElement("ui5-table-cell");
  category.textContent = formatCompactValue(product.category) || "—";

  const status = document.createElement("ui5-table-cell");
  const statusLabel = document.createElement("span");
  statusLabel.className = summary.is_ready
    ? "readiness-state readiness-state--ready"
    : "readiness-state readiness-state--blocked";
  statusLabel.textContent = summary.is_ready ? "Ready" : "Blocked";
  status.appendChild(statusLabel);

  const criticalGaps = document.createElement("ui5-table-cell");
  criticalGaps.textContent = summary.critical_gaps ?? 0;
  const otherGaps = document.createElement("ui5-table-cell");
  otherGaps.textContent = summary.non_critical_gaps ?? 0;
  const variantGaps = document.createElement("ui5-table-cell");
  variantGaps.textContent = summary.variant_critical_gaps ?? 0;

  row.append(
    model, supplier, category, status, criticalGaps, otherGaps, variantGaps
  );
  row.addEventListener("click", () => {
    pageRouter.navigate(`/product/${encodeURIComponent(product.model_id)}`);
  });
  return row;
}

function setText(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = value ?? "–";
}
