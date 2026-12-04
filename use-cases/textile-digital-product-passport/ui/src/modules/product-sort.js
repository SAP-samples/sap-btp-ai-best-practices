import { formatCompactValue } from "./value-display.js";

/** Sortable product-table fields and their value accessors. */
const ACCESSORS = {
  model: (product) => product.model_id,
  supplier: (product) => product.supplier,
  category: (product) => product.category,
  status: (product) => Number(Boolean(product.readiness?.is_ready)),
  critical_gaps: (product) => product.readiness?.critical_gaps,
  non_critical_gaps: (product) => product.readiness?.non_critical_gaps,
  variant_critical_gaps: (product) => product.readiness?.variant_critical_gaps
};

const NUMERIC_KEYS = new Set([
  "model",
  "status",
  "critical_gaps",
  "non_critical_gaps",
  "variant_critical_gaps"
]);
const TEXT_COMPARE = new Intl.Collator(undefined, {
  numeric: true,
  sensitivity: "base"
});

/**
 * Return a sorted product-table copy without mutating the API response.
 *
 * @param {Array<object>} products Product summaries from the portfolio API.
 * @param {string} key One supported column key.
 * @param {"Ascending"|"Descending"} direction Requested UI5 sort direction.
 * @returns {Array<object>} Sorted product summaries with blank values last.
 */
export function sortProducts(products, key, direction) {
  const valueOf = ACCESSORS[key];
  if (!valueOf) return [...products];
  const descending = direction === "Descending";
  return [...products].sort((left, right) => {
    const leftRaw = valueOf(left);
    const rightRaw = valueOf(right);
    const leftValue = NUMERIC_KEYS.has(key) ? leftRaw : formatCompactValue(leftRaw);
    const rightValue = NUMERIC_KEYS.has(key) ? rightRaw : formatCompactValue(rightRaw);
    const leftBlank = leftValue === null || leftValue === undefined || leftValue === "";
    const rightBlank = rightValue === null || rightValue === undefined || rightValue === "";
    if (leftBlank || rightBlank) return Number(leftBlank) - Number(rightBlank);

    const compared = NUMERIC_KEYS.has(key)
      ? Number(leftValue) - Number(rightValue)
      : TEXT_COMPARE.compare(String(leftValue), String(rightValue));
    return descending ? -compared : compared;
  });
}
