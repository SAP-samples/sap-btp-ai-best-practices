import { formatCompactValue } from "./value-display.js";

/** Return the accessible suggestion label for one product search result. */
export function productSearchLabel(product) {
  const name = formatCompactValue(product.name);
  return name ? `${name} (${product.model_id})` : product.model_id;
}

/** Return the product whose material code exactly matches typed input. */
export function findProductByMaterialCode(products, value) {
  const materialCode = String(value || "").trim();
  return products.find((product) => product.model_id === materialCode) || null;
}
