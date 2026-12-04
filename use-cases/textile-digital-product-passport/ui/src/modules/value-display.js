/**
 * Format contract-facing DPP values and their structured evidence details.
 *
 * The API deliberately keeps lists/objects as JSON. These helpers are the only
 * place that converts them to user-facing text, preventing implicit JavaScript
 * coercion from producing "[object Object]".
 */

/**
 * Format one field value as readable multiline text.
 *
 * @param {*} value Contract-facing value.
 * @param {*} details Optional evidence details aligned with the value.
 * @param {string|null|undefined} unit Display unit.
 * @returns {string} Scalar text or a nested bullet list.
 */
export function formatFieldValue(value, details, unit) {
  if (isEmpty(value)) {
    return isEmpty(details) ? "—" : formatStructured(details, 0);
  }
  if (Array.isArray(value)) {
    if (value.some(Array.isArray)) {
      return formatStructured(value, 0);
    }
    return value
      .map((item, index) => {
        const itemDetails = Array.isArray(details) ? details[index] : null;
        // Only role-headed items (care instructions) expand their remaining
        // keys underneath; other objects are fully shown on the first line.
        const embeddedDetails = hasRoleHeader(item)
          ? Object.fromEntries(
              Object.entries(item).filter(([key]) => !["role", "label"].includes(key))
            )
          : null;
        const renderedDetails = !isEmpty(itemDetails) ? itemDetails : embeddedDetails;
        const first = `- ${formatLeafOrObject(item, unit)}`;
        return isEmpty(renderedDetails)
          ? first
          : `${first}\n${indent(formatStructured(renderedDetails, 0), 2)}`;
      })
      .join("\n");
  }
  const primary = formatLeafOrObject(value, unit);
  return isEmpty(details)
    ? primary
    : `${primary}\n${formatStructured(details, 0)}`;
}

/**
 * Format a compact identity/table label without losing structured values.
 *
 * @param {*} value Value returned by the API.
 * @returns {string} Single-line label.
 */
export function formatCompactValue(value) {
  if (isEmpty(value)) return "";
  if (Array.isArray(value)) {
    return value.map((item) => formatCompactValue(item)).filter(Boolean).join(", ");
  }
  if (isPlainObject(value)) {
    return Object.entries(value)
      .filter(([, item]) => !isEmpty(item))
      .map(([key, item]) => `${humanize(key)}: ${formatCompactValue(item)}`)
      .join("; ");
  }
  return String(value);
}

/**
 * Format one product-variant option without empty label fragments.
 *
 * @param {{identifier:string, size?:string|null, ean?:string|null}} variant
 *   Resolver match containing the 16-digit material and optional current data.
 * @returns {string} Variant ID followed by available size and EAN labels.
 */
export function formatVariantOption(variant) {
  return [
    variant.identifier,
    variant.size ? `Size ${variant.size}` : null,
    variant.ean ? `EAN ${variant.ean}` : null
  ].filter(Boolean).join(" · ");
}

/**
 * Format variant locations that have a field value without copying that value.
 *
 * @param {Array<{variant_id:string,size?:string|null}>} variants Field-availability rows.
 * @returns {string} Semicolon-separated variant and optional size labels.
 */
export function formatVariantAvailability(variants) {
  return (variants || [])
    .map((variant) => formatVariantOption({
      identifier: variant.variant_id,
      size: variant.size
    }))
    .join("; ");
}

/**
 * Summarise sibling-variant availability as a count plus sizes, for cell text.
 *
 * The full identifier list (formatVariantAvailability) is long; this short form
 * keeps the table readable and leaves the identifiers for a tooltip.
 *
 * @param {Array<{variant_id:string,size?:string|null}>} variants Field-availability rows.
 * @returns {string} e.g. "Set on 2 variants (M, L) — select one to view"; "" when empty.
 */
export function formatVariantAvailabilitySummary(variants) {
  const rows = variants || [];
  if (!rows.length) return "";
  const sizes = rows.map((variant) => variant.size).filter(Boolean);
  const noun = rows.length === 1 ? "variant" : "variants";
  const sizeText = sizes.length ? ` (${sizes.join(", ")})` : "";
  return `Set on ${rows.length} ${noun}${sizeText} — select one to view`;
}

/**
 * Format a structured value as nested bullet lines.
 *
 * @param {*} value Structured JSON value.
 * @param {number} depth Current nesting depth.
 * @returns {string} Multiline text.
 */
function formatStructured(value, depth) {
  if (Array.isArray(value)) {
    return value
      .map((item, index) =>
        Array.isArray(item)
          ? `${"  ".repeat(depth)}- Evidence set ${index + 1}:\n${formatStructured(item, depth + 1)}`
          : `${"  ".repeat(depth)}- ${formatLeafOrObject(item)}`
      )
      .join("\n");
  }
  if (isPlainObject(value)) {
    return Object.entries(value)
      .filter(([, item]) => !isEmpty(item))
      .map(([key, item]) => {
        const label = humanize(key);
        if (Array.isArray(item) || isPlainObject(item)) {
          return `${"  ".repeat(depth)}- ${label}:\n${formatStructured(item, depth + 1)}`;
        }
        return `${"  ".repeat(depth)}- ${label}: ${String(item)}`;
      })
      .join("\n");
  }
  return `${"  ".repeat(depth)}- ${String(value)}`;
}

/**
 * Format one value, preferring care-instruction labels when present.
 *
 * @param {*} value Value to format.
 * @param {string|null|undefined} unit Optional display unit.
 * @returns {string} Human-readable first line.
 */
function formatLeafOrObject(value, unit) {
  if (Array.isArray(value)) {
    return formatStructured(value, 0);
  }
  if (isPlainObject(value)) {
    if (hasRoleHeader(value)) {
      const label = value.label || value.standard_code || value.internal_code;
      return `${humanize(value.role)}: ${label}`;
    }
    return formatCompactValue(value);
  }
  const text = String(value);
  return unit ? `${text} ${unit}` : text;
}

/**
 * Return whether a list item carries a "Role: label" header (care instructions).
 *
 * @param {*} value List item.
 * @returns {boolean}
 */
function hasRoleHeader(value) {
  return isPlainObject(value) && Boolean(value.role) &&
    Boolean(value.label || value.standard_code || value.internal_code);
}

/** @param {string} value @returns {string} */
function indent(value, spaces) {
  const prefix = " ".repeat(spaces);
  return value
    .split("\n")
    .map((line) => `${prefix}${line}`)
    .join("\n");
}

/** @param {string} key @returns {string} */
function humanize(key) {
  const text = String(key).replaceAll("_", " ").trim();
  return text ? `${text[0].toUpperCase()}${text.slice(1)}` : "Value";
}

/** @param {*} value @returns {boolean} */
function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/** @param {*} value @returns {boolean} */
function isEmpty(value) {
  return value === null || value === undefined || value === "" ||
    (Array.isArray(value) && value.length === 0) ||
    (isPlainObject(value) && Object.keys(value).length === 0);
}
