/**
 * HTML helpers for building markup from data (store names, DMA names, agent
 * output, validation messages) without allowing script injection.
 *
 * Usage:
 *   import { escapeHtml } from "../../utils/html.js";
 *   container.innerHTML = `<span title="${escapeHtml(name)}">${escapeHtml(name)}</span>`;
 */

const HTML_ESCAPES = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
  "`": "&#96;"
};

/**
 * Escape a value for use in HTML text and in quoted attribute values.
 *
 * @param {unknown} value Any value; null/undefined become "".
 * @returns {string} The value as a string with & < > " ' ` replaced by entities.
 */
export function escapeHtml(value) {
  if (value === null || value === undefined) return "";
  return String(value).replace(/[&<>"'`]/g, (character) => HTML_ESCAPES[character]);
}
