/**
 * Render DPP field readiness as a section-grouped table with status pills.
 *
 * Consumes the /dpp/{id}/readiness response (its `sections[]`, each with a
 * `fields[]` carrying value_status). Used on the product detail page and, in a
 * compact form, in the quality review. Kept framework-free: it builds plain DOM
 * inside a container, so it works with the scaffold's HTML-injection router.
 */

import {
  formatFieldValue,
  formatVariantAvailability,
  formatVariantAvailabilitySummary
} from "./value-display.js";

/**
 * Return the names of critical fields blocking one evidence view.
 *
 * @param {Array<{fields:Array}>} sections Comparison sections from the API.
 * @param {"authoritative"|"current"|"printed_label"|"quality_report"|"differences"} view Evidence view key.
 * @returns {string[]} Blocking field names in displayed contract order.
 */
export function criticalGapNames(sections, view) {
  return (sections || []).flatMap((section) =>
    (section.fields || [])
      .filter((field) =>
        (view === "authoritative" ? field.authoritative : field.evidence?.[view])?.blocking
      )
      .map((field) => field.name || field.field_id)
  );
}

// Map a value_status to a semantic colour + label.
const STATUS_META = {
  AVAILABLE: { color: "#256f3a", bg: "#e6f4ea", label: "Ready" },
  MISSING: { color: "#b91c1c", bg: "#fde8e8", label: "Missing" },
  // Missing on the model but set on some sibling variants. Still a gap at model
  // level (backend status stays MISSING); this only changes the display.
  VARIANT_ONLY: { color: "#b45309", bg: "#fef3e2", label: "Variant-level only" },
  CANDIDATE: { color: "#b45309", bg: "#fef3e2", label: "Candidate" },
  REJECTED: { color: "#6b7280", bg: "#f1f5f9", label: "Rejected" },
  CONFLICT: { color: "#7c3aed", bg: "#f3e8ff", label: "Conflict" },
  // Empty on purpose (field flagged "not applicable when empty"): not a gap.
  NOT_APPLICABLE: { color: "#475569", bg: "#eef2f6", label: "Not applicable" },
  MATCH: { color: "#256f3a", bg: "#e6f4ea", label: "Match" },
  CURRENT_ONLY: { color: "#0a6ed1", bg: "#e8f3ff", label: "S/4 only" },
  PRINTED_ONLY: { color: "#0f828f", bg: "#e5f5f6", label: "Label supplier only" },
  QUALITY_ONLY: { color: "#9d4b00", bg: "#fbeee0", label: "Quality report only" },
  CRITICAL: { color: "#b91c1c", bg: "#fde8e8", label: "Critical" },
  NON_CRITICAL: { color: "#475569", bg: "#f1f5f9", label: "Non-critical" },
  // Authoritative-source badges. SAP reuses the S/4 blue, LABEL the teal.
  SAP: { color: "#0a6ed1", bg: "#e8f3ff", label: "Auth: S/4" },
  LABEL: { color: "#0f828f", bg: "#e5f5f6", label: "Auth: label supplier" },
  QUALITY: { color: "#9d4b00", bg: "#fbeee0", label: "Auth: Quality Report" }
};

// Human labels for authoritative-source tokens (fallback tooltip text).
const SOURCE_LABELS = { SAP: "S/4", LABEL: "Label supplier", QUALITY: "Quality Report" };

// Field-specific wording for NOT_APPLICABLE. Fields not listed here fall back
// to the generic "Not applicable" label and description.
const NOT_APPLICABLE_TEXT = {
  F005: {
    label: "No predecessor",
    describe: (dppUuid) =>
      "First version — no earlier DPP; identity unchanged" +
      (dppUuid ? ` (DPP UUID ${dppUuid})` : "")
  }
};

// Field that carries the passport's own UUID, quoted in the F005 description.
const DPP_UUID_FIELD_ID = "F001";

/**
 * Return a status pill isolated from its table-cell layout wrapper.
 *
 * @param {string} status value_status or comparison_status key.
 * @param {string} [labelOverride] Optional text replacing the default label.
 * @returns {HTMLElement}
 */
function _pill(status, labelOverride) {
  const base = STATUS_META[status] || {
    color: "#6b7280",
    bg: "#f1f5f9",
    label: status || "Unknown"
  };
  const meta = labelOverride ? { ...base, label: labelOverride } : base;
  // UI5 table cells stretch their direct slotted child to the row height. Keep
  // that layout behaviour on a transparent wrapper, never on the pill itself.
  const wrapper = document.createElement("div");
  wrapper.style.cssText = "display:flex;align-items:flex-start;justify-content:flex-start;";
  const pill = document.createElement("span");
  pill.textContent = meta.label;
  pill.style.cssText = `display:inline-flex;align-items:center;flex:0 0 auto;padding:0.1rem 0.55rem;border-radius:9999px;font-size:0.75rem;font-weight:600;line-height:1.1;white-space:nowrap;color:${meta.color};background:${meta.bg};`;
  wrapper.appendChild(pill);
  return wrapper;
}

/**
 * @param {HTMLElement} container - element to render into (cleared first)
 * @param {Array<{section:string,critical_present:number,critical_total:number,critical_gaps:number,non_critical_gaps:number,fields:Array}>} sections
 */
export function renderFieldStatus(container, sections) {
  if (!container) return;
  container.innerHTML = "";
  if (!sections || sections.length === 0) {
    const empty = document.createElement("ui5-text");
    empty.textContent = "No DPP fields are available.";
    container.appendChild(empty);
    return;
  }

  for (const section of sections) {
    const panel = document.createElement("ui5-panel");
    panel.className = "field-status__panel";
    panel.setAttribute(
      "header-text",
      `${section.section} — Critical ${section.critical_present}/${section.critical_total} · ` +
        `Blocking gaps ${section.critical_gaps} · Other gaps ${section.non_critical_gaps}`
    );
    // All sections start collapsed; the user expands what they want to inspect.
    panel.setAttribute("collapsed", "true");

    const table = document.createElement("ui5-table");
    table.setAttribute("overflow-mode", "Popin");
    table.innerHTML = `
      <ui5-table-header-row slot="headerRow">
        <ui5-table-header-cell>Field</ui5-table-header-cell>
        <ui5-table-header-cell>Importance</ui5-table-header-cell>
        <ui5-table-header-cell>Value</ui5-table-header-cell>
        <ui5-table-header-cell>Status</ui5-table-header-cell>
      </ui5-table-header-row>
    `;
    for (const field of section.fields || []) {
      const row = document.createElement("ui5-table-row");
      const nameCell = document.createElement("ui5-table-cell");
      nameCell.textContent = field.name || field.field_id || "";
      const valueCell = document.createElement("ui5-table-cell");
      valueCell.textContent = formatFieldValue(
        field.value ?? field.candidate_value,
        field.details,
        field.unit
      );
      valueCell.style.whiteSpace = "pre-wrap";
      const importanceCell = document.createElement("ui5-table-cell");
      importanceCell.appendChild(_pill(field.critical ? "CRITICAL" : "NON_CRITICAL"));
      const statusCell = document.createElement("ui5-table-cell");
      statusCell.appendChild(
        _pill(field.value_status, _notApplicableLabel(field.value_status, field.field_id))
      );
      row.append(nameCell, importanceCell, valueCell, statusCell);
      table.appendChild(row);
    }
    panel.appendChild(table);
    container.appendChild(panel);
  }
}

/**
 * Render aligned authoritative, S/4, label-supplier, and comparison evidence.
 *
 * @param {HTMLElement} container Host element, cleared before rendering.
 * @param {Array<{section:string,readiness:object,fields:Array}>} sections
 *   Comparison sections returned by the combined readiness endpoint.
 * @returns {void}
 */
export function renderEvidenceComparison(container, sections) {
  if (!container) return;
  container.innerHTML = "";
  if (!sections || sections.length === 0) {
    const empty = document.createElement("ui5-text");
    empty.textContent = "No DPP fields are available.";
    container.appendChild(empty);
    return;
  }

  const dppUuid = _authoritativeValue(sections, DPP_UUID_FIELD_ID);
  for (const section of sections) {
    const authoritative = section.readiness?.authoritative || {};
    const current = section.readiness?.current || {};
    const printed = section.readiness?.printed_label || {};
    const quality = section.readiness?.quality_report || {};
    const differences = section.readiness?.differences || {};
    const hasCriticalGap = Number(authoritative.critical_gaps || 0) > 0;
    const panel = document.createElement("ui5-panel");
    panel.className = "field-status__panel";
    if (hasCriticalGap) panel.classList.add("field-status__panel--blocked");
    panel.setAttribute(
      "header-text",
      `${hasCriticalGap ? "⚠ " : ""}${section.section} — Critical gaps: ` +
        `Authoritative ${authoritative.critical_gaps ?? 0} · ` +
        `S/4 ${current.critical_gaps ?? 0} · ` +
        `Label supplier ${printed.critical_gaps ?? 0} · Quality ${quality.critical_gaps ?? 0} · ` +
        `Differences ${differences.critical_gaps ?? 0} · ` +
        `Other gaps ${authoritative.non_critical_gaps ?? 0}`
    );
    if (!hasCriticalGap) panel.setAttribute("collapsed", "true");

    const table = document.createElement("ui5-table");
    table.className = "evidence-table";
    table.setAttribute("overflow-mode", "Popin");
    table.innerHTML = `
      <ui5-table-header-row slot="headerRow">
        <ui5-table-header-cell>Field</ui5-table-header-cell>
        <ui5-table-header-cell>Importance</ui5-table-header-cell>
        <ui5-table-header-cell>Authoritative</ui5-table-header-cell>
        <ui5-table-header-cell>S/4</ui5-table-header-cell>
        <ui5-table-header-cell>Label supplier export</ui5-table-header-cell>
        <ui5-table-header-cell>Quality Report</ui5-table-header-cell>
        <ui5-table-header-cell>Differences</ui5-table-header-cell>
      </ui5-table-header-row>
    `;
    for (const field of section.fields || []) {
      const row = document.createElement("ui5-table-row");
      // Shade rows whose critical field is absent from the authoritative view
      // (the view that decides readiness), matching blocked section headers.
      if (field.authoritative?.blocking) row.classList.add("evidence-table__row--blocked");
      const nameCell = document.createElement("ui5-table-cell");
      nameCell.textContent = field.name || field.field_id || "";
      const importanceCell = document.createElement("ui5-table-cell");
      const importanceStack = document.createElement("div");
      importanceStack.style.cssText = "display:flex;flex-direction:column;gap:0.25rem;";
      importanceStack.appendChild(
        _pill(field.authoritative?.critical ? "CRITICAL" : "NON_CRITICAL")
      );
      const authorityPill = _authorityPill(field);
      if (authorityPill) importanceStack.appendChild(authorityPill);
      importanceCell.appendChild(importanceStack);
      const authoritativeCell = _evidenceCell(field.authoritative, dppUuid);
      const currentCell = _evidenceCell(field.evidence?.current, dppUuid);
      const printedCell = _evidenceCell(field.evidence?.printed_label, dppUuid);
      const qualityCell = _evidenceCell(field.evidence?.quality_report, dppUuid);
      const comparisonCell = document.createElement("ui5-table-cell");
      comparisonCell.className = "evidence-table__comparison";
      comparisonCell.appendChild(
        _pill(field.comparison_status, _notApplicableLabel(field.comparison_status, field.field_id))
      );
      if (field.comparison_status === "CONFLICT") {
        const details = document.createElement("details");
        const summary = document.createElement("summary");
        summary.textContent = "View combined evidence";
        const value = document.createElement("div");
        const difference = field.evidence?.differences || {};
        value.className = "evidence-table__value";
        value.textContent = formatFieldValue(
          difference.value,
          difference.details,
          difference.unit
        );
        details.append(summary, value);
        comparisonCell.appendChild(details);
      }
      row.append(
        nameCell,
        importanceCell,
        authoritativeCell,
        currentCell,
        printedCell,
        qualityCell,
        comparisonCell
      );
      table.appendChild(row);
    }
    panel.appendChild(table);
    container.appendChild(panel);
  }
}

/**
 * Return an authoritative-source pill for a comparison field, or null.
 *
 * The pill names the field's authoritative source (SAP/LABEL/QUALITY). Its tooltip
 * carries the source comment and, when the value was taken from the other
 * source because the authoritative one was empty, a fallback note.
 *
 * @param {{authoritative_source?:string, resolved_source?:string, source_comment?:string}} field
 * @returns {HTMLElement|null}
 */
function _authorityPill(field) {
  const source = String(field.authoritative_source || "").toUpperCase();
  if (!source) return null;
  const pill = _pill(source);
  const notes = [];
  if (field.source_comment) notes.push(field.source_comment);
  const resolved = String(field.resolved_source || "").toUpperCase();
  if (resolved && resolved !== source) {
    notes.push(`Value from ${SOURCE_LABELS[resolved] || resolved} (fallback)`);
  }
  if (notes.length) pill.title = notes.join(" — ");
  return pill;
}

/**
 * Return the field-specific NOT_APPLICABLE label, or undefined for other statuses.
 *
 * @param {string} status value_status or comparison_status.
 * @param {string} fieldId Field identifier (e.g. "F005").
 * @returns {string|undefined}
 */
function _notApplicableLabel(status, fieldId) {
  if (status !== "NOT_APPLICABLE") return undefined;
  return NOT_APPLICABLE_TEXT[String(fieldId || "").toUpperCase()]?.label;
}

/**
 * Return one field's authoritative value from comparison sections.
 *
 * @param {Array<{fields:Array}>} sections Comparison sections from the API.
 * @param {string} fieldId Field identifier to look up.
 * @returns {string|null} The value as text, or null when absent.
 */
function _authoritativeValue(sections, fieldId) {
  for (const section of sections || []) {
    for (const field of section.fields || []) {
      if (field.field_id === fieldId) {
        const value = field.authoritative?.value;
        return value === null || value === undefined || value === "" ? null : String(value);
      }
    }
  }
  return null;
}

/**
 * Return one value/status cell for an evidence view.
 *
 * @param {object} evidence One view's field evidence (value_status, value, ...).
 * @param {string|null} dppUuid The passport's own UUID, quoted for F005.
 * @returns {HTMLElement}
 */
function _evidenceCell(evidence = {}, dppUuid = null) {
  const cell = document.createElement("ui5-table-cell");
  cell.className = "evidence-table__evidence";
  const status = String(evidence.value_status || "").toUpperCase();
  const availableAt = evidence.available_at_variants || [];
  const variantOnly = status === "MISSING" && availableAt.length > 0;
  cell.appendChild(
    variantOnly
      ? _pill("VARIANT_ONLY")
      : _pill(evidence.value_status, _notApplicableLabel(status, evidence.field_id))
  );
  const value = document.createElement("div");
  value.className = "evidence-table__value";
  if (variantOnly) {
    // Short count + sizes in the cell; full variant identifiers on hover.
    value.textContent = formatVariantAvailabilitySummary(availableAt);
    value.title = formatVariantAvailability(availableAt);
    cell.appendChild(value);
    return cell;
  }
  if (status === "NOT_APPLICABLE") {
    // Nothing to record: explain why instead of showing an empty dash.
    const text = NOT_APPLICABLE_TEXT[String(evidence.field_id || "").toUpperCase()];
    value.textContent = text ? text.describe(dppUuid) : "Not applicable for this product";
    cell.appendChild(value);
    return cell;
  }
  value.textContent = formatFieldValue(
    evidence.value ?? evidence.candidate_value,
    evidence.details,
    evidence.unit
  );
  cell.appendChild(value);
  return cell;
}
