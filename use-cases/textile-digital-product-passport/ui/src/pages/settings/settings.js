/* Field settings: edit each DPP field's authoritative source, criticality and
 * empty-value meaning.
 *
 * Loads the per-field policy from GET /settings/field-authority (which carries
 * source, criticality level, empty_not_applicable flag, comment, name), renders
 * one row per field with a 3-state criticality dropdown, an "Empty value"
 * dropdown (gap vs not applicable) and a source dropdown, and persists only
 * changed rows via PUT /settings/field-authority, /settings/field-criticality
 * and /settings/field-not-applicable.
 * Framework-free DOM built into the injected HTML, matching the other pages.
 */
import "@ui5/webcomponents/dist/Title.js";
import "@ui5/webcomponents/dist/Text.js";
import "@ui5/webcomponents/dist/Panel.js";
import "@ui5/webcomponents/dist/Button.js";
import "@ui5/webcomponents/dist/Input.js";
import "@ui5/webcomponents/dist/BusyIndicator.js";
import "@ui5/webcomponents/dist/Table.js";
import "@ui5/webcomponents/dist/TableHeaderRow.js";
import "@ui5/webcomponents/dist/TableHeaderCell.js";
import "@ui5/webcomponents/dist/TableRow.js";
import "@ui5/webcomponents/dist/TableCell.js";
import "@ui5/webcomponents/dist/Select.js";
import "@ui5/webcomponents/dist/Option.js";

import {
  getFieldAuthority,
  putFieldAuthority,
  putFieldCriticality,
  putFieldNotApplicable
} from "../../services/api.js";

// Human labels for the three criticality levels.
const CRITICALITY_LABELS = {
  NONE: "Non-critical",
  MODEL: "Critical (model)",
  VARIANT: "Critical (variant)"
};

let allEntries = [];
let sources = ["SAP", "LABEL", "QUALITY"];
// Display labels for authoritative-source tokens returned by the API.
const SOURCE_LABELS = { SAP: "S/4 (SAP)", LABEL: "Label supplier", QUALITY: "Quality Report" };
let levels = ["NONE", "MODEL", "VARIANT"];

// "Empty value" dropdown: select values are strings, mapped to the API boolean.
const EMPTY_OPTIONS = ["GAP", "NOT_APPLICABLE"];
const EMPTY_LABELS = { GAP: "Gap (missing)", NOT_APPLICABLE: "Not applicable" };
// field_id -> original persisted value, and field_id -> pending edit (only when changed).
let originalSources = {};
let originalCriticality = {};
let pendingSources = {};
let pendingCriticality = {};
let originalEmpty = {};
let pendingEmpty = {};

/** Load the policy and wire the filter/save controls. */
export default async function initSettingsPage() {
  allEntries = [];
  pendingSources = {};
  pendingCriticality = {};
  pendingEmpty = {};

  const filter = document.getElementById("authority-filter");
  filter?.addEventListener("input", () => renderRows(filter.value));

  const saveBtn = document.getElementById("authority-save-btn");
  saveBtn?.addEventListener("click", onSave);

  await loadPolicy();
}

/** Fetch the per-field policy and render the table. */
async function loadPolicy() {
  const busy = document.getElementById("authority-busy");
  if (busy) busy.active = true;
  try {
    const data = await getFieldAuthority();
    allEntries = data.fields || [];
    sources = data.sources && data.sources.length ? data.sources : sources;
    levels = data.criticality_levels && data.criticality_levels.length
      ? data.criticality_levels
      : levels;
    originalSources = {};
    originalCriticality = {};
    pendingSources = {};
    pendingCriticality = {};
    originalEmpty = {};
    pendingEmpty = {};
    for (const entry of allEntries) {
      originalSources[entry.field_id] = entry.source;
      originalCriticality[entry.field_id] = entry.criticality || "NONE";
      originalEmpty[entry.field_id] = entry.empty_not_applicable ? "NOT_APPLICABLE" : "GAP";
    }
    const filter = document.getElementById("authority-filter");
    renderRows(filter ? filter.value : "");
    updateSaveButton();
  } catch (error) {
    console.error("Failed to load field policy:", error);
    setStatus("Could not load field settings.");
  } finally {
    if (busy) busy.active = false;
  }
}

/** Render one table row per field, filtered by the search term. */
function renderRows(term) {
  const table = document.getElementById("authority-table");
  if (!table) return;
  // Keep the header row; drop existing data rows.
  table.querySelectorAll("ui5-table-row").forEach((row) => row.remove());

  const needle = String(term || "").trim().toLowerCase();
  const entries = needle
    ? allEntries.filter(
        (entry) =>
          entry.field_id.toLowerCase().includes(needle) ||
          String(entry.name || "").toLowerCase().includes(needle)
      )
    : allEntries;

  for (const entry of entries) {
    table.appendChild(buildRow(entry));
  }
}

/** Build one editable table row for a field. */
function buildRow(entry) {
  const row = document.createElement("ui5-table-row");

  const idCell = document.createElement("ui5-table-cell");
  idCell.textContent = entry.field_id;

  const nameCell = document.createElement("ui5-table-cell");
  nameCell.textContent = entry.name || "";

  const importanceCell = document.createElement("ui5-table-cell");
  importanceCell.appendChild(
    _select(
      levels,
      pendingCriticality[entry.field_id] || entry.criticality || "NONE",
      (level) => CRITICALITY_LABELS[level] || level,
      (value) => onEdit(pendingCriticality, originalCriticality, entry.field_id, value)
    )
  );

  const emptyCell = document.createElement("ui5-table-cell");
  emptyCell.appendChild(
    _select(
      EMPTY_OPTIONS,
      pendingEmpty[entry.field_id] || originalEmpty[entry.field_id],
      (option) => EMPTY_LABELS[option],
      (value) => onEdit(pendingEmpty, originalEmpty, entry.field_id, value)
    )
  );

  const sourceCell = document.createElement("ui5-table-cell");
  sourceCell.appendChild(
    _select(
      sources,
      pendingSources[entry.field_id] || entry.source,
      (source) => SOURCE_LABELS[source] || source,
      (value) => onEdit(pendingSources, originalSources, entry.field_id, value)
    )
  );

  const commentCell = document.createElement("ui5-table-cell");
  commentCell.textContent = entry.comment || "";

  row.append(idCell, nameCell, importanceCell, emptyCell, sourceCell, commentCell);
  return row;
}

/** Build a ui5-select bound to a change handler. */
function _select(options, selected, labelFor, onChange) {
  const select = document.createElement("ui5-select");
  for (const option of options) {
    const el = document.createElement("ui5-option");
    el.value = option;
    el.textContent = labelFor(option);
    if (option === selected) el.setAttribute("selected", "");
    select.appendChild(el);
  }
  select.addEventListener("change", (event) => {
    onChange(event.detail?.selectedOption?.value);
  });
  return select;
}

/** Record or clear a pending edit against its original value. */
function onEdit(pending, original, fieldId, value) {
  if (value === undefined || value === original[fieldId]) {
    delete pending[fieldId];
  } else {
    pending[fieldId] = value;
  }
  updateSaveButton();
}

/** Enable/label the save button from the combined pending-edit count. */
function updateSaveButton() {
  const saveBtn = document.getElementById("authority-save-btn");
  if (!saveBtn) return;
  const count =
    Object.keys(pendingSources).length +
    Object.keys(pendingCriticality).length +
    Object.keys(pendingEmpty).length;
  saveBtn.textContent = `Save changes (${count})`;
  saveBtn.disabled = count === 0;
}

/** Persist the pending source, criticality and empty-value edits, then reload. */
async function onSave() {
  const sourceEdits = { ...pendingSources };
  const criticalityEdits = { ...pendingCriticality };
  // Map the dropdown strings back to the API's boolean flag.
  const emptyEdits = Object.fromEntries(
    Object.entries(pendingEmpty).map(([fieldId, value]) => [fieldId, value === "NOT_APPLICABLE"])
  );
  const count =
    Object.keys(sourceEdits).length +
    Object.keys(criticalityEdits).length +
    Object.keys(emptyEdits).length;
  if (count === 0) return;
  const saveBtn = document.getElementById("authority-save-btn");
  if (saveBtn) saveBtn.loading = true;
  setStatus("Saving…");
  try {
    if (Object.keys(sourceEdits).length) await putFieldAuthority(sourceEdits);
    if (Object.keys(criticalityEdits).length)
      await putFieldCriticality(criticalityEdits);
    if (Object.keys(emptyEdits).length) await putFieldNotApplicable(emptyEdits);
    setStatus(`Saved ${count} change${count === 1 ? "" : "s"}.`);
    await loadPolicy();
  } catch (error) {
    console.error("Failed to save field settings:", error);
    setStatus("Save failed.");
  } finally {
    if (saveBtn) saveBtn.loading = false;
  }
}

/** Set the inline status text. */
function setStatus(text) {
  const status = document.getElementById("authority-status");
  if (status) status.textContent = text;
}
