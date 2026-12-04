/**
 * Pure helpers for the quality-report review card.
 *
 * The review card lets a reviewer correct the detected report number and
 * material codes. Those corrections only reach the server through the draft
 * PATCH ("Re-resolve"); "Confirm & commit" sends no body and commits whatever
 * draft is stored. `pendingDraftCorrection` detects typed-but-unsaved edits so
 * the page can save them and stop for review instead of silently dropping them.
 */

/**
 * Split the material-codes input into tokens, exactly as sent to the PATCH.
 * @param {string} text - raw input value, comma-separated
 * @returns {string[]} trimmed, non-empty tokens in input order
 */
export function parseMaterialIds(text) {
  return String(text ?? "")
    .split(",")
    .map((token) => token.trim())
    .filter(Boolean);
}

/**
 * Normalise material codes for comparison only: the backend splits on commas
 * and whitespace, and order does not change product resolution.
 * @param {string[]} ids
 * @returns {string} canonical key
 */
function materialKey(ids) {
  return ids
    .flatMap((id) => String(id).split(/[\s,]+/))
    .filter(Boolean)
    .sort()
    .join(",");
}

/**
 * Return the PATCH payload for edits not yet saved to the draft, or null.
 *
 * A blank report number is not an edit: the backend keeps the stored number
 * when it receives an empty one, so it cannot be "cleared" from the UI.
 *
 * @param {{report_number?: string|null, material_ids?: string[]}|null} draft - last draft from the server
 * @param {string} reportValue - current report-number input value
 * @param {string} materialValue - current material-codes input value
 * @returns {{report_number: string|null, material_ids: string[]}|null}
 */
export function pendingDraftCorrection(draft, reportValue, materialValue) {
  const reportNumber = String(reportValue ?? "").trim();
  const materialIds = parseMaterialIds(materialValue);
  const reportChanged =
    reportNumber !== "" && reportNumber !== String(draft?.report_number ?? "").trim();
  const materialsChanged =
    materialKey(materialIds) !== materialKey(draft?.material_ids ?? []);
  if (!reportChanged && !materialsChanged) return null;
  return { report_number: reportNumber || null, material_ids: materialIds };
}
