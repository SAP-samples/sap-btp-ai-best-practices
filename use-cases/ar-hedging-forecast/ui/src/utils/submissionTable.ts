/**
 * Pure helpers for the submission lines table of the BP and Hedge Manager views (ui/src/components/SubmissionLinesTable.tsx).
 *
 * The table uses a compact column layout so that all columns fit on one screen
 * (docs/bp-submission-table-layout.md). These helpers build the short texts of
 * that layout; they have no React or UI5 dependency so `node --test` can run them.
 */

/** Fields of a submission line that describe its scope (AR/AP, business group, third party or ICA). */
export interface LineScope {
  ar_ap: string;
  bg: string;
  ica_third: string;
}

/**
 * One-cell label of the three scope columns of the old layout.
 *
 * @param line submission line (only `ar_ap`, `bg` and `ica_third` are read).
 * @returns e.g. "AR · 1000 · Third"; empty parts are left out.
 */
export function scopeLabel(line: LineScope): string {
  return [line.ar_ap, line.bg, line.ica_third]
    .map((part) => (part ?? "").trim())
    .filter((part) => part.length > 0)
    .join(" · ");
}

/**
 * Tooltip of a status icon (cash forecast or invoice postings).
 *
 * The compact layout shows the status as an icon only, so the tooltip carries the
 * status text and, for an edited value, the BP's reason.
 *
 * @param isEdited       true when the BP changed the AI value.
 * @param reason         the BP's mandatory reason (null or empty when there is none).
 * @param prefilledLabel text of an unchanged value: "AI-Prefilled" (BP view, default) or
 *                       "AI Accepted" (Hedge Manager view of a submitted forecast).
 * @returns the prefilled label, "Edited by BP" or "Edited by BP: <reason>".
 */
export function lineStatusTooltip(
  isEdited: boolean,
  reason: string | null | undefined,
  prefilledLabel = "AI-Prefilled"
): string {
  if (!isEdited) return prefilledLabel;
  const text = (reason ?? "").trim();
  return text ? `Edited by BP: ${text}` : "Edited by BP";
}
