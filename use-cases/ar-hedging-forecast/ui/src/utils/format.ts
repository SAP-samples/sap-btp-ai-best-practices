/** Currency, percentage, date, and UI5 status formatting helpers. */

import type { AccuracyMetrics, AppRole } from "../types/workbench";

export const ROLE_LABELS: Record<AppRole, string> = {
  business_partner: "Business Partner",
  hedge_manager: "Hedge Manager",
  auditor: "Auditor"
};

export const CCY_SYMBOL: Record<string, string> = {
  EUR: "€",
  USD: "$",
  GBP: "£",
  CHF: "CHF ",
  DKK: "DKK ",
  NOK: "NOK ",
  SEK: "SEK "
};

export function fmtAmount(value: number | null | undefined, currency = "EUR"): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  const sym = CCY_SYMBOL[currency] ?? `${currency} `;
  const abs = Math.abs(value);
  const sign = value < 0 ? "-" : "";
  return `${sign}${sym}${Math.round(abs).toLocaleString("en-GB")}`;
}

/** True when a value cannot be formatted as a number. */
function isMissing(v: number | null | undefined): v is null | undefined {
  return v === null || v === undefined || Number.isNaN(v);
}

/**
 * Full number without currency symbol, rounded, with thousands separators
 * (e.g. 2407814.3 -> "2,407,814").
 */
function plainNumber(v: number): string {
  return `${v < 0 ? "-" : ""}${Math.round(Math.abs(v)).toLocaleString("en-GB")}`;
}

/**
 * Abbreviated number without currency symbol, same thresholds as fmtCompact
 * (e.g. 2407814 -> "2.41M", 77566 -> "78K").
 */
function plainCompactNumber(v: number): string {
  const sign = v < 0 ? "-" : "";
  const abs = Math.abs(v);
  if (abs >= 1_000_000) return `${sign}${(abs / 1_000_000).toFixed(2)}M`;
  if (abs >= 1_000) return `${sign}${(abs / 1_000).toFixed(0)}K`;
  return `${sign}${Math.round(abs).toLocaleString("en-GB")}`;
}

/**
 * Shared range builder: puts the currency symbol once in front of the range
 * and formats each bound with the given number formatter. A missing bound is
 * shown as "—"; when both bounds are missing the whole result is "—".
 */
function buildRange(
  low: number | null | undefined,
  high: number | null | undefined,
  currency: string,
  num: (v: number) => string
): string {
  if (isMissing(low) && isMissing(high)) return "—";
  const sym = CCY_SYMBOL[currency] ?? `${currency} `;
  const part = (v: number | null | undefined) => (isMissing(v) ? "—" : num(v));
  return `${sym}${part(low)} – ${part(high)}`;
}

/**
 * Format a low–high amount range with the currency symbol shown only once,
 * in front of the range (e.g. "CHF 2,407,814 – 3,831,979").
 *
 * @param low      Lower bound of the range (e.g. P10), may be null/undefined.
 * @param high     Upper bound of the range (e.g. P90), may be null/undefined.
 * @param currency ISO currency code used to look up the symbol (default "EUR").
 * @returns The formatted range, or "—" when both bounds are missing.
 */
export function fmtRange(
  low: number | null | undefined,
  high: number | null | undefined,
  currency = "EUR"
): string {
  return buildRange(low, high, currency, plainNumber);
}

/**
 * Abbreviated version of fmtRange, using the same M/K thresholds as
 * fmtCompact (e.g. "CHF 2.41M – 3.83M").
 *
 * @param low      Lower bound of the range (e.g. P10), may be null/undefined.
 * @param high     Upper bound of the range (e.g. P90), may be null/undefined.
 * @param currency ISO currency code used to look up the symbol (default "EUR").
 * @returns The formatted range, or "—" when both bounds are missing.
 */
export function fmtCompactRange(
  low: number | null | undefined,
  high: number | null | undefined,
  currency = "EUR"
): string {
  return buildRange(low, high, currency, plainCompactNumber);
}

export function fmtCompact(value: number | null | undefined, currency = "EUR"): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  const sym = CCY_SYMBOL[currency] ?? `${currency} `;
  const sign = value < 0 ? "-" : "";
  const abs = Math.abs(value);
  if (abs >= 1_000_000) return `${sign}${sym}${(abs / 1_000_000).toFixed(2)}M`;
  if (abs >= 1_000) return `${sign}${sym}${(abs / 1_000).toFixed(0)}K`;
  return `${sign}${sym}${Math.round(abs).toLocaleString("en-GB")}`;
}

export function fmtSignedAmount(value: number | null | undefined, currency = "EUR"): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  if (Math.abs(value) < 0.5) return fmtAmount(0, currency);
  const prefix = value > 0 ? "+" : "";
  return `${prefix}${fmtAmount(value, currency)}`;
}

/** Red of a delta below the AI value (BP lower than AI); same shade as out-of-band deltas. */
export const NEGATIVE_DELTA_COLOR = "var(--app-negative)";

/**
 * Colour of a delta vs AI: red when the delta is below zero as shown on screen, so every negative delta in
 * the app has the same red (e.g. -21141 -> "var(--app-negative)"; -0.3 -> undefined, since it prints as 0).
 *
 * @param value  delta (amount or percent); null/undefined/NaN -> undefined.
 * @param minAbs smallest absolute value that still prints as non-zero: 0.5 for amounts (fmtSignedAmount
 *               prints "0" below it), 0.05 for percents (fmtPct shows one decimal).
 * @returns NEGATIVE_DELTA_COLOR when negative, else undefined (the element keeps its default colour).
 */
export function negativeDeltaColor(value: number | null | undefined, minAbs = 0.5): string | undefined {
  if (value === null || value === undefined || Number.isNaN(value)) return undefined;
  return value <= -minAbs ? NEGATIVE_DELTA_COLOR : undefined;
}

/**
 * Amount for an input box: thousands separators, up to 2 decimals, no currency symbol
 * (e.g. 4025295 -> "4,025,295"; 1234.5 -> "1,234.5"; -10 -> "-10").
 *
 * @param value amount (null/undefined/NaN -> "").
 * @returns text that parseAmountInput reads back to the same number (to 2 decimals).
 */
export function formatAmountInput(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "";
  return value.toLocaleString("en-GB", { minimumFractionDigits: 0, maximumFractionDigits: 2 });
}

/**
 * Read an amount typed by the user: accepts thousands separators (","), spaces, a currency code or symbol
 * and a leading minus (e.g. "CHF 4,025,295.50" -> 4025295.5).
 *
 * @param text typed text.
 * @returns the number, or null when the text is empty or not a number.
 */
export function parseAmountInput(text: string | null | undefined): number | null {
  if (text === null || text === undefined) return null;
  const cleaned = text.replace(/[^0-9.\-]/g, "");
  if (cleaned === "" || cleaned === "-" || cleaned === ".") return null;
  const value = Number(cleaned);
  return Number.isFinite(value) ? value : null;
}

export function fmtPct(value: number | null | undefined, signed = false): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  const prefix = signed && value > 0 ? "+" : "";
  return `${prefix}${value.toFixed(1)}%`;
}

/**
 * Subtitle with the netted errors of two forecasts and the months they cover.
 *
 * Two errors exist for a total over several currencies. By currency: every currency counts its own error,
 * which is what a hedge per currency sees (the large number on screen). Netted: the currencies of a month are
 * added up first, so a currency that is too high hides one that is too low (shown below). The AI and the other
 * forecast are measured on the same months.
 *
 * @param ai    errors of the AI forecast.
 * @param other errors of the other forecast (legacy baseline or BP).
 * @param name  name of the other forecast.
 * @returns text such as "Netted over currencies: AI 9.6% · Legacy 28.1% (6 months)".
 */
export function nettedErrorsText(ai: AccuracyMetrics, other: AccuracyMetrics, name: string): string {
  if (ai.matched_months === 0) {
    return `Netted over currencies: ${fmtPct(ai.wape_pct)} (${ai.n_months} closed months; no ${name} values)`;
  }
  return `Netted over currencies: AI ${fmtPct(ai.wape_pct)} · ${name} ${fmtPct(other.wape_pct)} (${ai.matched_months} months with both)`;
}

export function fmtMonth(ym: string | null | undefined): string {
  if (!ym || ym.length < 7) return ym ?? "—";
  const [y, m] = ym.split("-");
  const names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const idx = Number(m) - 1;
  return idx >= 0 && idx < 12 ? `${names[idx]} ${y}` : ym;
}

export function fmtTimestamp(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit"
  });
}

export function confidenceState(tier: string): "Positive" | "Critical" | "Negative" | "None" {
  if (tier === "High") return "Positive";
  if (tier === "Medium") return "Critical";
  if (tier === "Low") return "Negative";
  return "None";
}

export function statusState(status: string): "Positive" | "Critical" | "Negative" | "Information" | "None" {
  switch (status) {
    case "APPROVED":
    case "EXPORTED":
    case "ACKNOWLEDGED":
    case "AI_CLOSER":
      return "Positive";
    case "SUBMITTED":
    case "CLOSED_HISTORICAL":
    case "CLOSED_NOT_SUBMITTED":
      return "Information";
    case "DRAFT":
    case "PENDING_ACTUAL":
      return "Critical";
    case "CHANGES_REQUESTED":
    case "HIGH":
    case "FAILED":
      return "Negative";
    default:
      return "None";
  }
}

export function statusLabel(status: string): string {
  const map: Record<string, string> = {
    DRAFT: "Draft (Open)",
    SUBMITTED: "Submitted for Review",
    CHANGES_REQUESTED: "Changes Requested",
    APPROVED: "Approved",
    EXPORTED: "Exported to Treasury",
    ACKNOWLEDGED: "Acknowledged",
    CLOSED_HISTORICAL: "Closed (Historical)",
    CLOSED_NOT_SUBMITTED: "Closed (Not Submitted)",
    AI_CLOSER: "AI Closer",
    BP_CLOSER: "BP Closer",
    TIE: "Tie",
    PENDING_ACTUAL: "Awaiting Actuals"
  };
  return map[status] ?? status;
}

export function accuracyDotColor(band: string): string {
  if (band === "good") return "var(--app-positive)";
  if (band === "watch") return "var(--app-critical)";
  if (band === "poor") return "var(--app-negative)";
  return "var(--app-text-muted)";
}
