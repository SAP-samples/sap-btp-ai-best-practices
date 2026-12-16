/**
 * Ordering of the Hedge Manager cash-risk alerts (HM Monitoring alerts table).
 *
 * Alerts are shown most severe first; within the same severity, the largest EUR
 * exposure comes first, so the alert with the most money at stake is on top. Ties keep
 * the order the API sent (stable sort).
 */
import type { RiskAlert } from "../types/workbench";

/** Rank of each severity: lower = shown first. Unknown severities go last. */
const SEVERITY_RANK: Record<string, number> = { HIGH: 0, MEDIUM: 1, LOW: 2 };

/**
 * Sort alerts by severity (HIGH, MEDIUM, LOW), then by EUR exposure (largest first).
 *
 * @param alerts alerts as returned by the monitoring API (not modified).
 * @returns a new, sorted array.
 */
export function sortAlerts(alerts: RiskAlert[]): RiskAlert[] {
  return alerts
    .map((alert, index) => ({ alert, index }))
    .sort((a, b) => {
      const rank = (SEVERITY_RANK[a.alert.severity] ?? 9) - (SEVERITY_RANK[b.alert.severity] ?? 9);
      if (rank !== 0) return rank;
      const exposure = (b.alert.exposure_eur ?? 0) - (a.alert.exposure_eur ?? 0);
      return exposure !== 0 ? exposure : a.index - b.index;
    })
    .map(({ alert }) => alert);
}

/** Display name of the portfolio-level alert codes the API uses instead of an ISO currency. */
const PORTFOLIO_SCOPES: Record<string, string> = {
  ALL: "All currencies",
  ALL_FX: "All hedged currencies",
  ALL_INCL_EUR: "All currencies incl. EUR"
};

/**
 * Scope shown under an alert title: the currency, or a readable name for portfolio-level
 * alerts ("ALL_FX" -> "All hedged currencies").
 *
 * @param currency the alert's currency field.
 * @returns the display text.
 */
export function alertScopeLabel(currency: string): string {
  return PORTFOLIO_SCOPES[currency] ?? currency;
}

/**
 * True when the alert is about one real currency (an ISO code such as "CHF"), so its
 * exposure can also be shown in that currency.
 *
 * @param currency the alert's currency field.
 * @returns false for portfolio codes and for EUR (the EUR value is already shown).
 */
export function hasDocumentCurrencyExposure(currency: string): boolean {
  return /^[A-Z]{3}$/.test(currency) && currency !== "EUR" && !(currency in PORTFOLIO_SCOPES);
}

/**
 * UI5 value state of an alert severity: HIGH red, MEDIUM orange, LOW neutral blue.
 *
 * @param severity alert severity.
 * @returns the ObjectStatus state.
 */
export function severityState(severity: string): "Negative" | "Critical" | "Information" | "None" {
  if (severity === "HIGH") return "Negative";
  if (severity === "MEDIUM") return "Critical";
  if (severity === "LOW") return "Information";
  return "None";
}
