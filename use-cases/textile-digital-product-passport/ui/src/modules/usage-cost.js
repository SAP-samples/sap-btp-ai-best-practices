/** Convert persisted token categories into estimated EUR cost. */

export const TOKEN_COST_RATES_EUR_PER_MILLION = Object.freeze({
  input_tokens: 0.38,
  cache_read_input_tokens: 0.043,
  cache_write_input_tokens: 0.54,
  output_tokens: 1.68
});

const TOKENS_PER_MILLION = 1_000_000;

/**
 * Convert one token category into EUR without using aggregate token totals.
 *
 * @param {number|string|null|undefined} tokens Persisted category token count.
 * @param {keyof TOKEN_COST_RATES_EUR_PER_MILLION} category Token field name.
 * @returns {number} Estimated EUR cost.
 */
export function tokenCostEur(tokens, category) {
  const rate = TOKEN_COST_RATES_EUR_PER_MILLION[category];
  if (rate === undefined) throw new RangeError(`Unsupported token category: ${category}`);
  return (Number(tokens) || 0) * rate / TOKENS_PER_MILLION;
}

/**
 * Sum the four billable token categories in one usage aggregation row.
 *
 * @param {object|null|undefined} row HANA-backed usage aggregation row.
 * @returns {number} Estimated total EUR cost.
 */
export function usageCostEur(row) {
  return Object.keys(TOKEN_COST_RATES_EUR_PER_MILLION).reduce(
    (total, category) => total + tokenCostEur(row?.[category], category),
    0
  );
}

/**
 * Estimate annual quality-report cost from observed extraction calls.
 *
 * Quality extraction currently emits one usage event per processed report.
 * Return null when the selected period has no extraction event rather than
 * manufacturing a zero-cost forecast.
 *
 * @param {Array<object>} groups Usage rows grouped by operation.
 * @param {number} reportVolume Planning volume, defaulting to 2,000 reports.
 * @returns {number|null} Estimated EUR cost or null without evidence.
 */
export function annualQualityReportCost(groups, reportVolume = 2000) {
  const extraction = (groups || []).find(
    (group) => group.group === "quality_report_extraction"
  );
  const events = Number(extraction?.event_count || 0);
  return events > 0 ? usageCostEur(extraction) / events * reportVolume : null;
}

/**
 * Format an estimated EUR value rounded to the cent.
 *
 * @param {number|null|undefined} value Estimated EUR value.
 * @returns {string} Localized EUR string or an em dash.
 */
export function formatEstimatedEur(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  return new Intl.NumberFormat(undefined, {
    style: "currency",
    currency: "EUR",
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  }).format(Number(value));
}
