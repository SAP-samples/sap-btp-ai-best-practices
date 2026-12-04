/** Build rolling UTC date parameters for the token-usage endpoints. */

import dayjs from "dayjs";

const ROLLING_UNITS = new Set(["day", "week", "month", "year"]);

/**
 * Return an all-time filter or an exact rolling UTC range.
 *
 * @param {number|string} amount Positive whole-number lookback amount.
 * @param {"all"|"day"|"week"|"month"|"year"} unit Rolling time unit.
 * @param {string|Date|import("dayjs").Dayjs} now End instant, injectable for tests.
 * @returns {{from?:string, to?:string}} ISO-8601 query parameters.
 */
export function buildUsageDateRange(amount, unit, now = dayjs()) {
  if (unit === "all") return {};
  if (!ROLLING_UNITS.has(unit)) throw new RangeError(`Unsupported usage range: ${unit}`);

  const count = Number(amount);
  if (!Number.isInteger(count) || count < 1) {
    throw new RangeError("Usage range amount must be a positive integer");
  }

  const end = dayjs(now);
  if (!end.isValid()) throw new RangeError("Usage range end must be a valid date");
  return {
    from: end.subtract(count, unit).toISOString(),
    to: end.toISOString()
  };
}
