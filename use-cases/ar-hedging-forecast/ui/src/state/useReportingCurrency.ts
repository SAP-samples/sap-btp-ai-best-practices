/**
 * Reporting currency of the signed-in session (REPORTING_CURRENCY of the API, sent by `/api/me`).
 *
 * Kept apart from utils/reportingCurrency.ts so that the conversion helpers stay free of React and can be
 * tested with `node --test`.
 */

import { DEFAULT_REPORTING_CURRENCY } from "../utils/reportingCurrency";
import { useUserSession } from "./UserSessionContext";

/**
 * Reporting currency of the signed-in session.
 *
 * @returns 3-letter currency code from `/api/me` (`reporting_currency`), or "EUR" while it loads.
 */
export function useReportingCurrency(): string {
  const { user } = useUserSession();
  return user?.reporting_currency || DEFAULT_REPORTING_CURRENCY;
}
