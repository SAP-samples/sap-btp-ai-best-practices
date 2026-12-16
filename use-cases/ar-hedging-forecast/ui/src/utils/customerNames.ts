/**
 * Customer names next to customer account numbers in free text.
 *
 * The AI guidance is written by a language model that only ever sees customer account numbers (KUNNR):
 * customer names are never sent to it. The screen adds the names afterwards, from the `account_names` map of
 * the drilldown payload (ARCF_DP_CUSTOMER_MASTER, from SAP KNA1.NAME1). Cards already stored in HANA
 * therefore show names without being generated again.
 */

/** 6 to 10 digit numbers, not part of a longer number or word (decimals such as 1.17 never reach 6 digits). */
const ACCOUNT_PATTERN = /(?<![\w.])(\d{6,10})(?![\w])/g;

/**
 * Add the customer name after every known account number of a text.
 *
 * Example: "accounts 0100000001 (CHF 1.17M open)" with {"0100000001": "Example AG"} becomes
 * "accounts 0100000001 (Example AG) (CHF 1.17M open)".
 *
 * A number is matched with leading zeros added up to 10 digits, so "100000001" also finds "0100000001".
 * Numbers that are not in the map, and numbers already followed by their name, are left as they are.
 *
 * @param text  text written by the agent (may be empty).
 * @param names map account number (10 digits) -> customer name.
 * @returns the text with names added.
 */
export function withCustomerNames(text: string, names: Record<string, string> | null | undefined): string {
  if (!text || !names || Object.keys(names).length === 0) return text;
  return text.replace(ACCOUNT_PATTERN, (match: string, digits: string, offset: number, whole: string) => {
    const name = names[digits.padStart(10, "0")];
    if (!name) return match;
    const after = whole.slice(offset + match.length, offset + match.length + name.length + 3);
    if (after.includes(name)) return match; // already named
    return `${match} (${name})`;
  });
}
