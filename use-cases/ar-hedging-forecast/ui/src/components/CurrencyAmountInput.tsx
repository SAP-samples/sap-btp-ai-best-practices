/**
 * Amount box in currency format, used by the BP edit dialogs (punctual forecast, expected invoice postings).
 *
 * The value that matters is always the document-currency amount (`valueDc`): it is what the API stores.
 * The box can show and accept the amount in the reporting currency instead (`inReporting` + `rate`):
 * the typed amount is then divided by the rate before it is passed up. Only typing changes the value, so
 * switching the currency back and forth never changes the stored amount by rounding.
 *
 * While the user types, the text is kept as typed; when the box loses focus (or Enter is pressed) the text
 * is shown again with thousands separators ("4025295" -> "4,025,295").
 */

import { Input } from "@ui5/webcomponents-react";
import { useState } from "react";

import { CCY_SYMBOL, formatAmountInput, parseAmountInput } from "../utils/format";

interface CurrencyAmountInputProps {
  /** Amount in document currency, or null when empty. */
  valueDc: number | null;
  /** Called with the new document-currency amount (null = empty or not a number). */
  onChangeDc: (value: number | null) => void;
  /** Currency the box shows (document or reporting currency). */
  displayCurrency: string;
  /** True: the box shows and accepts reporting-currency amounts. */
  inReporting: boolean;
  /** Units of reporting currency per unit of document currency; required when inReporting is true. */
  rate: number | null;
  /** Accessible name of the box. */
  accessibleName?: string;
}

/**
 * Currency-formatted amount input with a currency prefix and an error state for text that is not a
 * non-negative number.
 */
export function CurrencyAmountInput({
  valueDc,
  onChangeDc,
  displayCurrency,
  inReporting,
  rate,
  accessibleName
}: CurrencyAmountInputProps) {
  // Text as typed while the user edits; null = show the formatted value.
  const [draft, setDraft] = useState<string | null>(null);
  const useRate = inReporting && rate !== null && rate > 0;
  const shown = valueDc === null ? null : useRate ? valueDc * (rate as number) : valueDc;
  const text = draft ?? formatAmountInput(shown);
  const parsed = parseAmountInput(text);
  const invalid = (text.trim() !== "" && parsed === null) || (parsed !== null && parsed < 0);
  const symbol = (CCY_SYMBOL[displayCurrency] ?? `${displayCurrency} `).trim();

  return (
    <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", marginTop: "0.25rem" }}>
      <span style={{ fontWeight: 600, color: "var(--app-text-muted)", minWidth: "1.5rem" }}>{symbol}</span>
      <Input
        value={text}
        accessibleName={accessibleName}
        valueState={invalid ? "Negative" : "None"}
        valueStateMessage={invalid ? <div>Enter an amount of 0 or more.</div> : undefined}
        onInput={(e) => {
          const typed = e.target.value;
          setDraft(typed);
          const amount = parseAmountInput(typed);
          onChangeDc(amount === null ? null : useRate ? amount / (rate as number) : amount);
        }}
        // Enter or focus out: show the formatted value again, unless the text is not a number.
        onChange={(e) => {
          if (parseAmountInput(e.target.value) !== null || e.target.value.trim() === "") setDraft(null);
        }}
        style={{ width: "100%", textAlign: "right" }}
      />
    </div>
  );
}
