/**
 * Switch that shows the amounts of a dialog or chart in the reporting currency (default EUR).
 *
 * Used by the edit dialogs of the BP submission page and by the Receipt Tracking card of the BP, HM and
 * Auditor monitoring pages. The parent keeps the on/off state and does the conversion
 * (utils/reportingCurrency.ts); this component only draws the control and its label.
 */

import { Label, Switch } from "@ui5/webcomponents-react";
import { useId } from "react";

interface ReportingCurrencySwitchProps {
  /** Reporting currency code shown in the label, e.g. "EUR". */
  currency: string;
  /** True when the amounts are shown in the reporting currency. */
  checked: boolean;
  /** Called with the new state when the user toggles the switch. */
  onChange: (checked: boolean) => void;
  /** Disables the switch, e.g. when no exchange rate exists for the line. */
  disabled?: boolean;
  /** Tooltip explaining the rate used, or why the switch is disabled. */
  tooltip?: string;
}

/**
 * Labelled UI5 switch "Show in EUR".
 *
 * @returns the switch with its label, laid out inline.
 */
export function ReportingCurrencySwitch({ currency, checked, onChange, disabled, tooltip }: ReportingCurrencySwitchProps) {
  const labelId = useId();
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }} title={tooltip}>
      {/* Clicking the label toggles the switch too (a larger target than the switch alone). */}
      <Label
        id={labelId}
        style={{ cursor: disabled ? "default" : "pointer" }}
        onClick={() => {
          if (!disabled) onChange(!checked);
        }}
      >
        Show in {currency}
      </Label>
      <Switch
        checked={checked}
        disabled={disabled}
        accessibleNameRef={labelId}
        tooltip={tooltip}
        onChange={(e) => onChange(Boolean((e.target as unknown as { checked: boolean }).checked))}
      />
    </span>
  );
}
