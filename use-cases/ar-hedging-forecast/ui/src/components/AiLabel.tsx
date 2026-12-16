/**
 * AI marker: the SAP "ai" icon in front of a label, so users can tell at a glance which
 * values were produced by the forecasting model or the AI agent.
 *
 * Rule for what gets the marker (docs/ui-presentation-refresh.md):
 * - marked: model outputs (AI forecast, P10-P90 range, P33, confidence tier, AI invoice
 *   postings, AI baseline totals, AI chart series) and AI-agent text;
 * - not marked: bank actuals, Business Partner values, the legacy baseline, deltas and
 *   accuracy measures such as WAPE (calculated from AI numbers, not produced by the AI).
 *
 * Two looks:
 * - "inline" (default): small icon followed by the label, for KPI labels, table headers,
 *   chart legends and field captions;
 * - "badge": a filled pill, for section badges such as the AI guidance card header.
 */
import type { ReactNode } from "react";
import { Icon } from "@ui5/webcomponents-react";

/** Same wording everywhere a disclaimer is shown next to AI content. */
export const AI_DISCLAIMER =
  "AI-generated content can be incorrect. Check it against what you know about your customers and business.";

interface AiLabelProps {
  /** Label text (or inline content) shown after the icon. */
  children: ReactNode;
  /** "inline" (default) or "badge". */
  variant?: "inline" | "badge";
  /** Extra class names for layout tweaks by the caller. */
  className?: string;
}

/**
 * Label with the AI icon in front.
 *
 * The icon is decorative (`mode="Decorative"`): screen readers read only the label text,
 * which already says "AI" where it matters.
 *
 * @param props see AiLabelProps.
 * @returns an inline span with the icon and the label.
 */
export function AiLabel({ children, variant = "inline", className }: AiLabelProps) {
  return (
    <span className={`ai-label ai-label--${variant}${className ? ` ${className}` : ""}`}>
      <Icon name="ai" mode="Decorative" className="ai-label-icon" />
      <span>{children}</span>
    </span>
  );
}

/**
 * One-line disclaimer shown under AI content (review page, AI guidance card).
 *
 * @returns a muted caption with the shared disclaimer text.
 */
export function AiDisclaimer() {
  return <p className="ai-disclaimer">{AI_DISCLAIMER}</p>;
}

/**
 * Recharts `<Legend formatter>` that adds the AI marker to AI series.
 *
 * A series counts as AI when its display name starts with "AI " (for example
 * "AI Forecast"); every other series name is returned unchanged.
 *
 * @param value series display name passed by Recharts.
 * @returns the marked label for AI series, the plain name otherwise.
 */
export function aiLegendFormatter(value: string): ReactNode {
  return /^AI\b/.test(value) ? <AiLabel>{value}</AiLabel> : value;
}
