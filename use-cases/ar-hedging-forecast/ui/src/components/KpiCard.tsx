/**
 * KPI tile: an uppercase label, a large value and an optional subtitle line.
 *
 * Used in the KPI rows at the top of every page. Set `ai` when the value is produced by
 * the forecasting model (for example "AI Baseline"), so the label gets the AI marker
 * (components/AiLabel.tsx).
 */
import type { ReactNode } from "react";

import { AiLabel } from "./AiLabel";

interface KpiCardProps {
  /** Caption above the value. */
  label: string;
  /** Formatted main value. */
  value: string;
  /** Optional line(s) under the value. */
  subtitle?: ReactNode;
  /** Optional colour of the top border (a CSS colour or variable). */
  accent?: string;
  /** True when the value comes from the AI model: shows the AI icon before the label. */
  ai?: boolean;
  /** Optional element placed at the end of the label row, e.g. a data-source button. */
  labelAction?: ReactNode;
}

/**
 * Renders one KPI tile.
 *
 * @param props see KpiCardProps.
 * @returns the tile element.
 */
export function KpiCard({ label, value, subtitle, accent, ai, labelAction }: KpiCardProps) {
  return (
    <div
      className="kpi-card"
      style={accent ? { borderTop: `3px solid ${accent}` } : undefined}
    >
      <span className="kpi-label-row">
        <span className="kpi-label">{ai ? <AiLabel>{label}</AiLabel> : label}</span>
        {labelAction}
      </span>
      <span className="kpi-value">{value}</span>
      {subtitle && <div className="kpi-sub">{subtitle}</div>}
    </div>
  );
}
