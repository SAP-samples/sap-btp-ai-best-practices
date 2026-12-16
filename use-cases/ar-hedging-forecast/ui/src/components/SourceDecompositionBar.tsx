import { fmtAmount } from "../utils/format";

export interface SourceSegment {
  key: string;
  label: string;
  amount_dc: number;
  share_pct: number;
  description?: string;
}

// High-contrast, colorblind-friendly alternating palette (cool / warm / teal / plum)
const COLORS: Record<string, string> = {
  open_invoices: "var(--app-link)",
  open_orders: "var(--app-critical)",
  sales_plan: "var(--app-source-3)",
  unlinked_cash: "var(--app-source-4)"
};

interface SourceDecompositionBarProps {
  components: SourceSegment[];
  currency: string;
  compact?: boolean;
}

export function SourceDecompositionBar({
  components,
  currency,
  compact = false
}: SourceDecompositionBarProps) {
  const total = components.reduce((acc, c) => acc + Math.max(0, c.amount_dc), 0) || 1;
  const visible = components.filter((c) => Math.max(0, (c.amount_dc / total) * 100) >= 0.2);

  return (
    <div>
      <div className="ribbon-track" role="img" aria-label="AI forecast source decomposition">
        {visible.map((c, idx) => {
          const pct = Math.max(0, (c.amount_dc / total) * 100);
          return (
            <div
              key={c.key}
              title={`${c.label}: ${fmtAmount(c.amount_dc, currency)} (${pct.toFixed(1)}%)`}
              style={{
                width: `${pct}%`,
                backgroundColor: COLORS[c.key] ?? "var(--app-text-muted)",
                height: "100%",
                borderRight: idx < visible.length - 1 ? "2px solid var(--app-surface)" : undefined
              }}
            />
          );
        })}
      </div>

      <div className="ribbon-legend">
        {components.map((c) => (
          <div
            key={c.key}
            className="ribbon-legend-item"
            style={{ borderLeft: `3px solid ${COLORS[c.key] ?? "var(--app-text-muted)"}` }}
          >
            <span className="dot" style={{ backgroundColor: COLORS[c.key] ?? "var(--app-text-muted)" }} />
            <div style={{ minWidth: 0 }}>
              <div style={{ fontWeight: 600, fontSize: "0.82rem" }}>{c.label}</div>
              <div style={{ fontSize: "0.84rem", fontWeight: 700, color: "var(--app-text)" }}>
                {fmtAmount(c.amount_dc, currency)}{" "}
                <span className="muted">({c.share_pct.toFixed(1)}%)</span>
              </div>
              {!compact && c.description && (
                <div className="muted" style={{ fontSize: "0.75rem", marginTop: "2px" }}>
                  {c.description}
                </div>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
