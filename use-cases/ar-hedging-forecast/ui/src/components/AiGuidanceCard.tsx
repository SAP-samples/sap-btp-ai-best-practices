import {
  BusyIndicator,
  Button,
  MessageStrip,
  ObjectStatus,
  Title
} from "@ui5/webcomponents-react";

import type { AiGuidanceResponse, RecommendedAction } from "../types/workbench";
import { withCustomerNames } from "../utils/customerNames";
import { AiDisclaimer, AiLabel } from "./AiLabel";

interface AiGuidanceCardProps {
  currency: string;
  response: AiGuidanceResponse | null;
  loading: boolean;
  error: string | null;
  onRegenerate: () => void;
  onJumpToTab?: (tab: "horizons" | "sales_plan" | "top_accounts") => void;
  /**
   * Customer account (10 digits) -> customer name. The agent writes account numbers only; the card adds the
   * names on screen (utils/customerNames.ts), so names never reach the language model.
   */
  accountNames?: Record<string, string>;
}

const TOOL_LABELS: Record<string, string> = {
  get_currency_forecast_snapshot: "forecast snapshot & variance",
  analyze_currency_accuracy_history: "accuracy & 3m trend",
  analyze_payer_concentration: "payer concentration",
  inspect_bp_submission_and_overrides: "BP submission & overrides",
  get_active_risk_alerts: "active alerts",
  inspect_sales_plan_and_bank_evidence: "sales plan & bank evidence"
};

const TAB_LABELS: Record<string, string> = {
  horizons: "View Uncertainty Drivers",
  sales_plan: "View Sales Plan Context",
  top_accounts: "View Top Accounts"
};

function postureMeta(posture: "ACTION_REQUIRED" | "CAUTION" | "HEALTHY") {
  if (posture === "ACTION_REQUIRED") {
    return { label: "Action Required", state: "Negative" as const, cls: "posture-action" };
  }
  if (posture === "CAUTION") {
    return { label: "Monitor Closely", state: "Critical" as const, cls: "posture-caution" };
  }
  return { label: "On Track", state: "Positive" as const, cls: "posture-healthy" };
}

function sourceBadge(resp: AiGuidanceResponse): string {
  if (resp.from_store) {
    return resp.trigger_source === "EVENT_PRECOMPUTE"
      ? "Pre-computed in HANA"
      : "Stored in HANA";
  }
  if (resp.trigger_source === "MANUAL_REGENERATE") {
    return "Regenerated";
  }
  return "Generated live";
}

function priorityColor(priority: RecommendedAction["priority"]): string {
  if (priority === "high") return "var(--app-negative)";
  if (priority === "medium") return "var(--app-series-bp)";
  return "var(--app-brand)";
}

export function AiGuidanceCard({
  currency,
  response,
  loading,
  error,
  onRegenerate,
  onJumpToTab,
  accountNames
}: AiGuidanceCardProps) {
  /** Agent text with the customer names added after the account numbers it quotes. */
  const named = (text: string) => withCustomerNames(text, accountNames);
  if (loading && !response) {
    return (
      <div className="ai-guidance-card posture-loading" aria-busy="true">
        <div className="ai-guidance-header">
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <AiLabel variant="badge">AI Risk & Action Assistant</AiLabel>
            <Title level="H5">Investigating {currency}...</Title>
          </div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", padding: "0.4rem 0" }}>
          <BusyIndicator active size="S" />
          <span className="muted">
            Autonomous agent is verifying {currency} historical bias, recent 3-month trend, payer
            concentration, variance drivers, and Business Partner status...
          </span>
        </div>
      </div>
    );
  }

  if (error && !response) {
    return (
      <div className="ai-guidance-card posture-caution">
        <div className="ai-guidance-header">
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <AiLabel variant="badge">AI Risk & Action Assistant</AiLabel>
          </div>
          <Button design="Default" icon="refresh" onClick={onRegenerate}>
            Retry
          </Button>
        </div>
        <MessageStrip design="Critical" hideCloseButton>
          {error}
        </MessageStrip>
      </div>
    );
  }

  if (!response) return null;

  const { guidance } = response;
  const meta = postureMeta(guidance.posture);
  const verifiedChecks = response.tools_used
    .filter((t) => t !== "load_skill")
    .map((t) => TOOL_LABELS[t] ?? t);

  return (
    <div className={`ai-guidance-card ${meta.cls}`}>
      <div className="ai-guidance-header">
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
          <AiLabel variant="badge">AI Risk & Action Assistant</AiLabel>
          <ObjectStatus state={meta.state}>{meta.label}</ObjectStatus>
          {response.context.focus_alert_title && (
            <span className="ai-context-chip" title={response.context.focus_alert_title}>
              Focus: {response.context.focus_alert_title}
            </span>
          )}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "0.55rem", flexShrink: 0 }}>
          <span className="muted" style={{ fontSize: "0.75rem" }}>
            {sourceBadge(response)} · <code>{response.model}</code>
          </span>
          <Button
            design="Transparent"
            icon="refresh"
            disabled={loading}
            onClick={onRegenerate}
          >
            {loading ? "Refreshing..." : "Regenerate"}
          </Button>
        </div>
      </div>

      {error && (
        <MessageStrip design="Critical" hideCloseButton>
          {error}
        </MessageStrip>
      )}

      <div className="ai-headline">{named(guidance.headline)}</div>
      <div className="muted" style={{ fontSize: "0.82rem" }}>
        {named(guidance.trigger_explanation)}
      </div>

      <div className="ai-guidance-grid">
        <div className="ai-panel ai-panel-healthy">
          <div className="ai-panel-title healthy">What Looks Healthy</div>
          <ul className="ai-bullet-list">
            {guidance.whats_healthy.map((item, idx) => (
              <li key={`h-${idx}`}>{named(item)}</li>
            ))}
          </ul>
        </div>
        <div className="ai-panel ai-panel-risk">
          <div className="ai-panel-title risk">What Needs Attention</div>
          {guidance.whats_at_risk.length === 0 ? (
            <div className="muted">No material risk signals identified for this currency.</div>
          ) : (
            <ul className="ai-bullet-list">
              {guidance.whats_at_risk.map((item, idx) => (
                <li key={`r-${idx}`}>{named(item)}</li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <div className="ai-causes-box">
        <div className="ai-section-label">Confirmed Root Causes</div>
        <ul className="ai-bullet-list">
          {guidance.root_cause_diagnosis.map((cause, idx) => (
            <li key={`c-${idx}`}>{named(cause)}</li>
          ))}
        </ul>
      </div>

      <div>
        <div className="ai-section-label">Recommended Decisions & Next Steps</div>
        <div className="ai-actions-list">
          {guidance.recommended_actions.map((step, idx) => {
            const tabTarget =
              step.target_tab === "horizons" ||
              step.target_tab === "sales_plan" ||
              step.target_tab === "top_accounts"
                ? step.target_tab
                : null;
            return (
              <div key={`a-${idx}`} className="ai-action-row">
                <span
                  className="ai-priority-pill"
                  style={{
                    color: priorityColor(step.priority),
                    borderColor: priorityColor(step.priority)
                  }}
                >
                  {step.priority.toUpperCase()}
                </span>
                <span style={{ flex: 1, fontSize: "0.855rem", color: "var(--app-text)" }}>
                  {named(step.action)}
                </span>
                {tabTarget && onJumpToTab && (
                  <Button
                    design="Transparent"
                    style={{ flexShrink: 0 }}
                    onClick={() => onJumpToTab(tabTarget)}
                  >
                    {TAB_LABELS[tabTarget]} →
                  </Button>
                )}
              </div>
            );
          })}
        </div>
      </div>

      <div className="ai-posture-banner">
        <strong>Recommended Posture:</strong> {named(guidance.role_recommendation)}
      </div>

      {verifiedChecks.length > 0 && (
        <div className="muted" style={{ fontSize: "0.74rem" }}>
          Verified autonomously by agent: {verifiedChecks.join(" · ")}
        </div>
      )}

      {/* Shared AI disclaimer (components/AiLabel.tsx) */}
      <AiDisclaimer />
    </div>
  );
}
