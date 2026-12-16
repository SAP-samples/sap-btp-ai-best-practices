/**
 * Hedge Manager cash-risk alerts as a table (HM Monitoring page).
 *
 * One row per alert, most severe first, then largest EUR exposure (utils/alerts.ts).
 * Columns: alert (title, currency and company code), severity, exposure (EUR and document
 * currency), evidence (signal and the "past vs now" comparison), recommended next step, and
 * the action button of the alert. All texts come from the monitoring API (RiskAlert); the
 * page decides what each action does (`onAction`).
 */
import { Button, ObjectStatus } from "@ui5/webcomponents-react";

import type { RiskAlert } from "../types/workbench";
import { alertScopeLabel, hasDocumentCurrencyExposure, severityState, sortAlerts } from "../utils/alerts";
import { fmtCompact } from "../utils/format";

interface RiskAlertsTableProps {
  /** Alerts of the selected cycle, in API order (the table sorts them). */
  alerts: RiskAlert[];
  /** Called when the user presses the action button of an alert. */
  onAction: (alert: RiskAlert) => void;
}

/** Button text per action target of an alert. */
function actionLabel(alert: RiskAlert): string {
  switch (alert.action_target) {
    case "nudge":
      return "Send Nudge";
    case "consolidation":
      return "Inspect Detail";
    case "drilldown":
      return `Explain ${alert.currency}`;
    case "recalculate":
      return "Recalibrate";
    default:
      return "Open";
  }
}

/**
 * Renders the alerts table.
 *
 * @param props see RiskAlertsTableProps.
 * @returns the scrollable table.
 */
export function RiskAlertsTable({ alerts, onAction }: RiskAlertsTableProps) {
  const rows = sortAlerts(alerts);
  return (
    <div className="data-table-wrap">
      <table className="arcf-table alerts-table">
        <thead>
          <tr>
            <th>Risk Alert</th>
            <th>Severity</th>
            <th className="num">Exposure</th>
            <th>Evidence</th>
            <th>Recommended Next Step</th>
            <th className="center">Action</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((alert) => (
            <tr key={alert.id}>
              <td className="alerts-title-cell">
                <strong>{alert.title}</strong>
                <div className="cell-sub">
                  {alertScopeLabel(alert.currency)} · {alert.company_code}
                </div>
              </td>
              <td>
                <ObjectStatus state={severityState(alert.severity)}>
                  {alert.severity}
                </ObjectStatus>
              </td>
              <td className="num">
                <strong>{fmtCompact(alert.exposure_eur, "EUR")}</strong>
                {hasDocumentCurrencyExposure(alert.currency) && (
                  <div className="cell-sub">{fmtCompact(alert.exposure_dc, alert.currency)}</div>
                )}
              </td>
              <td className="alerts-text-cell">
                {alert.signal}
                {alert.baseline_vs_current && <div className="cell-sub">{alert.baseline_vs_current}</div>}
              </td>
              <td className="alerts-text-cell">{alert.recommended_action}</td>
              <td className="center">
                <Button design="Default" onClick={() => onAction(alert)}>
                  {actionLabel(alert)}
                </Button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
