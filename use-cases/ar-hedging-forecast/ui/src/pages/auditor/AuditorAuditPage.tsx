import { useEffect, useState } from "react";
import {
  BusyIndicator,
  Button,
  MessageStrip,
  ObjectStatus,
  Option,
  Select,
  Tab,
  TabContainer
} from "@ui5/webcomponents-react";

import { KpiCard } from "../../components/KpiCard";
import { WorkbenchPage } from "../../components/WorkbenchPage";
import { api } from "../../services/workbenchApi";
import { useUserSession } from "../../state/UserSessionContext";
import type { AuditRunsData, AuditTrailEvent } from "../../types/workbench";
import { fmtAmount, fmtTimestamp, statusState } from "../../utils/format";

export default function AuditorAuditPage() {
  const { reloadToken, cycles } = useUserSession();
  const [runsData, setRunsData] = useState<AuditRunsData | null>(null);
  const [events, setEvents] = useState<AuditTrailEvent[]>([]);
  const [cycleFilter, setCycleFilter] = useState("");
  const [roleFilter, setRoleFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    Promise.all([
      api.getAuditRuns(),
      api.getAuditTrail({
        cycle: cycleFilter || undefined,
        role: roleFilter || undefined
      })
    ])
      .then(([rData, tData]) => {
        if (!cancelled) {
          setRunsData(rData);
          setEvents(tData.events);
        }
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [cycleFilter, roleFilter, reloadToken]);

  if (loading) return <BusyIndicator active className="content-loading" />;
  if (error || !runsData) {
    return (
      <div className="floorplan-fallback">
        <MessageStrip design="Negative" hideCloseButton>
          {error ?? "Could not load audit trail."}
        </MessageStrip>
      </div>
    );
  }

  const integrity = runsData.integrity_summary;
  const bankEv = runsData.bank_evidence_summary;

  return (
        <WorkbenchPage
      title={<>Auditor — Immutable Audit Trail, Model Runs & Bank Evidence</>}
      subtitle={<>Read-only system health & governance verification: model run freshness, zero silent overwrites, override documentation, and bank statement reconciliation.</>}
      status={<span className="role-badge">Read-Only Oversight</span>}
      actions={<><div style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
          <Button
            icon="download"
            onClick={() => api.exportAuditTrailCsv(cycleFilter || undefined)}
          >
            Export Audit Trail (.csv)
          </Button>
        </div></>}
      kpis={<><KpiCard
          label="AI Baselines Overwritten"
          value={String(integrity.ai_baselines_overwritten)}
          subtitle="Immutable design — AI proposals never mutated"
          accent="var(--app-positive)"
        />
        <KpiCard
          label="Override Reason Compliance"
          value={`${integrity.override_reason_compliance_pct.toFixed(1)}%`}
          subtitle={`${integrity.justified_overrides} / ${integrity.total_overrides} overrides logged with reason`}
          accent="var(--app-positive)"
        />
        <KpiCard
          label="Model Runs Recorded"
          value={String(integrity.total_runs_recorded)}
          subtitle={
            integrity.latest_run_at
              ? `Latest (${integrity.latest_cycle}): ${fmtTimestamp(integrity.latest_run_at)}`
              : "No runs"
          }
          accent="var(--app-brand)"
        />
        <KpiCard
          label="Unlinked G/L-Only Bank Credits"
          value={fmtAmount(bankEv.excluded_gl_only_eur, "EUR")}
          subtitle={`${bankEv.excluded_gl_only_count} credits without customer doc (excluded from actuals)`}
          accent="var(--app-critical)"
        /></>}
    >
      

      

      <div className="surface-card">
        <TabContainer collapsed={false}>
          <Tab text={`Immutable Audit Log (${events.length})`} selected>
            <div className="page-stack" style={{ paddingTop: "0.75rem" }}>
              <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap" }}>
                <Select
                  onChange={(e) => setCycleFilter(e.detail.selectedOption?.dataset.val ?? "")}
                >
                  <Option data-val="" selected={cycleFilter === ""}>
                    All Cycles
                  </Option>
                  {cycles.map((c) => (
                    <Option key={c.origin_cycle} data-val={c.origin_cycle} selected={cycleFilter === c.origin_cycle}>
                      Cycle {c.origin_cycle}
                    </Option>
                  ))}
                </Select>
                <Select
                  onChange={(e) => setRoleFilter(e.detail.selectedOption?.dataset.val ?? "")}
                >
                  <Option data-val="" selected={roleFilter === ""}>
                    All Roles
                  </Option>
                  <Option data-val="business_partner" selected={roleFilter === "business_partner"}>
                    Business Partner
                  </Option>
                  <Option data-val="hedge_manager" selected={roleFilter === "hedge_manager"}>
                    Hedge Manager
                  </Option>
                  <Option data-val="system" selected={roleFilter === "system"}>
                    System
                  </Option>
                </Select>
              </div>

              <div className="data-table-wrap">
                <table className="arcf-table">
                  <thead>
                    <tr>
                      <th>Timestamp (UTC)</th>
                      <th>Cycle</th>
                      <th>Entity</th>
                      <th>Actor</th>
                      <th>Role</th>
                      <th>Action</th>
                      <th>Details</th>
                    </tr>
                  </thead>
                  <tbody>
                    {events.map((ev) => (
                      <tr key={ev.audit_id}>
                        <td style={{ whiteSpace: "nowrap" }}>{fmtTimestamp(ev.created_at)}</td>
                        <td><strong>{ev.origin_cycle}</strong></td>
                        <td>{ev.company_code}</td>
                        <td>{ev.actor_user}</td>
                        <td><code>{ev.actor_role}</code></td>
                        <td>
                          <ObjectStatus state={statusState(ev.action.includes("REJECT") ? "HIGH" : "APPROVED")}>
                            {ev.action}
                          </ObjectStatus>
                        </td>
                        <td style={{ maxWidth: "400px", fontSize: "0.78rem", color: "var(--app-text)" }}>
                          {JSON.stringify(ev.payload)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </Tab>

          <Tab text={`Model Runs History (${runsData.runs.length})`}>
            <div className="data-table-wrap" style={{ paddingTop: "0.75rem" }}>
              <table className="arcf-table">
                <thead>
                  <tr>
                    <th>Run ID</th>
                    <th>Cycle</th>
                    <th>Entity</th>
                    <th>Run Type</th>
                    <th>Variant</th>
                    <th>Band Method</th>
                    <th>Plan Role</th>
                    <th>Cut-off Date</th>
                    <th>Triggered By</th>
                    <th>Created At</th>
                    <th>Data Load</th>
                    <th>Data Notes</th>
                  </tr>
                </thead>
                <tbody>
                  {runsData.runs.map((r) => (
                    <tr key={r.run_id}>
                      <td><code>{r.run_id.slice(0, 8)}</code></td>
                      <td><strong>{r.origin_cycle}</strong></td>
                      <td>{r.company_code}</td>
                      <td>{r.run_type}</td>
                      <td><code>{r.variant}</code></td>
                      <td><code>{r.band_method}</code></td>
                      <td>
                        <ObjectStatus state={r.plan_role === "FLAGGED" ? "Critical" : "Positive"}>
                          {r.plan_role}
                        </ObjectStatus>
                      </td>
                      <td>{r.cutoff_date}</td>
                      <td>{r.triggered_by}</td>
                      <td>{fmtTimestamp(r.created_at)}</td>
                      <td><code>{r.load_id ? r.load_id.slice(0, 8) : "—"}</code></td>
                      <td style={{ maxWidth: "320px", fontSize: "0.78rem", whiteSpace: "pre-line" }}>{r.data_warnings ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Tab>

          <Tab text={`Bank Evidence & Unlinked G/L Credits (${runsData.bank_evidence.length})`}>
            <div className="page-stack" style={{ paddingTop: "0.75rem" }}>
              <MessageStrip design="Information" hideCloseButton>
                Bank statement credits posted to G/L only (empty customer document field <code>FEBEP-NBBLN</code>)
                are kept as a separate evidence class and excluded from customer receipt actuals until Treasury confirms their routing.
                All excluded rows below are in domestic EUR and do not affect the 6 hedged FX currencies.
              </MessageStrip>
              <div className="data-table-wrap">
                <table className="arcf-table">
                  <thead>
                    <tr>
                      <th>Value Date</th>
                      <th>Currency</th>
                      <th className="num">Amount</th>
                      <th>House Bank / Account</th>
                      <th>Statement #</th>
                      <th>Bank Posting Doc</th>
                      <th>Customer Doc (NBBLN)</th>
                      <th>Evidence Class</th>
                      <th>In Customer Actuals</th>
                    </tr>
                  </thead>
                  <tbody>
                    {runsData.bank_evidence.map((be) => (
                      <tr key={be.evidence_id}>
                        <td>{be.value_date}</td>
                        <td>{be.currency}</td>
                        <td className="num"><strong>{fmtAmount(be.amount_dc, be.currency)}</strong></td>
                        <td>{be.house_bank} / {be.account_id}</td>
                        <td>{be.statement_no ?? "—"}</td>
                        <td><code>{be.bank_posting_doc ?? "—"}</code></td>
                        <td><code>{be.customer_doc_in_bank ?? "(empty)"}</code></td>
                        <td>{be.evidence_class}</td>
                        <td>
                          <ObjectStatus state={be.included_in_actuals ? "Positive" : "Critical"}>
                            {be.included_in_actuals ? "Included" : "Excluded (G/L Only)"}
                          </ObjectStatus>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </Tab>
        </TabContainer>
      </div>
    </WorkbenchPage>
  );
}
