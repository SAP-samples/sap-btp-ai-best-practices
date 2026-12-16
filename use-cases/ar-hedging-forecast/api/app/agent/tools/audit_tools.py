"""Oversight tools for Auditors and Hedge Managers: accuracy, model runs, audit trail, jobs.

They return the same figures as the "Oversight & Accuracy" and "Audit Trail &
Runs" screens (``app.services.audit_service``) in a compact form. All tools are
read-only and limited to the global-view roles (Hedge Manager, Auditor).
"""

from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool

from ...db import repository as repo
from ...services.audit_service import (
    build_runs_and_integrity,
    compute_audit_accuracy_payload,
    list_audit_trail,
)
from ...services.errors import NotFoundError
from .common import OVERSIGHT, json_out, role_tool


@tool
@role_tool(OVERSIGHT)
def get_accuracy_audit(
    currency: str = "ALL_FX",
    horizon: int = 1,
    max_override_rows: int = 15,
) -> str:
    """Compare AI forecast vs Business Partner forecast vs actual bank receipts over closed months: accuracy metrics (WAPE, bias) of both, the override scoreboard (how often the BP change beat the AI), P10-P90 band coverage, the last 12 monthly values and the individual override evaluations with their written reason. currency is ALL_FX (non-EUR portfolio in EUR), ALL_INCL_EUR or one ISO code; horizon is 1-4 months ahead (BP values only exist for 1)."""
    horizon = max(1, min(int(horizon), 4))
    payload = compute_audit_accuracy_payload(currency=currency.upper(), horizon=horizon)
    rows = payload["override_evaluations"]
    max_rows = max(0, min(int(max_override_rows), 50))
    return json_out(
        {
            "currency_filter": payload["currency_filter"],
            "unit": payload["unit"],
            "horizon": payload["horizon"],
            "ai_metrics": payload["ai_metrics"],
            "bp_metrics": payload["bp_metrics"],
            "override_scoreboard": payload["override_scoreboard"],
            "band_coverage_pct": payload["band_coverage_pct"],
            "monthly_series_last_12": payload["monthly_series"][-12:],
            "override_evaluations_total": len(rows),
            "override_evaluations": rows[:max_rows],
        }
    )


@tool
@role_tool(OVERSIGHT)
def get_model_run_history(limit: int = 10) -> str:
    """Return forecast model run history and integrity checks: latest runs (cycle, type, status, who triggered them), how many overrides have a written reason, the audit event count, and bank evidence totals (linked customer receipts vs excluded G/L-only credits)."""
    payload = build_runs_and_integrity()
    limit = max(1, min(int(limit), 50))
    runs = [
        {
            "run_id": r["run_id"],
            "cycle": r.get("origin_cycle"),
            "company_code": r.get("company_code"),
            "run_type": r.get("run_type"),
            "status": r.get("status"),
            "is_latest": r.get("is_latest"),
            "triggered_by": r.get("triggered_by"),
            "created_at": r.get("created_at"),
        }
        for r in payload["runs"][:limit]
    ]
    return json_out(
        {
            "integrity_summary": payload["integrity_summary"],
            "bank_evidence_summary": payload["bank_evidence_summary"],
            "runs": runs,
        }
    )


@tool
@role_tool(OVERSIGHT)
def query_audit_trail(
    cycle: Optional[str] = None,
    role: Optional[str] = None,
    action: Optional[str] = None,
    limit: int = 40,
) -> str:
    """Search the immutable audit log, newest first. Filters: cycle (YYYY-MM), role (business_partner, hedge_manager, auditor) and action (e.g. BP_LINE_EDITED, SUBMISSION_SUBMITTED, HM_SUBMISSION_REJECTED, HM_FORECAST_APPROVED, TREASURY_PACKAGE_EXPORTED, HM_NUDGE_SENT, MODEL_RUN_CREATED, ASSISTANT_ACTION_CONFIRMED)."""
    limit = max(1, min(int(limit), 100))
    payload = list_audit_trail(cycle=cycle, role=role, action=action, limit=limit)
    events = [
        {
            "created_at": e["created_at"],
            "cycle": e["origin_cycle"],
            "company_code": e["company_code"],
            "actor_user": e["actor_user"],
            "actor_role": e["actor_role"],
            "action": e["action"],
            "entity_type": e["entity_type"],
            # Payloads can be long JSON; keep the first part only.
            "details": (e.get("payload_json") or "")[:400],
        }
        for e in payload["events"]
    ]
    return json_out({"total": payload["total"], "events": events})


@tool
@role_tool(OVERSIGHT)
def get_recalc_job_status(job_id: str) -> str:
    """Return the status and progress of a forecast recalculation job (full pipeline run)."""
    job = repo.get_recalc_job(job_id)
    if not job:
        raise NotFoundError(f"Recalculation job '{job_id}' not found")
    return json_out(job)
