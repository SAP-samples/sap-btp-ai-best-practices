"""Hedge Manager consolidation views shared by the API routers and the AI agent tools.

The logic used to live inside ``app.routers.consolidation``. Both the
"Consolidation & Approval" screen and the chat assistant now call these
functions, so they always show the same entity status, deltas and alerts.

Access control is done by the callers: only Hedge Managers and Auditors may
see the consolidation (global view across all company codes).
"""

from __future__ import annotations

from typing import Any, Dict, List

from ..db import repository as repo
from ..db.cycle_state import CLOSED_NOT_SUBMITTED
from .alerts_service import build_risk_alerts
from .errors import NotFoundError
from .submission_service import enrich_submission


def build_consolidation_overview(cycle: str) -> Dict[str, Any]:
    """Build the multi-entity consolidation summary of one cycle.

    Args:
        cycle: Forecast cycle (``YYYY-MM``).

    Returns:
        Submitted vs pending entity counts, a plain-language review summary,
        one row per entity (status, owner, deltas, override reasons, approval),
        the currency comparison (AI vs BP, DC and EUR) and all risk alerts.

    Raises:
        NotFoundError: The cycle has no submissions.
    """
    subs = repo.list_submissions_for_cycle(cycle)
    if not subs:
        raise NotFoundError(f"No submissions found for cycle '{cycle}'")

    all_h1_hist = repo.get_all_latest_h1_lines()
    entities = []
    currency_agg: Dict[str, Dict[str, Any]] = {}
    all_alerts: List[Dict[str, Any]] = []

    for sub in subs:
        enriched = enrich_submission(sub)
        run = enriched["run"]
        h1_lines = repo.get_forecast_lines(sub["run_id"], horizon=1)
        ent_alerts = build_risk_alerts(
            run=run, h1_lines=h1_lines, submission=sub, all_h1_history=all_h1_hist
        )
        all_alerts.extend(ent_alerts)

        edited_reasons = [
            {"currency": ln["currency"], "delta_pct": ln["bp_delta_pct"], "reason": ln["bp_reason"]}
            for ln in enriched["lines"]
            if ln["is_edited"]
        ]
        entities.append(
            {
                "submission_id": sub["submission_id"],
                "company_code": sub["company_code"],
                "bg": sub["bg"],
                "version_no": sub["version_no"],
                "status": sub["status"],
                "owner_user": sub["owner_user"],
                "submitted_at": sub.get("submitted_at"),
                "updated_at": sub.get("updated_at"),
                "review_comment": sub.get("review_comment"),
                "edited_count": enriched["summary"]["edited_count"],
                "total_count": enriched["summary"]["total_count"],
                "total_ai_eur": enriched["summary"]["total_ai_eur"],
                "total_bp_eur": enriched["summary"]["total_bp_eur"],
                "total_delta_eur": enriched["summary"]["total_delta_eur"],
                "hedged_ai_eur": enriched["summary"]["hedged_ai_eur"],
                "hedged_bp_eur": enriched["summary"]["hedged_bp_eur"],
                "hedged_delta_eur": enriched["summary"]["hedged_delta_eur"],
                "edited_reasons": edited_reasons,
                "approval": enriched["approval"],
            }
        )

        for ln in enriched["lines"]:
            ccy = ln["currency"]
            agg = currency_agg.setdefault(
                ccy,
                {
                    "currency": ccy,
                    "is_hedged_fx": ln["is_hedged_fx"],
                    "ai_dc": 0.0,
                    "bp_dc": 0.0,
                    "delta_dc": 0.0,
                    "ai_eur": 0.0,
                    "bp_eur": 0.0,
                    "delta_eur": 0.0,
                    "fx_rate_to_eur": ln["fx_rate_to_eur"],
                    "edited": False,
                },
            )
            agg["ai_dc"] = round(agg["ai_dc"] + float(ln["ai_baseline_dc"]), 2)
            agg["bp_dc"] = round(agg["bp_dc"] + float(ln["bp_value_dc"]), 2)
            agg["delta_dc"] = round(agg["delta_dc"] + float(ln["bp_delta_dc"]), 2)
            agg["ai_eur"] = round(agg["ai_eur"] + float(ln["ai_total_eur"]), 2)
            agg["bp_eur"] = round(agg["bp_eur"] + float(ln["bp_value_eur"]), 2)
            agg["delta_eur"] = round(agg["delta_eur"] + float(ln["bp_delta_eur"]), 2)
            agg["edited"] = agg["edited"] or bool(ln["is_edited"])

    submitted_statuses = {"SUBMITTED", "APPROVED", "EXPORTED", "ACKNOWLEDGED", "CLOSED_HISTORICAL"}
    submitted_count = sum(1 for e in entities if e["status"] in submitted_statuses)
    never_sent_count = sum(1 for e in entities if e["status"] == CLOSED_NOT_SUBMITTED)
    pending_count = len(entities) - submitted_count - never_sent_count
    total_edited_lines = sum(e["edited_count"] for e in entities)
    total_hedged_delta_eur = round(sum(e["hedged_delta_eur"] for e in entities), 2)

    if never_sent_count > 0 and pending_count == 0:
        review_summary = (
            f"{submitted_count} of {len(entities)} entity submission(s) received for cycle {cycle}. "
            f"{never_sent_count} never submitted before the month closed."
        )
    elif pending_count > 0:
        review_summary = (
            f"{submitted_count} of {len(entities)} entity submission(s) received for cycle {cycle}. "
            f"{pending_count} pending BP completion."
        )
    elif total_edited_lines == 0:
        review_summary = (
            f"All {len(entities)} entity submission(s) received for cycle {cycle} with 0 overrides "
            f"(100% aligned with AI forecast)."
        )
    else:
        review_summary = (
            f"All {len(entities)} entity submission(s) received with {total_edited_lines} manual adjustment(s) "
            f"(net hedged FX delta: {total_hedged_delta_eur:+,.0f} EUR vs AI baseline)."
        )

    ordered_ccy = sorted(
        currency_agg.values(), key=lambda r: repo.currency_sort_key(r["currency"])
    )
    primary_approval = entities[0]["approval"] if entities else None

    return {
        "cycle": cycle,
        "submitted_count": submitted_count,
        "pending_count": pending_count,
        "total_entities": len(entities),
        "review_summary": review_summary,
        "entities": entities,
        "currency_comparison": ordered_ccy,
        "alerts": all_alerts,
        "approval": primary_approval,
    }


def get_entity_submission(cycle: str, company_code: str) -> Dict[str, Any]:
    """Return the enriched current submission of one entity (company code).

    Args:
        cycle: Forecast cycle (``YYYY-MM``).
        company_code: Company code of the entity.

    Returns:
        The ``enrich_submission`` payload.

    Raises:
        NotFoundError: No submission exists for the entity and cycle.
    """
    sub = repo.get_current_submission(cycle, company_code.upper())
    if not sub:
        raise NotFoundError(f"Submission not found for {company_code} in cycle {cycle}")
    return enrich_submission(sub)
