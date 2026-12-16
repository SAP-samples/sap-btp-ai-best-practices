"""Monitoring and currency drill-down endpoints (scoped by caller role)."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from ..authz import (
    CompanyScope,
    agent_company_scope,
    allowed_company_codes,
    require_company_scope,
)
from ..observability.llm_usage_logging import (
    extract_client_host_from_request,
    extract_user_id_from_request,
)
from ..security import AuthenticatedUser, require_user
from ..services.ai_guidance_service import get_or_generate_ai_guidance
from ..services.errors import NotFoundError
from ..services.monitoring_service import (
    build_drilldown_payload,
    build_monitoring_payload,
    list_visible_cycles,
)

router = APIRouter(prefix="/api/cycles", tags=["forecasts"])


class AiGuidanceRequest(BaseModel):
    """Context sent when opening the currency drill-down to tailor AI guidance."""

    entry_source: Literal[
        "hm_alert_card",
        "hm_monitoring_chart",
        "hm_consolidation_review",
        "bp_submission_review",
        "auditor_review",
    ] = "hm_monitoring_chart"
    focus_alert_id: Optional[str] = None
    focus_alert_category: Optional[str] = None
    focus_alert_title: Optional[str] = None
    force_refresh: bool = False


@router.get("")
def get_cycles(user: AuthenticatedUser = Depends(require_user)) -> Dict[str, Any]:
    """List available forecast workflow cycles (newest first) with submission status."""
    return list_visible_cycles(allowed_company_codes(user))


@router.get("/{cycle}/monitoring")
def get_monitoring(
    cycle: str,
    segment: str = Query("hedged_fx", pattern="^(hedged_fx|all_incl_eur)$"),
    scope: CompanyScope = Depends(require_company_scope),
) -> Dict[str, Any]:
    """Return monitoring KPIs, currency list, time-series (Actual vs AI vs BP vs legacy baseline),
    horizon cards (s+1..s+N), hedge-effectiveness table, and risk alerts.

    The company code comes from ``X-Company-Code`` (BPs are limited to theirs).
    The payload is built by ``services.monitoring_service``.
    """
    try:
        return build_monitoring_payload(
            cycle=cycle,
            segment=segment,
            company_code=scope.company_code,
            target_role=scope.user.active_role.value,
        )
    except NotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.get("/{cycle}/lines/{currency}/drilldown")
def get_currency_drilldown(
    cycle: str,
    currency: str,
    scope: CompanyScope = Depends(require_company_scope),
) -> Dict[str, Any]:
    """Return honest multi-source breakdown (Open Invoices, Open Orders, Sales Plan, Unlinked Cash),
    uncertainty variance shares, sales-org plan detail, and top open-invoice accounts from HANA.
    """
    try:
        return build_drilldown_payload(cycle, currency, scope.company_code)
    except NotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.post("/{cycle}/lines/{currency}/ai-guidance")
async def post_currency_ai_guidance(
    cycle: str,
    currency: str,
    body: AiGuidanceRequest,
    request: Request,
    scope: CompanyScope = Depends(require_company_scope),
) -> Dict[str, Any]:
    """Return HANA-persisted or freshly investigated ReAct AI guidance for a currency drill-down.

    The agent runs inside ``agent_company_scope`` so its HANA tools cannot read
    company codes outside the caller's scope.
    """
    user = scope.user
    try:
        with agent_company_scope(user):
            return await get_or_generate_ai_guidance(
                cycle=cycle,
                currency=currency,
                target_role=user.active_role.value,
                entry_source=body.entry_source,
                company_code=scope.company_code,
                focus_alert_id=body.focus_alert_id,
                focus_alert_category=body.focus_alert_category,
                focus_alert_title=body.focus_alert_title,
                force_refresh=body.force_refresh,
                trigger_source="ON_DEMAND",
                actor_user=user.display_name,
                route=str(request.url.path),
                method=request.method,
                request_user_id=extract_user_id_from_request(request) or user.user_id,
                actor_type="human",
                client_host=extract_client_host_from_request(request),
                correlation_id=request.headers.get("x-correlation-id"),
            )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            503,
            f"AI assistant could not complete the currency investigation: {exc}",
        ) from exc
