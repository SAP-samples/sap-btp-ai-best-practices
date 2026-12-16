"""Hedge Manager consolidation, rejection/return to BP, approval, and Treasury export."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field

from ..db import repository as repo
from ..security import AppRole, AuthenticatedUser, require_roles
from ..services.consolidation_service import build_consolidation_overview, get_entity_submission
from ..services.errors import NotFoundError
from ..services.excel_service import build_treasury_export_csv, build_treasury_export_xlsx
from ..services.submission_service import enrich_submission

router = APIRouter(prefix="/api", tags=["consolidation"])


class RejectSubmissionRequest(BaseModel):
    comment: str = Field(..., min_length=5, max_length=2000)
    flagged_currencies: List[str] = Field(default_factory=list)


@router.get("/cycles/{cycle}/consolidation")
def get_consolidation_overview(
    cycle: str,
    user: AuthenticatedUser = Depends(require_roles(AppRole.HEDGE_MANAGER, AppRole.AUDITOR)),
) -> Dict[str, Any]:
    """Return multi-entity consolidation summary: submitted vs pending BPs, deltas,
    plain-language review highlights, currency comparison chart data, and approval status.
    """
    try:
        return build_consolidation_overview(cycle)
    except NotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.get("/cycles/{cycle}/consolidation/{company_code}")
def get_consolidation_entity_detail(
    cycle: str,
    company_code: str,
    user: AuthenticatedUser = Depends(require_roles(AppRole.HEDGE_MANAGER, AppRole.AUDITOR)),
) -> Dict[str, Any]:
    """Return full submission detail, version history, and approval state for one entity."""
    try:
        return get_entity_submission(cycle, company_code)
    except NotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.post("/submissions/{submission_id}/reject")
def reject_bp_submission(
    submission_id: str,
    body: RejectSubmissionRequest,
    user: AuthenticatedUser = Depends(require_roles(AppRole.HEDGE_MANAGER)),
) -> Dict[str, Any]:
    """Return a submitted forecast to the BP with mandatory comment (never overwrites BP values)."""
    try:
        updated = repo.reject_submission(
            submission_id=submission_id,
            comment=body.comment,
            flagged_currencies=body.flagged_currencies,
            actor_user=user.display_name,
            actor_role=user.active_role.value,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return enrich_submission(updated)


@router.post("/submissions/{submission_id}/approve")
def approve_bp_submission(
    submission_id: str,
    user: AuthenticatedUser = Depends(require_roles(AppRole.HEDGE_MANAGER)),
) -> Dict[str, Any]:
    """Approve a SUBMITTED forecast and freeze an immutable Treasury hand-off snapshot."""
    try:
        return repo.approve_submission(
            submission_id=submission_id,
            actor_user=user.display_name,
            actor_role=user.active_role.value,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/approvals/{approval_id}/export")
def export_treasury_package(
    approval_id: str,
    export_format: str = Query("xlsx", alias="format", pattern="^(xlsx|csv)$"),
    user: AuthenticatedUser = Depends(require_roles(AppRole.HEDGE_MANAGER)),
) -> Response:
    """Transition APPROVED -> EXPORTED and download the Treasury execution hand-off file."""
    try:
        ap = repo.mark_approval_exported(
            approval_id=approval_id,
            export_format=export_format,
            actor_user=user.display_name,
            actor_role=user.active_role.value,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    if export_format == "csv":
        csv_text = build_treasury_export_csv(ap)
        filename = f"Treasury_Handoff_{ap['company_code']}_{ap['origin_cycle']}_{approval_id[:8]}.csv"
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    xlsx_bytes = build_treasury_export_xlsx(ap)
    filename = f"Treasury_Handoff_{ap['company_code']}_{ap['origin_cycle']}_{approval_id[:8]}.xlsx"
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/approvals/{approval_id}/acknowledge")
def acknowledge_treasury_package(
    approval_id: str,
    user: AuthenticatedUser = Depends(require_roles(AppRole.HEDGE_MANAGER)),
) -> Dict[str, Any]:
    """Immutable transition EXPORTED -> ACKNOWLEDGED."""
    try:
        return repo.mark_approval_acknowledged(
            approval_id=approval_id,
            actor_user=user.display_name,
            actor_role=user.active_role.value,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
