"""AI forecast recalculation (Hedge Manager) and demo cycle reset (public/local only)."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel

from ..authz import CompanyScope, require_company_scope
from ..db import repository as repo
from ..forecasting.engine import start_full_pipeline_async
from ..forecasting.recalibrate import run_recalibrate
from ..security import (
    AppRole,
    AuthenticatedUser,
    demo_reset_allowed,
    require_roles,
)
from ..services.ai_guidance_service import precompute_cycle_alerts_guidance

router = APIRouter(prefix="/api", tags=["predictions"])


class RecalculateRequest(BaseModel):
    origin_cycle: str
    company_code: Optional[str] = None
    mode: Literal["recalibrate", "full_pipeline"] = "recalibrate"
    variant: Literal["PLAN_ORG", "C0"] = "PLAN_ORG"
    band_method: Literal["rms_student_t", "rms_normal", "conformal_abs_z"] = "rms_student_t"
    with_unlinked: bool = True
    cutoff_date: Optional[str] = None
    use_rpt_cache: bool = True


class DemoResetRequest(BaseModel):
    origin_cycle: str = "2026-08"


@router.post("/predictions/recalculate")
def trigger_recalculate(
    body: RecalculateRequest,
    background_tasks: BackgroundTasks,
    user: AuthenticatedUser = Depends(require_roles(AppRole.HEDGE_MANAGER)),
) -> Dict[str, Any]:
    """Recalculate AI forecast for a cycle (recalibrate synchronously or launch full_pipeline job)."""
    company_code = (body.company_code or "").strip().upper()
    if not company_code:
        raise HTTPException(400, "company_code is required")

    if body.mode == "recalibrate":
        try:
            result = run_recalibrate(
                origin_cycle=body.origin_cycle,
                company_code=company_code,
                variant=body.variant,
                band_method=body.band_method,
                with_unlinked=body.with_unlinked,
                actor_user=user.display_name,
                actor_role=user.active_role.value,
            )
            background_tasks.add_task(
                precompute_cycle_alerts_guidance,
                body.origin_cycle,
                company_code,
            )
            return {"status": "COMPLETED", "mode": "recalibrate", **result}
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    job = start_full_pipeline_async(
        origin_cycle=body.origin_cycle,
        company_code=company_code,
        variant=body.variant,
        band_method=body.band_method,
        with_unlinked=body.with_unlinked,
        cutoff_date=body.cutoff_date,
        use_rpt_cache=body.use_rpt_cache,
        actor_user=user.display_name,
        actor_role=user.active_role.value,
    )
    return {"status": job["status"], "mode": "full_pipeline", "job": job}


@router.get("/predictions/jobs/{job_id}")
def get_recalculation_job(
    job_id: str,
    user: AuthenticatedUser = Depends(require_roles(AppRole.HEDGE_MANAGER, AppRole.AUDITOR)),
) -> Dict[str, Any]:
    """Poll status and progress of an asynchronous full-pipeline recalculation job."""
    job = repo.get_recalc_job(job_id)
    if not job:
        raise HTTPException(404, f"Recalculation job '{job_id}' not found")
    return job


@router.post("/demo/reset")
def reset_demo_cycle(
    body: Optional[DemoResetRequest] = None,
    scope: CompanyScope = Depends(require_company_scope),
) -> Dict[str, Any]:
    """Reset the active cycle to a clean v1 DRAFT.

    Allowed in public or local mode, and in an XSUAA deployment only when
    ``DEMO_RESET_ENABLED=true`` (see ``security.demo_reset_allowed``).
    Resets the company code selected in ``X-Company-Code`` (a BP can only
    reset one of their own company codes).
    """
    user = scope.user
    if not demo_reset_allowed():
        raise HTTPException(
            403, "Demo reset is disabled in this deployment (set DEMO_RESET_ENABLED=true to enable it)"
        )
    cycle = body.origin_cycle if body else "2026-08"
    run = repo.get_latest_run(cycle, scope.company_code)
    if not run:
        raise HTTPException(404, f"Cycle '{cycle}' not found")
    sub = repo.reset_active_demo_cycle(
        origin_cycle=cycle,
        company_code=run["company_code"],
        actor_user=user.display_name,
        actor_role=user.active_role.value,
    )
    return {"reset": True, "origin_cycle": cycle, "submission_id": sub["submission_id"]}
