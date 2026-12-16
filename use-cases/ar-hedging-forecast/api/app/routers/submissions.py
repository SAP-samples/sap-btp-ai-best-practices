"""Business Partner forecast submission, modal editing, and Excel import/export endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field, model_validator

from ..authz import CompanyScope, assert_company_access, require_company_scope
from ..db import repository as repo
from ..security import AppRole, AuthenticatedUser, require_roles, require_user
from ..services.ai_guidance_service import precompute_bp_override_guidance
from ..services.excel_service import build_bp_template_xlsx, parse_bp_template_xlsx
from ..services.submission_service import enrich_submission

router = APIRouter(prefix="/api", tags=["submissions"])


class EditLineRequest(BaseModel):
    bp_value_dc: float = Field(..., ge=0.0)
    reason: str = Field(..., min_length=5, max_length=1000)


class EditInvoicesRequest(BaseModel):
    """BP's final expected invoice postings for next month (open item exposure).

    The reason is mandatory (>= 5 characters) only when the value differs from the AI invoice
    forecast; the repository checks that because it knows the AI value.
    """

    bp_invoices_dc: float = Field(..., ge=0.0)
    reason: str = Field("", max_length=1000)


class ExcelConfirmItem(BaseModel):
    """One currency of a confirmed Excel import.

    ``bp_value_dc`` is the settlement exposure (cash receipts next month); ``bp_invoices_dc``
    is the open item exposure (expected invoice postings next month). Either may be missing, so
    an Excel that only changes the invoice postings can be confirmed. ``invoices_reason`` falls back to ``reason`` when empty.
    """

    currency: str
    bp_value_dc: Optional[float] = Field(None, ge=0.0)
    reason: str = Field("", max_length=1000)
    bp_invoices_dc: Optional[float] = Field(None, ge=0.0)
    invoices_reason: str = Field("", max_length=1000)

    @model_validator(mode="after")
    def _check_cash_reason(self) -> "ExcelConfirmItem":
        """A cash change always needs a reason of at least 5 characters; an item must change something."""
        if self.bp_value_dc is None and self.bp_invoices_dc is None:
            raise ValueError("Item changes neither the cash value nor the expected invoice postings")
        if self.bp_value_dc is not None and len(self.reason.strip()) < 5:
            raise ValueError("A reason of at least 5 characters is required for a cash forecast change")
        return self


class ExcelConfirmRequest(BaseModel):
    items: List[ExcelConfirmItem]


def _load_submission_for_user(submission_id: str, user: AuthenticatedUser) -> Dict[str, Any]:
    """Load a submission and check the caller may access its company code.

    Args:
        submission_id: Submission primary key from the URL.
        user: The authenticated caller.

    Returns:
        The submission with its lines.

    Raises:
        HTTPException: 404 when it does not exist, 403 when its company code is
            outside the caller's scope (a BP of OTHR cannot touch DEMO).
    """
    sub = repo.get_submission_by_id(submission_id)
    if not sub:
        raise HTTPException(404, "Submission not found")
    assert_company_access(user, sub["company_code"])
    return sub


@router.get("/cycles/{cycle}/submission")
def get_cycle_submission(
    cycle: str,
    scope: CompanyScope = Depends(require_company_scope),
) -> Dict[str, Any]:
    """Return the active Business Partner submission sheet for the selected cycle."""
    sub = repo.get_current_submission(cycle, scope.company_code)
    if not sub:
        raise HTTPException(404, f"No submission found for cycle '{cycle}'")
    return enrich_submission(sub)


@router.patch("/submissions/{submission_id}/lines/{currency}")
def edit_submission_line(
    submission_id: str,
    currency: str,
    body: EditLineRequest,
    background_tasks: BackgroundTasks,
    user: AuthenticatedUser = Depends(require_roles(AppRole.BUSINESS_PARTNER)),
) -> Dict[str, Any]:
    """Update one currency's punctual BP forecast with mandatory reason (AI baseline stays immutable)."""
    _load_submission_for_user(submission_id, user)
    try:
        updated = repo.update_submission_line(
            submission_id=submission_id,
            currency=currency,
            bp_value_dc=body.bp_value_dc,
            reason=body.reason,
            edit_source="MODAL",
            actor_user=user.display_name,
            actor_role=user.active_role.value,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    background_tasks.add_task(
        precompute_bp_override_guidance,
        updated["origin_cycle"],
        updated["company_code"],
        [currency.upper()],
    )
    return enrich_submission(updated)


@router.post("/submissions/{submission_id}/lines/{currency}/reset")
def reset_submission_line(
    submission_id: str,
    currency: str,
    user: AuthenticatedUser = Depends(require_roles(AppRole.BUSINESS_PARTNER)),
) -> Dict[str, Any]:
    """Revert one currency line back to its immutable AI baseline."""
    sub = _load_submission_for_user(submission_id, user)
    line = next((ln for ln in sub["lines"] if ln["currency"] == currency.upper()), None)
    if not line:
        raise HTTPException(404, f"Currency {currency} not found")
    try:
        updated = repo.update_submission_line(
            submission_id=submission_id,
            currency=currency,
            bp_value_dc=float(line["ai_baseline_dc"]),
            reason="",
            edit_source="AI_PREFILLED",
            actor_user=user.display_name,
            actor_role=user.active_role.value,
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return enrich_submission(updated)


@router.patch("/submissions/{submission_id}/lines/{currency}/invoices")
def edit_submission_invoices(
    submission_id: str,
    currency: str,
    body: EditInvoicesRequest,
    user: AuthenticatedUser = Depends(require_roles(AppRole.BUSINESS_PARTNER)),
) -> Dict[str, Any]:
    """Set one currency's final expected invoice postings (open item exposure); the cash forecast is not touched.

    Returns 422 when the value differs from the AI invoice forecast without a reason, 409 when
    the submission is not in DRAFT, 404 when the submission or currency does not exist.
    """
    _load_submission_for_user(submission_id, user)
    try:
        updated = repo.update_submission_invoices(
            submission_id=submission_id,
            currency=currency,
            bp_invoices_dc=body.bp_invoices_dc,
            reason=body.reason,
            edit_source="MODAL",
            actor_user=user.display_name,
            actor_role=user.active_role.value,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except repo.ReasonRequiredError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return enrich_submission(updated)


@router.post("/submissions/{submission_id}/lines/{currency}/invoices/reset")
def reset_submission_invoices(
    submission_id: str,
    currency: str,
    user: AuthenticatedUser = Depends(require_roles(AppRole.BUSINESS_PARTNER)),
) -> Dict[str, Any]:
    """Revert one currency's expected invoice postings back to the AI invoice forecast."""
    sub = _load_submission_for_user(submission_id, user)
    line = next((ln for ln in sub["lines"] if ln["currency"] == currency.upper()), None)
    if not line:
        raise HTTPException(404, f"Currency {currency} not found")
    try:
        updated = repo.update_submission_invoices(
            submission_id=submission_id,
            currency=currency,
            bp_invoices_dc=line.get("ai_invoices_dc"),
            reason="",
            edit_source="AI_PREFILLED",
            actor_user=user.display_name,
            actor_role=user.active_role.value,
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return enrich_submission(updated)


@router.get("/submissions/{submission_id}/export-bp-template")
def export_bp_excel_template(
    submission_id: str,
    user: AuthenticatedUser = Depends(require_user),
) -> Response:
    """Download the standard BP forecast Excel template (.xlsx) prefilled with current values."""
    sub = _load_submission_for_user(submission_id, user)
    run = repo.get_latest_run(sub["origin_cycle"], sub["company_code"])
    fc_lines = repo.get_forecast_lines(sub["run_id"], horizon=1)
    xlsx_bytes = build_bp_template_xlsx(run=run or {}, submission=sub, forecast_lines=fc_lines)
    filename = f"AR_Forecast_Template_{sub['company_code']}_{sub['origin_cycle']}_v{sub['version_no']}.xlsx"
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/submissions/{submission_id}/import-preview")
async def import_bp_excel_preview(
    submission_id: str,
    file: UploadFile = File(...),
    user: AuthenticatedUser = Depends(require_roles(AppRole.BUSINESS_PARTNER)),
) -> Dict[str, Any]:
    """Parse an uploaded BP Excel workbook and return modified currency lines for reason entry."""
    sub = _load_submission_for_user(submission_id, user)
    if sub["status"] != "DRAFT":
        raise HTTPException(409, f"Cannot import Excel while submission is in status '{sub['status']}'")
    content = await file.read()
    fc_lines = repo.get_forecast_lines(sub["run_id"], horizon=1)
    try:
        return parse_bp_template_xlsx(file_bytes=content, submission=sub, forecast_lines=fc_lines)
    except Exception as exc:
        raise HTTPException(400, f"Invalid Excel workbook: {exc}") from exc


@router.post("/submissions/{submission_id}/import-confirm")
def import_bp_excel_confirm(
    submission_id: str,
    body: ExcelConfirmRequest,
    background_tasks: BackgroundTasks,
    user: AuthenticatedUser = Depends(require_roles(AppRole.BUSINESS_PARTNER)),
) -> Dict[str, Any]:
    """Apply confirmed Excel edits with mandatory per-line reasoning.

    Each item may carry a cash value (settlement exposure), an invoice-postings value
    (open item exposure), or both. Invoice-posting edits are stored with ``edit_source="EXCEL_IMPORT"``.
    """
    _load_submission_for_user(submission_id, user)
    if not body.items:
        raise HTTPException(400, "No modified lines supplied")
    updated = None
    try:
        for item in body.items:
            if item.bp_value_dc is not None:
                updated = repo.update_submission_line(
                    submission_id=submission_id,
                    currency=item.currency,
                    bp_value_dc=item.bp_value_dc,
                    reason=item.reason,
                    edit_source="EXCEL_IMPORT",
                    actor_user=user.display_name,
                    actor_role=user.active_role.value,
                )
            if item.bp_invoices_dc is not None:
                updated = repo.update_submission_invoices(
                    submission_id=submission_id,
                    currency=item.currency,
                    bp_invoices_dc=item.bp_invoices_dc,
                    reason=item.invoices_reason or item.reason,
                    edit_source="EXCEL_IMPORT",
                    actor_user=user.display_name,
                    actor_role=user.active_role.value,
                )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except repo.ReasonRequiredError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    assert updated is not None
    cash_ccys = [item.currency.upper() for item in body.items if item.bp_value_dc is not None]
    if cash_ccys:
        background_tasks.add_task(
            precompute_bp_override_guidance,
            updated["origin_cycle"],
            updated["company_code"],
            cash_ccys,
        )
    return enrich_submission(updated)


@router.post("/submissions/{submission_id}/submit")
def submit_bp_forecast(
    submission_id: str,
    background_tasks: BackgroundTasks,
    user: AuthenticatedUser = Depends(require_roles(AppRole.BUSINESS_PARTNER)),
) -> Dict[str, Any]:
    """Submit a DRAFT forecast to Hedge Manager consolidation."""
    _load_submission_for_user(submission_id, user)
    try:
        updated = repo.submit_submission(
            submission_id=submission_id,
            actor_user=user.display_name,
            actor_role=user.active_role.value,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    edited_ccys = [ln["currency"] for ln in updated.get("lines", []) if ln.get("is_edited")]
    if edited_ccys:
        background_tasks.add_task(
            precompute_bp_override_guidance,
            updated["origin_cycle"],
            updated["company_code"],
            edited_ccys,
        )
    return enrich_submission(updated)


@router.post("/submissions/{submission_id}/start-revision")
def start_bp_revision(
    submission_id: str,
    user: AuthenticatedUser = Depends(require_roles(AppRole.BUSINESS_PARTNER)),
) -> Dict[str, Any]:
    """Start version v+1 in DRAFT after Hedge Manager requested changes (preserves v intact)."""
    _load_submission_for_user(submission_id, user)
    try:
        created = repo.start_revision(
            submission_id=submission_id,
            actor_user=user.display_name,
            actor_role=user.active_role.value,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return enrich_submission(created)
