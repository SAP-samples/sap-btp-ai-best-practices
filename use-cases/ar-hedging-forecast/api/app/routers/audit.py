"""Auditor read-only oversight, AI-vs-BP accuracy evaluation, model runs, and immutable audit trail."""

from __future__ import annotations

import csv
import io
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Query, Response

from ..db import repository as repo
from ..security import AppRole, AuthenticatedUser, require_roles
from ..services.audit_service import (
    build_runs_and_integrity,
    compute_audit_accuracy_payload,
    list_audit_trail,
)
from ..services.excel_service import build_audit_overrides_xlsx

router = APIRouter(prefix="/api/audit", tags=["audit"])


@router.get("/accuracy")
def get_auditor_accuracy(
    currency: str = Query("ALL_FX"),
    horizon: int = Query(1, ge=1, le=4),
    user: AuthenticatedUser = Depends(require_roles(AppRole.AUDITOR, AppRole.HEDGE_MANAGER)),
) -> Dict[str, Any]:
    return compute_audit_accuracy_payload(currency=currency, horizon=horizon)


@router.get("/accuracy/export.xlsx")
def export_auditor_overrides_xlsx(
    currency: str = Query("ALL_FX"),
    horizon: int = Query(1, ge=1, le=4),
    user: AuthenticatedUser = Depends(require_roles(AppRole.AUDITOR, AppRole.HEDGE_MANAGER)),
) -> Response:
    """Download Override & Deviation Evaluations + Accuracy Summary as Excel (.xlsx)."""
    payload = compute_audit_accuracy_payload(currency=currency, horizon=horizon)
    xlsx_bytes = build_audit_overrides_xlsx(payload)
    filename = f"Override_Evaluations_{currency}_H{horizon}.xlsx"
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/runs")
def get_runs_and_integrity(
    user: AuthenticatedUser = Depends(require_roles(AppRole.AUDITOR, AppRole.HEDGE_MANAGER)),
) -> Dict[str, Any]:
    """Return model run history, data integrity checks, and bank-evidence table."""
    return build_runs_and_integrity()


@router.get("/trail")
def get_audit_trail(
    cycle: Optional[str] = Query(default=None),
    role: Optional[str] = Query(default=None),
    action: Optional[str] = Query(default=None),
    user: AuthenticatedUser = Depends(require_roles(AppRole.AUDITOR, AppRole.HEDGE_MANAGER)),
) -> Dict[str, Any]:
    """Return immutable audit log entries with optional filters."""
    return list_audit_trail(cycle=cycle, role=role, action=action)


@router.get("/trail/export.csv")
def export_audit_trail_csv(
    cycle: Optional[str] = Query(default=None),
    user: AuthenticatedUser = Depends(require_roles(AppRole.AUDITOR, AppRole.HEDGE_MANAGER)),
) -> Response:
    """Download immutable audit trail as CSV."""
    events = repo.list_audit_log(origin_cycle=cycle, limit=1000)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "audit_id",
            "created_at",
            "origin_cycle",
            "company_code",
            "actor_user",
            "actor_role",
            "action",
            "entity_type",
            "entity_id",
            "payload_json",
        ]
    )
    for e in events:
        writer.writerow(
            [
                e["audit_id"],
                e["created_at"],
                e["origin_cycle"],
                e["company_code"],
                e["actor_user"],
                e["actor_role"],
                e["action"],
                e["entity_type"],
                e["entity_id"],
                e["payload_json"],
            ]
        )
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="AR_Forecast_Audit_Trail.csv"'},
    )
