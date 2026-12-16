"""Write actions and page navigation for the chat assistant.

Every write tool here is listed in the chat runtime's ``approvals.tools``.
The LangGraph runtime therefore never runs it directly: when the model
proposes one, the turn stops, the UI shows a confirmation card built by
``describe_action`` (from the tool arguments, not from model text), and the
tool only runs after the user clicks "Confirm".

Each tool then calls the same repository function as the matching API route,
so the workflow guards (e.g. "only a DRAFT can be edited") and the audit log
are identical. An extra ``ASSISTANT_ACTION_CONFIRMED`` audit event records
that the change came through the assistant.

``open_page`` is not a write: it returns a navigation request that the UI
executes, limited to the pages of the caller's role.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Literal, Optional

from langchain_core.tools import tool

from ...authz import allowed_company_codes, current_agent_caller, scoped_tool_company_code
from ...db import repository as repo
from ...forecasting.recalibrate import run_recalibrate
from ...security import AppRole, AuthenticatedUser
from ...services.submission_service import enrich_submission
from .common import BP_AND_HM, BP_ONLY, HM_ONLY, READ_ALL, error_out, json_out, role_tool
from .workflow_tools import compact_submission, load_scoped_submission

# Edit source written on submission lines changed through the assistant, so
# Auditors can tell them apart from screen (MODAL) and Excel edits.
ASSISTANT_EDIT_SOURCE = "ASSISTANT"


def _caller() -> AuthenticatedUser:
    """Return the signed-in caller (write tools always have one, see role_tool)."""
    caller = current_agent_caller()
    if caller is None:  # pragma: no cover - role_tool(write=True) already refuses this
        raise PermissionError("This action needs a signed-in user")
    return caller


def _audit(cycle: str, company_code: str, tool_name: str, arguments: Dict[str, Any]) -> None:
    """Record that the user confirmed an assistant action (see module docstring)."""
    caller = _caller()
    repo.record_assistant_action(
        origin_cycle=cycle or "-",
        company_code=company_code or "*",
        actor_user=caller.display_name,
        actor_role=caller.active_role.value,
        tool_name=tool_name,
        arguments=arguments,
        outcome="EXECUTED",
    )


def _schedule_bp_guidance(cycle: str, company_code: str, currencies: List[str]) -> None:
    """Refresh the Hedge Manager's AI guidance for edited currencies (background).

    Imported lazily: ``ai_guidance_service`` imports this tools package.
    """
    from ...services.ai_guidance_service import trigger_bp_override_precompute_from_thread

    trigger_bp_override_precompute_from_thread(cycle, company_code, currencies)


def _schedule_alert_guidance(cycle: str, company_code: str) -> None:
    """Refresh the alert AI guidance after a recalculation (background, lazy import)."""
    from ...services.ai_guidance_service import trigger_cycle_alerts_precompute_from_thread

    trigger_cycle_alerts_precompute_from_thread(cycle, company_code)


def _check_text(value: str, field: str, minimum: int, maximum: int) -> str:
    """Validate a free-text argument with the same limits as the API models."""
    text = (value or "").strip()
    if not minimum <= len(text) <= maximum:
        raise ValueError(f"The {field} must have between {minimum} and {maximum} characters")
    return text


# ---------------------------------------------------------------------------
# Business Partner actions
# ---------------------------------------------------------------------------


@tool
@role_tool(BP_ONLY, write=True)
def propose_line_override(
    cycle: str,
    currency: str,
    new_value_dc: float,
    reason: str,
    company_code: Optional[str] = None,
) -> str:
    """Change the Business Partner forecast value of one currency line (in document currency) with a mandatory written reason. Needs user confirmation. Only possible while the submission is a DRAFT."""
    reason = _check_text(reason, "reason", 5, 1000)
    if new_value_dc < 0:
        raise ValueError("The forecast value cannot be negative")
    sub = load_scoped_submission(cycle, company_code)
    updated = repo.update_submission_line(
        submission_id=sub["submission_id"],
        currency=currency,
        bp_value_dc=float(new_value_dc),
        reason=reason,
        edit_source=ASSISTANT_EDIT_SOURCE,
        actor_user=_caller().display_name,
        actor_role=_caller().active_role.value,
    )
    _audit(cycle, updated["company_code"], "propose_line_override",
           {"currency": currency.upper(), "new_value_dc": new_value_dc, "reason": reason})
    _schedule_bp_guidance(cycle, updated["company_code"], [currency.upper()])
    return json_out({"result": "Line updated", "submission": compact_submission(enrich_submission(updated))})


@tool
@role_tool(BP_ONLY, write=True)
def reset_line_to_ai(cycle: str, currency: str, company_code: Optional[str] = None) -> str:
    """Reset one currency line back to the AI forecast value (removes the Business Partner change and its reason). Needs user confirmation. Only possible while the submission is a DRAFT."""
    sub = load_scoped_submission(cycle, company_code)
    line = next((ln for ln in sub["lines"] if ln["currency"] == currency.upper()), None)
    if line is None:
        raise KeyError(f"Currency {currency.upper()} not found in the submission")
    updated = repo.update_submission_line(
        submission_id=sub["submission_id"],
        currency=currency,
        bp_value_dc=float(line["ai_baseline_dc"]),
        reason="",
        edit_source="AI_PREFILLED",
        actor_user=_caller().display_name,
        actor_role=_caller().active_role.value,
    )
    _audit(cycle, updated["company_code"], "reset_line_to_ai", {"currency": currency.upper()})
    return json_out({"result": "Line reset to AI", "submission": compact_submission(enrich_submission(updated))})


@tool
@role_tool(BP_ONLY, write=True)
def submit_forecast(cycle: str, company_code: Optional[str] = None) -> str:
    """Submit the Business Partner's DRAFT forecast to the Hedge Manager for review. Needs user confirmation. Every changed line must have a written reason."""
    sub = load_scoped_submission(cycle, company_code)
    updated = repo.submit_submission(
        submission_id=sub["submission_id"],
        actor_user=_caller().display_name,
        actor_role=_caller().active_role.value,
    )
    _audit(cycle, updated["company_code"], "submit_forecast", {})
    edited = [ln["currency"] for ln in updated.get("lines", []) if ln.get("is_edited")]
    _schedule_bp_guidance(cycle, updated["company_code"], edited)
    return json_out({"result": "Forecast submitted", "status": updated["status"], "version_no": updated["version_no"]})


@tool
@role_tool(BP_ONLY, write=True)
def start_revision(cycle: str, company_code: Optional[str] = None) -> str:
    """Start a new DRAFT version after the Hedge Manager requested changes (the previous version stays unchanged in the history). Needs user confirmation."""
    sub = load_scoped_submission(cycle, company_code)
    created = repo.start_revision(
        submission_id=sub["submission_id"],
        actor_user=_caller().display_name,
        actor_role=_caller().active_role.value,
    )
    _audit(cycle, created["company_code"], "start_revision", {})
    return json_out({"result": "New revision started", "status": created["status"], "version_no": created["version_no"]})


# ---------------------------------------------------------------------------
# Shared Business Partner / Hedge Manager actions
# ---------------------------------------------------------------------------


@tool
@role_tool(BP_AND_HM, write=True)
def reply_to_notification(notification_id: str, reply_text: str) -> str:
    """Reply to one in-app notification (for example a Hedge Manager reminder) and mark it as read. Needs user confirmation."""
    reply_text = _check_text(reply_text, "reply", 1, 1500)
    caller = _caller()
    result = repo.mark_notification_read(
        notification_id,
        user_id=caller.user_id,
        actor_user=caller.display_name,
        actor_role=caller.active_role.value,
        company_codes=allowed_company_codes(caller),
        reply_text=reply_text,
    )
    _audit(result.get("origin_cycle", "-"), result.get("company_code", "*"), "reply_to_notification",
           {"notification_id": notification_id, "reply_text": reply_text})
    return json_out({"result": "Reply sent", "notification_id": notification_id})


# ---------------------------------------------------------------------------
# Hedge Manager actions
# ---------------------------------------------------------------------------


def _entity_submission_id(cycle: str, company_code: str) -> Dict[str, Any]:
    """Return the current submission of an entity (Hedge Manager: global scope)."""
    return load_scoped_submission(cycle, company_code)


@tool
@role_tool(HM_ONLY, write=True)
def send_nudge(cycle: str, company_code: str, message: str) -> str:
    """Send an in-app reminder to the Business Partners of one entity (company code) for a cycle. Needs user confirmation."""
    message = _check_text(message, "message", 5, 1500)
    caller = _caller()
    code = company_code.strip().upper()
    sub = repo.get_current_submission(cycle, code)
    result = repo.create_nudge(
        origin_cycle=cycle,
        company_code=code,
        message=message,
        actor_user=caller.display_name,
        actor_role=caller.active_role.value,
        submission_id=sub["submission_id"] if sub else None,
    )
    _audit(cycle, code, "send_nudge", {"company_code": code, "message": message})
    return json_out({"result": "Reminder sent", "notification_id": result.get("notification_id")})


@tool
@role_tool(HM_ONLY, write=True)
def approve_submission(cycle: str, company_code: str) -> str:
    """Approve the SUBMITTED forecast of one entity and freeze the Treasury hand-off snapshot. Needs user confirmation."""
    sub = _entity_submission_id(cycle, company_code)
    caller = _caller()
    approval = repo.approve_submission(
        submission_id=sub["submission_id"],
        actor_user=caller.display_name,
        actor_role=caller.active_role.value,
    )
    _audit(cycle, sub["company_code"], "approve_submission", {"company_code": sub["company_code"]})
    return json_out(
        {
            "result": "Forecast approved",
            "company_code": sub["company_code"],
            "approval_status": approval.get("status") if isinstance(approval, dict) else None,
            "next_step": "Export the Treasury hand-off file from the Consolidation & Approval screen.",
        }
    )


@tool
@role_tool(HM_ONLY, write=True)
def reject_submission(
    cycle: str,
    company_code: str,
    comment: str,
    flagged_currencies: Optional[List[str]] = None,
) -> str:
    """Send the SUBMITTED forecast of one entity back to its Business Partner with a mandatory comment and optional flagged currencies (status becomes CHANGES_REQUESTED). Needs user confirmation."""
    comment = _check_text(comment, "comment", 5, 2000)
    flagged = [c.strip().upper() for c in (flagged_currencies or []) if c.strip()]
    sub = _entity_submission_id(cycle, company_code)
    caller = _caller()
    updated = repo.reject_submission(
        submission_id=sub["submission_id"],
        comment=comment,
        flagged_currencies=flagged,
        actor_user=caller.display_name,
        actor_role=caller.active_role.value,
    )
    _audit(cycle, sub["company_code"], "reject_submission",
           {"company_code": sub["company_code"], "comment": comment, "flagged_currencies": flagged})
    return json_out({"result": "Changes requested", "company_code": sub["company_code"], "status": updated["status"]})


@tool
@role_tool(HM_ONLY, write=True)
def trigger_recalculate(cycle: str, company_code: Optional[str] = None) -> str:
    """Recompute the P10-P90 ranges of the AI forecast of one cycle and entity (quick recalculation, same forecast and same sales plan method). Needs user confirmation. Edited Business Partner values are kept."""
    caller = _caller()
    run = repo.get_latest_run(cycle, scoped_tool_company_code(company_code))
    if not run:
        raise KeyError(f"Forecast cycle '{cycle}' not found")
    code = run["company_code"]
    result = run_recalibrate(
        origin_cycle=cycle,
        company_code=code,
        variant=run["variant"],
        actor_user=caller.display_name,
        actor_role=caller.active_role.value,
    )
    _audit(cycle, code, "trigger_recalculate", {"company_code": code, "mode": "recalibrate"})
    _schedule_alert_guidance(cycle, code)
    return json_out({"result": "Forecast recalibrated", "company_code": code, "run_id": result.get("run_id")})


# ---------------------------------------------------------------------------
# Navigation (client action, not a write)
# ---------------------------------------------------------------------------

PageKey = Literal[
    "submission",
    "monitoring",
    "notifications",
    "consolidation",
    "oversight",
    "audit_trail",
]

# Page key -> route per role. Same routes as ui/src/routes.tsx.
ROLE_PAGES: Dict[AppRole, Dict[str, str]] = {
    AppRole.BUSINESS_PARTNER: {
        "submission": "/bp/submission",
        "monitoring": "/bp/monitoring",
        "notifications": "/bp/notifications",
    },
    AppRole.HEDGE_MANAGER: {
        "monitoring": "/hm/monitoring",
        "consolidation": "/hm/consolidation",
        "notifications": "/hm/notifications",
    },
    AppRole.AUDITOR: {
        "oversight": "/auditor/oversight",
        "audit_trail": "/auditor/audit",
    },
}


@tool
@role_tool(READ_ALL)
def open_page(page: PageKey, company_code: Optional[str] = None) -> str:
    """Open a screen of the workbench for the user. Pages per role: Business Partner = submission, monitoring, notifications; Hedge Manager = monitoring, consolidation (optionally one entity with company_code), notifications; Auditor = oversight, audit_trail."""
    caller = current_agent_caller()
    if caller is None:
        return error_out("Navigation needs a signed-in user")
    pages = ROLE_PAGES.get(caller.active_role, {})
    path = pages.get(page)
    if path is None:
        return error_out(
            f"The page '{page}' is not available for the role {caller.active_role.value}",
            f"Available pages: {', '.join(sorted(pages))}",
        )
    if page == "consolidation" and company_code:
        path = f"{path}/{company_code.strip().upper()}"
    return json_out({"client_action": {"type": "navigate", "path": path}, "result": f"Opening {path}"})


# ---------------------------------------------------------------------------
# Confirmation card text (deterministic, built from the tool arguments)
# ---------------------------------------------------------------------------


def _fmt_amount(value: Any) -> str:
    try:
        return f"{float(value):,.2f}"
    except (TypeError, ValueError):
        return str(value)


_DESCRIBERS: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "propose_line_override": lambda a: {
        "title": f"Change the {str(a.get('currency', '')).upper()} forecast",
        "details": [
            ("Cycle", a.get("cycle")),
            ("Company code", a.get("company_code") or "your entity"),
            ("New value (document currency)", _fmt_amount(a.get("new_value_dc"))),
            ("Reason", a.get("reason")),
        ],
    },
    "reset_line_to_ai": lambda a: {
        "title": f"Reset the {str(a.get('currency', '')).upper()} line to the AI forecast",
        "details": [("Cycle", a.get("cycle")), ("Company code", a.get("company_code") or "your entity")],
    },
    "submit_forecast": lambda a: {
        "title": "Submit the forecast to the Hedge Manager",
        "details": [("Cycle", a.get("cycle")), ("Company code", a.get("company_code") or "your entity")],
    },
    "start_revision": lambda a: {
        "title": "Start a new revision of the forecast",
        "details": [("Cycle", a.get("cycle")), ("Company code", a.get("company_code") or "your entity")],
    },
    "reply_to_notification": lambda a: {
        "title": "Reply to a notification",
        "details": [("Notification", a.get("notification_id")), ("Reply", a.get("reply_text"))],
    },
    "send_nudge": lambda a: {
        "title": f"Send a reminder to the Business Partners of {str(a.get('company_code', '')).upper()}",
        "details": [("Cycle", a.get("cycle")), ("Message", a.get("message"))],
    },
    "approve_submission": lambda a: {
        "title": f"Approve the forecast of {str(a.get('company_code', '')).upper()}",
        "details": [("Cycle", a.get("cycle"))],
    },
    "reject_submission": lambda a: {
        "title": f"Request changes from {str(a.get('company_code', '')).upper()}",
        "details": [
            ("Cycle", a.get("cycle")),
            ("Comment", a.get("comment")),
            ("Flagged currencies", ", ".join(a.get("flagged_currencies") or []) or "none"),
        ],
    },
    "trigger_recalculate": lambda a: {
        "title": "Recalibrate the AI forecast",
        "details": [("Cycle", a.get("cycle")), ("Company code", a.get("company_code") or "default entity")],
    },
}


def describe_action(tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Build the confirmation card of a proposed write action.

    The card text comes only from the tool name and its arguments, so a
    manipulated model answer cannot change what the user is asked to confirm.

    Args:
        tool_name: Name of the proposed write tool.
        arguments: Arguments proposed by the model.

    Returns:
        ``{"tool": str, "title": str, "details": [{"label", "value"}]}``.
    """
    describer = _DESCRIBERS.get(tool_name)
    if describer is None:
        card = {"title": f"Run {tool_name}", "details": [(k, v) for k, v in sorted(arguments.items())]}
    else:
        card = describer(arguments)
    return {
        "tool": tool_name,
        "title": card["title"],
        "details": [
            {"label": label, "value": "" if value is None else str(value)}
            for label, value in card["details"]
        ],
    }
