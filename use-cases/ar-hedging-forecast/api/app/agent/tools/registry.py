"""Which agent tools each role gets.

This is the single place that decides the tool set of the chat assistant per
role (Business Partner, Hedge Manager, Auditor). The chat runtime of a role
binds only ``tools_for_role(role)`` to the model, so the model never sees the
tools of another role. Each tool also checks the role again when it runs
(``role_tool`` in ``common.py``).

The order of the returned list is stable (sorted by tool name). The tool
definitions are part of the cached prompt prefix, so a stable order keeps the
prompt cache valid between turns and deployments.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, List

from langchain_core.tools import BaseTool

from ...security import AppRole
from . import action_tools, audit_tools, customer_tools, forecast_tools, workflow_tools
from .common import tool_is_write, tool_roles

# Tools of the single-turn AI guidance card (currency drill-down dialog).
# Kept unchanged so the guidance prompts and cached cards keep working.
GUIDANCE_TOOLS: List[BaseTool] = [
    forecast_tools.get_currency_forecast_snapshot,
    forecast_tools.analyze_currency_accuracy_history,
    forecast_tools.analyze_payer_concentration,
    forecast_tools.inspect_bp_submission_and_overrides,
    forecast_tools.get_active_risk_alerts,
    forecast_tools.inspect_sales_plan_and_bank_evidence,
]

# Every tool the chat assistant can use (each one declares its allowed roles).
CHAT_TOOLS: List[BaseTool] = [
    *GUIDANCE_TOOLS,
    forecast_tools.get_cycle_monitoring_summary,
    forecast_tools.get_currency_drilldown,
    customer_tools.find_customers,
    customer_tools.get_customer_profile,
    customer_tools.get_customer_payment_history,
    workflow_tools.get_submission,
    workflow_tools.check_submission_readiness,
    workflow_tools.list_my_notifications,
    workflow_tools.get_consolidation_overview,
    audit_tools.get_accuracy_audit,
    audit_tools.get_model_run_history,
    audit_tools.query_audit_trail,
    audit_tools.get_recalc_job_status,
    action_tools.propose_line_override,
    action_tools.reset_line_to_ai,
    action_tools.submit_forecast,
    action_tools.start_revision,
    action_tools.reply_to_notification,
    action_tools.send_nudge,
    action_tools.approve_submission,
    action_tools.reject_submission,
    action_tools.trigger_recalculate,
    action_tools.open_page,
]

# Names of the tools that change data and therefore need user confirmation.
WRITE_TOOL_NAMES: FrozenSet[str] = frozenset(t.name for t in CHAT_TOOLS if tool_is_write(t))


def build_workbench_tools() -> List[BaseTool]:
    """Return the read-only tools of the single-turn AI guidance card."""
    return list(GUIDANCE_TOOLS)


def tools_for_role(role: AppRole) -> List[BaseTool]:
    """Return the chat assistant tools a role may use, sorted by name.

    Args:
        role: Active role of the caller.

    Returns:
        The tools whose ``role_tool`` declaration includes ``role``.
    """
    allowed = [t for t in CHAT_TOOLS if role in tool_roles(t)]
    return sorted(allowed, key=lambda t: t.name)


def write_tools_for_role(role: AppRole) -> List[str]:
    """Return the sorted names of the write tools a role may use."""
    return sorted(t.name for t in tools_for_role(role) if t.name in WRITE_TOOL_NAMES)


def role_tool_matrix() -> Dict[str, Dict[str, bool]]:
    """Return ``{tool_name: {role: allowed}}`` (used by docs and tests)."""
    return {
        t.name: {role.value: role in tool_roles(t) for role in AppRole}
        for t in sorted(CHAT_TOOLS, key=lambda t: t.name)
    }
