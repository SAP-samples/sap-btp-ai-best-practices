"""SAP HANA tools of the AR Cash Forecast agent, grouped by topic.

Modules:
* ``forecast_tools``: forecast snapshot, accuracy, payer concentration,
  BP overrides, risk alerts, sales plan / bank evidence, monitoring, drill-down.
* ``customer_tools``: customer accounts, profile and payment history.
* ``workflow_tools``: submissions, submit readiness, notifications, consolidation.
* ``audit_tools``: accuracy audit, model runs, audit trail, recalculation jobs.
* ``action_tools``: write actions (need user confirmation) and page navigation.
* ``registry``: which tools each role gets (``tools_for_role``).
* ``common``: JSON helpers and the ``role_tool`` guard.

The names below are re-exported so existing imports such as
``from app.agent.tools import get_currency_forecast_snapshot`` keep working.
"""

from .forecast_tools import (
    analyze_currency_accuracy_history,
    analyze_payer_concentration,
    get_active_risk_alerts,
    get_currency_drilldown,
    get_currency_forecast_snapshot,
    get_cycle_monitoring_summary,
    inspect_bp_submission_and_overrides,
    inspect_sales_plan_and_bank_evidence,
)
from .registry import (
    CHAT_TOOLS,
    WRITE_TOOL_NAMES,
    build_workbench_tools,
    role_tool_matrix,
    tools_for_role,
    write_tools_for_role,
)

__all__ = [
    "CHAT_TOOLS",
    "WRITE_TOOL_NAMES",
    "analyze_currency_accuracy_history",
    "analyze_payer_concentration",
    "build_workbench_tools",
    "get_active_risk_alerts",
    "get_currency_drilldown",
    "get_currency_forecast_snapshot",
    "get_cycle_monitoring_summary",
    "inspect_bp_submission_and_overrides",
    "inspect_sales_plan_and_bank_evidence",
    "role_tool_matrix",
    "tools_for_role",
    "write_tools_for_role",
]
