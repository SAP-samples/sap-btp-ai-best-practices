"""Role and company-code scoping of the chat assistant tools.

Checks the two layers that keep each role inside its own data and actions:
1. ``tools_for_role``: which tools the model of each role can see at all.
2. ``role_tool`` / ``agent_company_scope``: what a tool does when it runs for
   a caller whose role or company code is not allowed.

It also runs every new read tool and the main write actions against the
seeded SQLite database (company code DEMO, open cycle 2026-08).

Run with:
    PYTHONPATH=api .venv/bin/python -m pytest tests/unit/test_assistant_scoping.py -q
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.agent.tools import tools_for_role, write_tools_for_role
from app.agent.tools import action_tools, audit_tools, customer_tools, forecast_tools, workflow_tools
from app.authz import agent_company_scope
from app.db import repository as repo
from app.security import AppRole, AuthenticatedUser
from app.services.customer_service import summarize_payment_history
from tests.unit.test_workbench_api import api_client  # noqa: F401  (pytest fixture)

CYCLE = "2026-08"

BP_DEMO = AuthenticatedUser(
    user_id="bp-demo",
    given_name="Pat",
    family_name="Partner",
    roles=(AppRole.BUSINESS_PARTNER,),
    active_role=AppRole.BUSINESS_PARTNER,
    company_codes=("DEMO",),
)
BP_OTHR = AuthenticatedUser(
    user_id="bp-othr",
    roles=(AppRole.BUSINESS_PARTNER,),
    active_role=AppRole.BUSINESS_PARTNER,
    company_codes=("OTHR",),
)
HM = AuthenticatedUser(user_id="hm", roles=(AppRole.HEDGE_MANAGER,), active_role=AppRole.HEDGE_MANAGER)
AUD = AuthenticatedUser(user_id="aud", roles=(AppRole.AUDITOR,), active_role=AppRole.AUDITOR)


def _run(tool, user, args):
    """Invoke a tool as ``user`` and decode its JSON output."""
    with agent_company_scope(user):
        return json.loads(tool.invoke(args))


# ---------------------------------------------------------------------------
# Layer 1: tool sets per role (no database needed)
# ---------------------------------------------------------------------------


def test_each_role_only_gets_its_tools():
    bp = {t.name for t in tools_for_role(AppRole.BUSINESS_PARTNER)}
    hm = {t.name for t in tools_for_role(AppRole.HEDGE_MANAGER)}
    aud = {t.name for t in tools_for_role(AppRole.AUDITOR)}

    # Business Partner: own submission work, no consolidation, audit or HM actions.
    assert {"get_submission", "check_submission_readiness", "propose_line_override", "submit_forecast"} <= bp
    assert not bp & {
        "get_consolidation_overview",
        "get_accuracy_audit",
        "query_audit_trail",
        "approve_submission",
        "reject_submission",
        "send_nudge",
        "trigger_recalculate",
        "inspect_sales_plan_and_bank_evidence",
    }
    # Hedge Manager: consolidation and HM actions, never BP line edits.
    assert {"get_consolidation_overview", "approve_submission", "reject_submission", "send_nudge"} <= hm
    assert not hm & {"propose_line_override", "submit_forecast", "check_submission_readiness"}
    # Auditor: read-only oversight, no write tool and no notifications.
    assert {"get_accuracy_audit", "query_audit_trail", "get_model_run_history"} <= aud
    assert write_tools_for_role(AppRole.AUDITOR) == []
    assert "list_my_notifications" not in aud
    # Lists are sorted (stable prompt prefix for caching).
    for role in AppRole:
        names = [t.name for t in tools_for_role(role)]
        assert names == sorted(names)


def test_describe_action_uses_only_tool_arguments():
    card = action_tools.describe_action(
        "reject_submission",
        {"cycle": CYCLE, "company_code": "demo", "comment": "USD looks too high", "flagged_currencies": ["USD"]},
    )
    assert card["title"] == "Request changes from DEMO"
    assert {"label": "Flagged currencies", "value": "USD"} in card["details"]
    assert action_tools.describe_action("reject_submission", {"company_code": "DEMO"})["tool"] == "reject_submission"


def test_summarize_payment_history_measures_against_the_due_date():
    # Synthetic rows (test data): two USD invoices with 30-day terms, one without a posting date.
    rows = [
        {"currency": "USD", "posting_date": "2026-01-01", "clearing_date": "2026-01-31", "amount_dc": 100.0,
         "document_date": "2026-01-01", "due_date": "2026-01-31"},
        {"currency": "USD", "posting_date": "20260201", "clearing_date": "20260320", "amount_dc": 300.0,
         "document_date": "20260201", "due_date": "20260303"},
        {"currency": "USD", "posting_date": None, "clearing_date": "2026-03-20", "amount_dc": 5.0},
    ]
    summary = summarize_payment_history(rows)
    usd = summary["by_currency"][0]
    assert summary["invoices"] == 2  # the row without posting date is skipped
    assert "due date" in summary["measured_against"]
    assert usd["median_days_vs_due"] == 8.5  # 0 and 17 days after the due date
    assert usd["amount_weighted_median_days_vs_due"] == 17  # the 300 invoice carries most amount
    assert usd["paid_by_due_date_share_pct"] == 50.0
    assert usd["paid_by_due_date_amount_share_pct"] == 25.0  # 100 of 400
    assert usd["avg_days_late_when_late"] == 17.0
    assert usd["median_term_days"] == 30
    assert usd["median_days_to_pay"] == 38.5  # secondary figure from the posting date
    assert usd["amount_weighted_days_to_pay"] == 42.8  # (30*100 + 47*300) / 400 = 42.75


# ---------------------------------------------------------------------------
# Layer 2: guards at run time (seeded SQLite database)
# ---------------------------------------------------------------------------


def test_tool_refuses_a_role_that_may_not_use_it(api_client: TestClient):  # noqa: F811
    refused = _run(workflow_tools.get_consolidation_overview, BP_DEMO, {"cycle": CYCLE})
    assert "may not use this tool" in refused["error"]

    refused = _run(action_tools.approve_submission, AUD, {"cycle": CYCLE, "company_code": "DEMO"})
    assert "may not use this tool" in refused["error"]

    # Sales-org plan rows have no company code: Business Partners are refused.
    refused = _run(forecast_tools.inspect_sales_plan_and_bank_evidence, BP_DEMO, {"cycle": CYCLE, "currency": "USD"})
    assert "may not use this tool" in refused["error"]


def test_write_tool_needs_a_signed_in_caller(api_client: TestClient):  # noqa: F811
    # No agent_company_scope -> background context (no user).
    result = json.loads(
        action_tools.submit_forecast.invoke({"cycle": CYCLE})
    )
    assert "signed-in user" in result["error"]


def test_business_partner_cannot_read_another_company_code(api_client: TestClient):  # noqa: F811
    args = {"cycle": CYCLE, "currency": "USD", "company_code": "DEMO"}
    for tool in (customer_tools.find_customers, forecast_tools.get_currency_drilldown):
        refused = _run(tool, BP_OTHR, args)
        assert "outside the user's scope" in refused["error"]
    refused = _run(workflow_tools.get_submission, BP_OTHR, {"cycle": CYCLE, "company_code": "DEMO"})
    assert "outside the user's scope" in refused["error"]


def test_read_tools_return_the_screen_figures(api_client: TestClient):  # noqa: F811
    summary = _run(forecast_tools.get_cycle_monitoring_summary, HM, {"cycle": CYCLE})
    assert summary["company_code"] == "DEMO"
    assert summary["submission_status"] == "DRAFT"
    assert summary["kpis"]["next_month_ai_eur"] > 0
    screen = api_client.get(f"/api/cycles/{CYCLE}/monitoring", headers={"X-Demo-Role": "hedge_manager"}).json()
    assert summary["kpis"] == screen["kpis"]

    hm_dd = _run(forecast_tools.get_currency_drilldown, HM, {"cycle": CYCLE, "currency": "USD"})
    bp_dd = _run(forecast_tools.get_currency_drilldown, BP_DEMO, {"cycle": CYCLE, "currency": "USD"})
    assert len(hm_dd["components"]) == 4
    assert "sales_org_plan_detail" in hm_dd
    assert "sales_org_plan_detail" not in bp_dd  # no company code on sales-org rows

    customers = _run(customer_tools.find_customers, BP_DEMO, {"cycle": CYCLE, "currency": "USD"})
    assert customers["company_code"] == "DEMO"
    if customers["accounts"]:
        account = customers["accounts"][0]["account_id"]
        profile = _run(customer_tools.get_customer_profile, BP_DEMO, {"cycle": CYCLE, "account_id": account})
        assert profile["found"] is True
        assert all(r["company_code"] == "DEMO" for r in profile["by_currency"])
    history = _run(customer_tools.get_customer_payment_history, HM, {"cycle": CYCLE, "account_id": "0000000001"})
    assert history["invoices"] == 0  # the source AR table is not part of the SQLite seed
    assert history["cleared_to"] <= "2026-08-31"  # never after the open cycle cut-off

    sub = _run(workflow_tools.get_submission, BP_DEMO, {"cycle": CYCLE})
    assert sub["company_code"] == "DEMO" and sub["status"] == "DRAFT"
    ready = _run(workflow_tools.check_submission_readiness, BP_DEMO, {"cycle": CYCLE})
    assert ready["can_submit"] is True

    overview = _run(workflow_tools.get_consolidation_overview, AUD, {"cycle": CYCLE})
    assert overview["total_entities"] >= 1
    accuracy = _run(audit_tools.get_accuracy_audit, AUD, {})
    assert "ai_metrics" in accuracy
    runs = _run(audit_tools.get_model_run_history, AUD, {"limit": 3})
    assert len(runs["runs"]) <= 3
    trail = _run(audit_tools.query_audit_trail, HM, {"limit": 5})
    assert trail["total"] >= 1


def test_confirmed_actions_change_data_and_are_audited(api_client: TestClient):  # noqa: F811
    sub = _run(workflow_tools.get_submission, BP_DEMO, {"cycle": CYCLE})
    usd = next(ln for ln in sub["lines"] if ln["currency"] == "USD")
    new_value = round(usd["ai_baseline_dc"] * 0.9, 2)

    edited = _run(
        action_tools.propose_line_override,
        BP_DEMO,
        {"cycle": CYCLE, "currency": "USD", "new_value_dc": new_value, "reason": "Large customer delays payment"},
    )
    line = next(ln for ln in edited["submission"]["lines"] if ln["currency"] == "USD")
    assert line["is_edited"] is True and line["edit_source"] == "ASSISTANT"
    assert line["bp_value_dc"] == new_value

    # A too-short reason is refused by the tool, like the API (min 5 characters).
    short = _run(
        action_tools.propose_line_override,
        BP_DEMO,
        {"cycle": CYCLE, "currency": "USD", "new_value_dc": 1.0, "reason": "no"},
    )
    assert "between 5 and 1000" in short["error"]

    submitted = _run(action_tools.submit_forecast, BP_DEMO, {"cycle": CYCLE})
    assert submitted["status"] == "SUBMITTED"
    # A second submit is refused by the repository workflow guard.
    again = _run(action_tools.submit_forecast, BP_DEMO, {"cycle": CYCLE})
    assert "error" in again

    approved = _run(action_tools.approve_submission, HM, {"cycle": CYCLE, "company_code": "DEMO"})
    assert approved["result"] == "Forecast approved"

    events = repo.list_audit_log(action="ASSISTANT_ACTION_CONFIRMED")
    tools_logged = {json.loads(e["payload_json"])["tool"] for e in events}
    assert {"propose_line_override", "submit_forecast", "approve_submission"} <= tools_logged


def test_open_page_only_offers_pages_of_the_role(api_client: TestClient):  # noqa: F811
    ok = _run(action_tools.open_page, HM, {"page": "consolidation", "company_code": "demo"})
    assert ok["client_action"] == {"type": "navigate", "path": "/hm/consolidation/DEMO"}
    refused = _run(action_tools.open_page, AUD, {"page": "submission"})
    assert "not available" in refused["error"]
    assert _run(action_tools.open_page, BP_DEMO, {"page": "submission"})["client_action"]["path"] == "/bp/submission"
