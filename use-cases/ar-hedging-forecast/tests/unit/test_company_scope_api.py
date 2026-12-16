"""Company-code scope enforced by the API routers and the AI agent tools.

The seeded SQLite fixture only contains company code DEMO. A Business Partner
restricted to OTHR (``DEFAULT_COMPANY_CODES`` in the public demo mode) must not
see or change anything of DEMO, while a BP of both codes can switch with the
``X-Company-Code`` header.

Run with:
    PYTHONPATH=api .venv/bin/python -m pytest tests/unit/test_company_scope_api.py -q
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.agent.tools import get_currency_forecast_snapshot
from app.authz import agent_company_scope
from app.security import AppRole, AuthenticatedUser
from tests.unit.test_workbench_api import api_client  # noqa: F401  (pytest fixture)

BP_HEADERS = {"X-Demo-Role": "business_partner"}
HM_HEADERS = {"X-Demo-Role": "hedge_manager"}


def _active_demo_submission(client: TestClient) -> tuple[str, str]:
    """Return (cycle, submission_id) of the active DEMO cycle, read as HM."""
    cycle = client.get("/api/cycles", headers=HM_HEADERS).json()["default_cycle"]
    sub = client.get(f"/api/cycles/{cycle}/submission", headers=HM_HEADERS).json()
    assert sub["company_code"] == "DEMO"
    return cycle, sub["submission_id"]


def test_bp_of_another_company_code_is_isolated(api_client: TestClient, monkeypatch):  # noqa: F811
    cycle, sub_id = _active_demo_submission(api_client)
    monkeypatch.setenv("DEFAULT_COMPANY_CODES", "OTHR")

    me = api_client.get("/api/me", headers=BP_HEADERS).json()
    assert me["company_codes"] == ["OTHR"]

    # Nothing of DEMO is listed or readable.
    assert api_client.get("/api/cycles", headers=BP_HEADERS).json()["cycles"] == []
    assert api_client.get(f"/api/cycles/{cycle}/monitoring", headers=BP_HEADERS).status_code == 404
    assert api_client.get(f"/api/cycles/{cycle}/submission", headers=BP_HEADERS).status_code == 404

    # Asking for DEMO explicitly is forbidden.
    forbidden = api_client.get(
        f"/api/cycles/{cycle}/monitoring", headers={**BP_HEADERS, "X-Company-Code": "DEMO"}
    )
    assert forbidden.status_code == 403

    # Every submission action by ID is refused, even with a known ID.
    edit = api_client.patch(
        f"/api/submissions/{sub_id}/lines/USD",
        json={"bp_value_dc": 1.0, "reason": "Cross-company attempt"},
        headers=BP_HEADERS,
    )
    assert edit.status_code == 403
    assert api_client.post(f"/api/submissions/{sub_id}/lines/USD/reset", headers=BP_HEADERS).status_code == 403
    assert api_client.get(f"/api/submissions/{sub_id}/export-bp-template", headers=BP_HEADERS).status_code == 403
    assert api_client.post(f"/api/submissions/{sub_id}/submit", headers=BP_HEADERS).status_code == 403
    assert api_client.post(f"/api/submissions/{sub_id}/start-revision", headers=BP_HEADERS).status_code == 403
    confirm = api_client.post(
        f"/api/submissions/{sub_id}/import-confirm",
        json={"items": [{"currency": "USD", "bp_value_dc": 1.0, "reason": "Cross-company attempt"}]},
        headers=BP_HEADERS,
    )
    assert confirm.status_code == 403

    # The DEMO submission is untouched.
    after = api_client.get(f"/api/cycles/{cycle}/submission", headers=HM_HEADERS).json()
    assert after["status"] == "DRAFT"


def test_bp_with_several_company_codes_switches_with_header(api_client: TestClient, monkeypatch):  # noqa: F811
    cycle, _ = _active_demo_submission(api_client)
    monkeypatch.setenv("DEFAULT_COMPANY_CODES", "OTHR,DEMO")

    assert api_client.get("/api/me", headers=BP_HEADERS).json()["company_codes"] == ["OTHR", "DEMO"]

    # Without header the first code (OTHR, no data) is used.
    assert api_client.get(f"/api/cycles/{cycle}/monitoring", headers=BP_HEADERS).status_code == 404

    selected = {**BP_HEADERS, "X-Company-Code": "demo"}
    mon = api_client.get(f"/api/cycles/{cycle}/monitoring", headers=selected)
    assert mon.status_code == 200
    assert mon.json()["run"]["company_code"] == "DEMO"
    assert api_client.get(f"/api/cycles/{cycle}/submission", headers=selected).status_code == 200

    # A code that is not assigned is refused.
    other = {**BP_HEADERS, "X-Company-Code": "NL99"}
    assert api_client.get(f"/api/cycles/{cycle}/monitoring", headers=other).status_code == 403


def test_agent_tool_refuses_out_of_scope_company_code(api_client: TestClient):  # noqa: F811
    cycle, _ = _active_demo_submission(api_client)
    bp_othr = AuthenticatedUser(
        user_id="bp-othr",
        roles=(AppRole.BUSINESS_PARTNER,),
        active_role=AppRole.BUSINESS_PARTNER,
        company_codes=("OTHR",),
    )
    hm = AuthenticatedUser(
        user_id="hm", roles=(AppRole.HEDGE_MANAGER,), active_role=AppRole.HEDGE_MANAGER
    )
    args = {"cycle": cycle, "currency": "USD", "company_code": "DEMO"}

    with agent_company_scope(bp_othr):
        refused = json.loads(get_currency_forecast_snapshot.invoke(args))
        # No company code from the model -> defaults to OTHR, which has no run.
        defaulted = json.loads(get_currency_forecast_snapshot.invoke({"cycle": cycle, "currency": "USD"}))
    assert "outside the user's scope" in refused["error"]
    assert "not found" in defaulted["error"]

    with agent_company_scope(hm):
        allowed = json.loads(get_currency_forecast_snapshot.invoke(args))
    assert "error" not in allowed
    assert allowed["company_code"] == "DEMO"
