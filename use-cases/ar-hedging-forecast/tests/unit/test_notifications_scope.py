"""Notification routing: company-code scope and per-user read status.

Scenario: a Hedge Manager (HM) sends a reminder for DEMO. Two Business Partners
(BP) cover DEMO and one BP covers OTHR. Only the DEMO BPs see it, each one has
their own read state, and both replies reach the HM.

The repository is called directly for the multi-user part because the public
demo mode has a single demo identity per role.

Run with:
    PYTHONPATH=api .venv/bin/python -m pytest tests/unit/test_notifications_scope.py -q
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.db import repository as repo
from tests.unit.test_workbench_api import api_client  # noqa: F401  (pytest fixture)

BP_HEADERS = {"X-Demo-Role": "business_partner"}
HM_HEADERS = {"X-Demo-Role": "hedge_manager"}


def _send_nudge(client: TestClient, company_code: str = "DEMO"):
    cycle = client.get("/api/cycles", headers=HM_HEADERS).json()["default_cycle"]
    return cycle, client.post(
        "/api/notifications/nudge",
        json={
            "origin_cycle": cycle,
            "company_code": company_code,
            "message": "Please complete the forecast before the Treasury cut-off.",
        },
        headers=HM_HEADERS,
    )


def test_nudge_to_unknown_company_code_is_rejected(api_client: TestClient):  # noqa: F811
    _, res = _send_nudge(api_client, "NL99")
    assert res.status_code == 404


def test_bp_of_other_company_code_does_not_see_or_read_the_nudge(api_client: TestClient, monkeypatch):  # noqa: F811
    _, res = _send_nudge(api_client)
    assert res.status_code == 200
    nid = res.json()["notification_id"]

    monkeypatch.setenv("DEFAULT_COMPANY_CODES", "OTHR")
    inbox = api_client.get("/api/notifications", headers=BP_HEADERS).json()
    assert all(n["notification_id"] != nid for n in inbox["notifications"])
    assert inbox["unread_count"] == 0
    # Cannot mark it read either (404: existence is not revealed).
    assert api_client.post(f"/api/notifications/{nid}/read", headers=BP_HEADERS).status_code == 404

    monkeypatch.setenv("DEFAULT_COMPANY_CODES", "DEMO")
    inbox = api_client.get("/api/notifications", headers=BP_HEADERS).json()
    assert any(n["notification_id"] == nid and not n["is_read"] for n in inbox["notifications"])


def test_read_status_and_replies_are_per_user(api_client: TestClient):  # noqa: F811
    _, res = _send_nudge(api_client)
    nid = res.json()["notification_id"]
    scope = ("DEMO",)

    def bp_view(user_id: str):
        items = repo.list_notifications("business_partner", user_id, scope)
        return next(n for n in items if n["notification_id"] == nid)

    assert not bp_view("bp-anna")["is_read"]
    assert not bp_view("bp-ben")["is_read"]

    # Anna reads and replies: Ben still sees it as unread.
    anna = repo.mark_notification_read(
        nid, user_id="bp-anna", actor_user="Anna", actor_role="business_partner",
        company_codes=scope, reply_text="On it, submitting today.",
    )
    assert anna["is_read"] and anna["reply_text"] == "On it, submitting today."
    assert not bp_view("bp-ben")["is_read"]
    assert bp_view("bp-ben")["reply_text"] is None

    # Reading twice keeps one row and the first read time.
    first_read_at = bp_view("bp-anna")["read_at"]
    repo.mark_notification_read(nid, user_id="bp-anna", actor_user="Anna", actor_role="business_partner", company_codes=scope)
    assert bp_view("bp-anna")["read_at"] == first_read_at

    # Ben replies too: the HM receives two separate REPLY notifications.
    repo.mark_notification_read(
        nid, user_id="bp-ben", actor_user="Ben", actor_role="business_partner",
        company_codes=scope, reply_text="Checking the GBP line first.",
    )
    replies = [n for n in repo.list_notifications("hedge_manager", "hm-1", None) if n["kind"] == "REPLY"]
    assert {r["sender_user"] for r in replies} == {"Anna", "Ben"}
    # The HM has not opened them yet.
    assert all(not r["is_read"] for r in replies)

    # A BP of OTHR cannot mark it as read.
    with pytest.raises(KeyError):
        repo.mark_notification_read(nid, user_id="bp-carl", actor_user="Carl", actor_role="business_partner", company_codes=("OTHR",))
