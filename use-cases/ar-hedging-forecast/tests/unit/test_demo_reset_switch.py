"""DEMO_RESET_ENABLED switch for the Reset Demo action (api/app/security.py::demo_reset_allowed).

In an XSUAA (signed-in) deployment the reset is off unless DEMO_RESET_ENABLED=true;
in public/local mode it is always on. The switch drives both ``POST /api/demo/reset``
and the ``can_reset_demo`` flag of ``GET /api/me`` that shows the button in the UI.

The endpoint tests sign real XSUAA tokens (helpers of test_security.py) against the
seeded SQLite database of the ``api_client`` fixture (test_workbench_api.py).

Run with:
    PYTHONPATH=api .venv/bin/python -m pytest tests/unit/test_demo_reset_switch.py -q
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.security import demo_reset_allowed
from tests.unit.test_security import CLIENT_ID, PUBLIC_PEM, XSAPPNAME, client, make_token  # noqa: F401
from tests.unit.test_workbench_api import api_client  # noqa: F401  (pytest fixture)


@pytest.mark.parametrize(
    "mode, value, expected",
    [
        ("xsuaa", None, False),  # signed-in deployment, switch unset -> off (default)
        ("xsuaa", "false", False),
        ("xsuaa", "true", True),
        ("xsuaa", " TRUE ", True),  # case and spaces are ignored
        ("xsuaa", "1", True),
        ("xsuaa", "maybe", False),  # unknown value -> off
        ("public", None, True),  # open demo: always on
        ("local", "false", True),  # laptop development: always on
    ],
)
def test_demo_reset_allowed(monkeypatch, mode, value, expected):
    """The helper combines the auth mode and the DEMO_RESET_ENABLED value."""
    monkeypatch.setenv("AUTH_MODE", mode)
    if value is None:
        monkeypatch.delenv("DEMO_RESET_ENABLED", raising=False)
    else:
        monkeypatch.setenv("DEMO_RESET_ENABLED", value)
    assert demo_reset_allowed() is expected


def test_me_reports_can_reset_demo_in_xsuaa_mode(client, monkeypatch):  # noqa: F811
    """GET /api/me says False by default and True once DEMO_RESET_ENABLED=true."""
    headers = {"Authorization": f"Bearer {make_token()}"}
    monkeypatch.delenv("DEMO_RESET_ENABLED", raising=False)
    assert client.get("/api/me", headers=headers).json()["can_reset_demo"] is False

    monkeypatch.setenv("DEMO_RESET_ENABLED", "true")
    assert client.get("/api/me", headers=headers).json()["can_reset_demo"] is True


def _switch_to_xsuaa(monkeypatch) -> dict:
    """Put the seeded test app in XSUAA mode with a fake binding; return BP auth headers for DEMO."""
    vcap = {
        "xsuaa": [
            {
                "credentials": {
                    "clientid": CLIENT_ID,
                    "clientsecret": "not-used-by-offline-validation",
                    "xsappname": XSAPPNAME,
                    "url": "https://test.authentication.example.com",
                    "uaadomain": "authentication.example.com",
                    "verificationkey": PUBLIC_PEM,
                }
            }
        ]
    }
    monkeypatch.setenv("VCAP_SERVICES", json.dumps(vcap))
    monkeypatch.setenv("AUTH_MODE", "xsuaa")
    monkeypatch.delenv("XSAPPNAME", raising=False)
    return {"Authorization": f"Bearer {make_token()}"}


def _default_cycle(client: TestClient, headers: dict) -> str:
    """Return the default (active) cycle seen by the caller."""
    return client.get("/api/cycles", headers=headers).json()["default_cycle"]


def test_reset_is_refused_in_xsuaa_mode_without_switch(api_client: TestClient, monkeypatch):  # noqa: F811
    """Signed-in deployment, switch unset: the reset answers 403 and changes nothing."""
    headers = _switch_to_xsuaa(monkeypatch)
    monkeypatch.delenv("DEMO_RESET_ENABLED", raising=False)
    cycle = _default_cycle(api_client, headers)

    res = api_client.post("/api/demo/reset", json={"origin_cycle": cycle}, headers=headers)
    assert res.status_code == 403
    assert "DEMO_RESET_ENABLED" in res.json()["detail"]


def test_reset_runs_in_xsuaa_mode_with_switch(api_client: TestClient, monkeypatch):  # noqa: F811
    """Signed-in deployment, DEMO_RESET_ENABLED=true: an edited line goes back to the AI value."""
    headers = _switch_to_xsuaa(monkeypatch)
    monkeypatch.setenv("DEMO_RESET_ENABLED", "true")
    cycle = _default_cycle(api_client, headers)

    sub = api_client.get(f"/api/cycles/{cycle}/submission", headers=headers).json()
    line = sub["lines"][0]
    edited = api_client.patch(
        f"/api/submissions/{sub['submission_id']}/lines/{line['currency']}",
        json={"bp_value_dc": line["ai_baseline_dc"] + 1000.0, "reason": "Test edit before reset"},
        headers=headers,
    )
    assert edited.status_code == 200

    res = api_client.post("/api/demo/reset", json={"origin_cycle": cycle}, headers=headers)
    assert res.status_code == 200
    assert res.json()["reset"] is True

    after = api_client.get(f"/api/cycles/{cycle}/submission", headers=headers).json()
    assert after["status"] == "DRAFT"
    assert not any(ln["is_edited"] for ln in after["lines"])
