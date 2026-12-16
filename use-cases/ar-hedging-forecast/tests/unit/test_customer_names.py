"""Customer names (display only) and reporting-currency fields of the API payloads.

Run:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_customer_names.py -q

The API tests use an isolated SQLite database seeded from api/sample_data (synthetic accounts, company DEMO).
The names written here are fake.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.db.connection import get_engine, reset_engine
from app.db.schema import reset_schema_ready
from app.main import app
from app.services.monitoring_service import build_drilldown_payload
from bdc_etl_reference.customer_master import build_customer_master

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DATA_DIR = REPO_ROOT / "api" / "sample_data"
BP_HEADERS = {"X-Demo-Role": "business_partner"}


def test_customer_master_keeps_company_customers_and_pads_ids():
    """KNB1 scopes the customers; ids get 10 digits; empty names become NULL."""
    kna1 = pd.DataFrame(
        {"KUNNR": ["100000001", "0100000002", "100000003"], "NAME1": [" Fake Customer One ", "", "Fake Three"]}
    )
    knb1 = pd.DataFrame({"KUNNR": ["100000001", "100000002"]})
    out = build_customer_master(kna1, knb1, "CC01")
    assert out.to_dict("records") == [
        {"COMPANY_CODE": "CC01", "CUSTOMER_ID": "0100000001", "CUSTOMER_NAME": "Fake Customer One"},
        {"COMPANY_CODE": "CC01", "CUSTOMER_ID": "0100000002", "CUSTOMER_NAME": None},
    ]
    # Without KNB1 rows every customer is kept; without NAME1 the names are NULL.
    assert len(build_customer_master(kna1, pd.DataFrame(columns=["KUNNR"]), "CC01")) == 3
    assert build_customer_master(kna1[["KUNNR"]], knb1, "CC01")["CUSTOMER_NAME"].isna().all()
    assert build_customer_master(pd.DataFrame(), knb1, "CC01").empty


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    """API on a seeded SQLite database (same set-up as test_workbench_api.py)."""
    monkeypatch.setenv("TEST_DATABASE_URL", f"sqlite:///{tmp_path / 'test_names.db'}")
    monkeypatch.setenv("AUTH_MODE", "public")
    monkeypatch.setenv("APP_ENV", "development")
    reset_engine()
    reset_schema_ready()
    scripts_dir = str(REPO_ROOT / "api" / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from seed_hana import seed_from_bundle

    seed_from_bundle(SAMPLE_DATA_DIR, replace=True)
    with TestClient(app) as client:
        yield client
    reset_engine()
    reset_schema_ready()


def test_drilldown_names_accounts_for_the_screen_only(api_client: TestClient):
    """The drilldown adds the name of each account; the agent path gets no names."""
    cycle = api_client.get("/api/cycles", headers=BP_HEADERS).json()["default_cycle"]
    url = f"/api/cycles/{cycle}/lines/GBP/drilldown"
    before = api_client.get(url, headers=BP_HEADERS).json()
    accounts = before["open_item_accounts"]
    assert accounts, "the sample bundle has top accounts for GBP"
    assert before["account_names"] == {} and accounts[0]["account_name"] is None

    first = accounts[0]["account_id"]
    with get_engine().begin() as conn:
        conn.execute(
            text('INSERT INTO "ARCF_DP_CUSTOMER_MASTER" ("COMPANY_CODE", "CUSTOMER_ID", "CUSTOMER_NAME") VALUES (:co, :id, :name)'),
            {"co": before["company_code"], "id": first, "name": "Fake Customer One"},
        )
    after = api_client.get(url, headers=BP_HEADERS).json()
    assert after["account_names"] == {first: "Fake Customer One"}
    assert after["open_item_accounts"][0]["account_name"] == "Fake Customer One"
    assert all(a["account_name"] is None for a in after["open_item_accounts"][1:] if a["account_id"] != first)

    # What the AI agent tools read: no names at all.
    agent_view = build_drilldown_payload(cycle, "GBP", before["company_code"], include_customer_names=False)
    assert agent_view["account_names"] == {}
    assert all("account_name" not in a for a in agent_view["open_item_accounts"])


def test_payloads_carry_the_reporting_currency_rate(api_client: TestClient):
    """Reporting currency = local currency (EUR): the switch rate equals the stored EUR rate."""
    me = api_client.get("/api/me", headers=BP_HEADERS).json()
    assert me["reporting_currency"] == "EUR"
    cycle = api_client.get("/api/cycles", headers=BP_HEADERS).json()["default_cycle"]

    sub = api_client.get(f"/api/cycles/{cycle}/submission", headers=BP_HEADERS).json()
    for line in sub["lines"]:
        expected = 1.0 if line["currency"] == "EUR" else line["fx_rate_to_eur"]
        assert line["fx_rate_to_reporting"] == pytest.approx(expected)

    mon = api_client.get(f"/api/cycles/{cycle}/monitoring", headers=BP_HEADERS).json()
    gbp = next(c for c in mon["currencies"] if c["currency"] == "GBP")
    assert gbp["fx_rate_to_reporting"] == pytest.approx(gbp["fx_rate_to_eur"])
    assert all(p["fx_rate_to_reporting"] and p["fx_rate_to_reporting"] > 0 for p in gbp["series"])
    # The next-month point converted with its own rate equals the stored EUR amount of the currency.
    nxt = next(p for p in gbp["series"] if p["origin_cycle"] == cycle and p["target_month"] == gbp["horizons"][0]["target_month"])
    assert nxt["ai_forecast"] * nxt["fx_rate_to_reporting"] == pytest.approx(gbp["next_month_ai_eur"], abs=0.05)


def test_audit_series_carries_a_rate_only_for_single_currencies(api_client: TestClient):
    """Auditor chart: one rate per month for a single currency; none for the EUR portfolio filter."""
    aud = {"X-Demo-Role": "auditor"}
    gbp = api_client.get("/api/audit/accuracy?currency=GBP&horizon=1", headers=aud).json()
    assert gbp["reporting_currency"] == "EUR"
    assert gbp["monthly_series"] and all(p["fx_rate_to_reporting"] > 0 for p in gbp["monthly_series"])
    portfolio = api_client.get("/api/audit/accuracy?currency=ALL_FX&horizon=1", headers=aud).json()
    assert all(p["fx_rate_to_reporting"] is None for p in portfolio["monthly_series"])
