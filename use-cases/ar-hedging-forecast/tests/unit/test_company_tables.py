"""Two companies in the same tables, and the real figures added when the lines are read.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_company_tables.py -q
"""

from __future__ import annotations

import pandas as pd
import pytest
from sqlalchemy import text

from app.db import repository as repo
from app.db.company_config import CompanyConfigError, get_company_config
from app.db.connection import get_engine
from app.db.schema import ensure_hana_ready
from app.forecasting.calibration import closed_months
from app.forecasting.hana_sources import fetch_dp_payment_terms

pytestmark = pytest.mark.usefixtures("schema")


@pytest.fixture()
def schema():
    """Empty tables in the SQLite file of the test."""
    ensure_hana_ready()


def _run(company: str, org: str, cycle: str = "2026-06", target: str = "2026-07", total: float = 100.0) -> str:
    """Store a run with one line and one plan row."""
    return repo.save_new_forecast_run(
        run_meta={
            "origin_cycle": cycle, "company_code": company, "bg": "BG01", "variant": "PLAN_ORG", "band_method": "rms_student_t",
            "with_unlinked": True, "cutoff_date": f"{cycle}-25", "download_date": f"{cycle}-26", "plan_role": "HEADLINE",
            "plan_snapshot_date": f"{cycle}-10", "run_type": "FULL_PIPELINE", "data_warnings": ["first note", "second note"], "load_id": "load-1",
        },
        lines=[
            {
                "target_month": target, "horizon": 1, "bg": "BG01", "currency": "GBP", "is_hedged_fx": True, "ai_open_invoices": total,
                "ai_open_orders": 0.0, "ai_sales_plan": 0.0, "ai_unlinked_cash": 0.0, "ai_total_dc": total, "ai_total_eur": total * 1.2,
                "fx_rate_to_eur": 1.2, "p10_dc": 80.0, "p33_dc": 95.0, "p50_dc": 100.0, "p90_dc": 120.0, "half_width_80_dc": 20.0,
                "ind_sd_dc": 15.0, "confidence_tier": "High", "confidence_reason": "test", "ai_invoices_dc": 90.0,
            }
        ],
        actor_user="tester", actor_role="system", sync_open_draft=False,
        org_detail=[
            {"sales_org": org, "horizon_k": 0, "issue_month": cycle, "plan_eur": 1.0, "alpha": 1.0, "alpha_source": "ORG",
             "expected_eur": 1.0, "b_eur": 0.0, "c_eur": 1.0}
        ],
        drilldown_items=[], segments=[],
    )


def _insert(sql: str, **params) -> None:
    """Run one INSERT."""
    with get_engine().begin() as conn:
        conn.execute(text(sql), params)


def _bank(company: str, month: str, ccy: str, amount: float) -> None:
    """Store the bank receipts of a month and currency."""
    _insert(
        'INSERT INTO "ARCF_DP_BANK_ACTUALS_MONTHLY" ("COMPANY_CODE", "VALUE_MONTH", "CURRENCY", "ACTUAL_BANK_DC", "LINE_COUNT") VALUES (:co, :m, :c, :a, 1)',
        co=company, m=month, c=ccy, a=amount,
    )


def test_plan_detail_of_two_companies_is_kept():
    """Saving the second company does not delete the plan rows of the first, nor an earlier run of the same one."""
    _run("DEMO", "SO01")
    _run("OTHR", "SO02")
    _run("DEMO", "SO03")
    assert [r["sales_org"] for r in repo.get_org_detail("2026-06", "DEMO")] == ["SO03"]
    assert [r["sales_org"] for r in repo.get_org_detail("2026-06", "OTHR")] == ["SO02"]
    with get_engine().connect() as conn:
        assert conn.execute(text('SELECT COUNT(*) FROM "ARCF_ORG_DETAIL"')).scalar() == 3


def test_run_notes_and_load_are_stored():
    """The notes about the data and the load identifier reach the audit view."""
    _run("DEMO", "SO01")
    run = repo.list_all_runs()[0]
    assert run["data_warnings"] == "first note\nsecond note" and run["load_id"] == "load-1"


def test_payment_terms_per_company():
    """Each company reads its own payment terms."""
    for company, days in (("DEMO", "030"), ("OTHR", "060")):
        _insert(
            'INSERT INTO "ARCF_DP_PAYMENT_TERMS" ("PAYMENT_TERMS", "DAY_LIMIT", "DAYS_1", "DAYS_2", "DAYS_3", "COMPANY_CODE") VALUES (:t, :l, :d, :z, :z, :co)',
            t="Z030", l="00", d=days, z="000", co=company,
        )
    assert fetch_dp_payment_terms("DEMO")["ZTAG1"].tolist() == ["030"]
    assert fetch_dp_payment_terms("OTHR")["ZTAG1"].tolist() == ["060"]


def test_receipts_come_from_the_bank_and_only_for_closed_months():
    """The stored line has no receipt; it appears when the month is closed, and 0 counts as a receipt."""
    run_id = _run("DEMO", "SO01")
    assert repo.get_forecast_lines(run_id)[0]["actual_febep_dc"] is None
    _bank("DEMO", "2026-07", "EUR", 50.0)
    assert repo.get_forecast_lines(run_id)[0]["actual_febep_dc"] is None  # July is the last month with lines
    _bank("DEMO", "2026-08", "EUR", 10.0)
    assert repo.get_forecast_lines(run_id)[0]["actual_febep_dc"] == 0.0  # closed, and GBP has no lines
    _bank("DEMO", "2026-07", "GBP", 130.0)
    line = repo.get_forecast_lines(run_id)[0]
    assert (line["actual_febep_dc"], line["actual_febep_eur"]) == (130.0, 156.0)
    _bank("OTHR", "2026-09", "GBP", 1.0)
    assert repo.get_forecast_lines(run_id)[0]["actual_febep_dc"] == 130.0


def test_closed_month_with_the_load_date():
    """With the date of the load a month is closed when its last day is covered."""
    bank = pd.DataFrame({"value_month": ["2026-06", "2026-07", "2026-08"]})
    assert closed_months(bank) == ["2026-06", "2026-07"]
    assert closed_months(bank, "2026-08-30") == ["2026-06", "2026-07"]
    assert closed_months(bank, "2026-08-31") == ["2026-06", "2026-07", "2026-08"]
    # 31 May 2026 is a Sunday: the statement of Friday 29 May is the last one of the month.
    assert closed_months(pd.DataFrame({"value_month": ["2026-05"]}), "2026-05-29") == ["2026-05"]


def test_invoices_and_current_process_are_added_when_read():
    """Posted invoices without the reversed ones, and the figures of the current process of the own cycle."""
    run_id = _run("DEMO", "SO01")
    _bank("DEMO", "2026-08", "GBP", 1.0)
    _bank("DEMO", "2026-07", "GBP", 1.0)
    for key, amount, reversed_flag in (("i1", 70.0, 0), ("i2", 20.0, 0), ("i3", 500.0, 1)):
        _insert(
            """INSERT INTO "ARCF_DP_INVOICE" ("ITEM_KEY", "ROOT_INVOICE_KEY", "COMPANY_CODE", "CUSTOMER_ID", "CURRENCY", "POSTING_DATE",
               "ENTRY_DATE", "DOCUMENT_DATE", "AMOUNT_DC", "AMOUNT_LC", "ITEM_ROLE", "IS_REVERSED", "IN_WINDOW")
               VALUES (:k, :k, 'DEMO', 'C1', 'GBP', '2026-07-10', '2026-07-10', '2026-07-10', :a, :a, 'ROOT', :r, 1)""",
            k=key, a=amount, r=reversed_flag,
        )
    _insert(
        """INSERT INTO "ARCF_BASELINE_EXPOSURE" ("COMPANY_CODE", "ORIGIN_CYCLE", "CURRENCY", "RECEIPTS_DC", "EXPECTED_INVOICES_DC", "SOURCE")
           VALUES ('DEMO', '2026-06', 'GBP', 140.0, 95.0, 'test')"""
    )
    line = repo.get_forecast_lines(run_id)[0]
    assert (line["fbl5n_baseline_dc"], line["fbl5n_baseline_eur"], line["bp_hist_expected_inv_dc"]) == (140.0, 168.0, 95.0)
    assert repo.get_all_latest_h1_lines("DEMO")[0]["actual_invoices_dc"] == 90.0


def test_company_parameters_are_required():
    """A company without parameters, or with empty ones, is an error instead of a guess."""
    with pytest.raises(CompanyConfigError, match="no row"):
        get_company_config("DEMO")
    _insert("INSERT INTO \"ARCF_COMPANY_CONFIG\" VALUES ('DEMO', 'BG01', 'EUR', ' ')")
    with pytest.raises(CompanyConfigError, match="empty values"):
        get_company_config("demo")
    _insert("INSERT INTO \"ARCF_COMPANY_CONFIG\" VALUES ('OTHR', 'BG02', 'EUR', 'usd, GBP')")
    config = get_company_config("othr")
    assert config.hedged_currencies == ("GBP", "USD") and config.currencies == ("EUR", "GBP", "USD")
