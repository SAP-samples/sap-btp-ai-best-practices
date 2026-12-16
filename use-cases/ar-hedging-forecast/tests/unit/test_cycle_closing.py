"""A cycle is closed when the month it forecasts is closed in the bank; its unsent draft is locked.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_cycle_closing.py -q
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from app.db import repository as repo
from app.db.connection import get_engine
from app.db.cycle_state import CycleClosedError, closed_cycles
from app.db.schema import ensure_hana_ready
from app.services.alerts_service import build_risk_alerts
from app.services.audit_service import compute_audit_accuracy_payload
from app.services.consolidation_service import build_consolidation_overview
from app.services.cycle_state import is_cycle_open
from app.services.monitoring_service import build_monitoring_payload, list_visible_cycles

BP = {"actor_user": "bp", "actor_role": "business_partner"}


def _run(cycle: str, target: str, total: float = 100.0) -> None:
    """Store a run with one currency and its draft."""
    repo.save_new_forecast_run(
        run_meta={
            "origin_cycle": cycle, "company_code": "DEMO", "bg": "BG01", "variant": "PLAN_ORG", "band_method": "rms_student_t", "with_unlinked": True,
            "cutoff_date": f"{cycle}-25", "download_date": f"{cycle}-26", "plan_role": "HEADLINE", "run_type": "FULL_PIPELINE",
        },
        lines=[
            {
                "target_month": target, "horizon": 1, "bg": "BG01", "currency": "GBP", "is_hedged_fx": True, "ai_open_invoices": total, "ai_open_orders": 0.0,
                "ai_sales_plan": 0.0, "ai_unlinked_cash": 0.0, "ai_total_dc": total, "ai_total_eur": total, "fx_rate_to_eur": 1.0, "p10_dc": 80.0,
                "p33_dc": 95.0, "p50_dc": 100.0, "p90_dc": 120.0, "half_width_80_dc": 20.0, "ind_sd_dc": 15.0, "confidence_tier": "High",
                "confidence_reason": "test", "ai_invoices_dc": 90.0,
            }
        ],
        actor_user="tester", actor_role="system", sync_open_draft=True, org_detail=[], drilldown_items=[], segments=[],
    )


def _sql(statement: str, **params) -> None:
    """Run one statement."""
    with get_engine().begin() as conn:
        conn.execute(text(statement), params)


@pytest.fixture(autouse=True)
def two_cycles():
    """Cycle 2026-06 (forecasts July, closed in the bank) and cycle 2026-07 (forecasts August, open)."""
    ensure_hana_ready()
    for month, amount in (("2026-07", 130.0), ("2026-08", 5.0)):
        _sql('INSERT INTO "ARCF_DP_BANK_ACTUALS_MONTHLY" ("COMPANY_CODE", "VALUE_MONTH", "CURRENCY", "ACTUAL_BANK_DC", "LINE_COUNT") '
             "VALUES ('DEMO', :m, 'GBP', :a, 1)", m=month, a=amount)
    _sql("""INSERT INTO "ARCF_BASELINE_EXPOSURE" ("COMPANY_CODE", "ORIGIN_CYCLE", "CURRENCY", "RECEIPTS_DC", "EXPECTED_INVOICES_DC", "SOURCE")
            VALUES ('DEMO', '2026-06', 'GBP', 150.0, NULL, 'test')""")
    _run("2026-06", "2026-07")
    _run("2026-07", "2026-08")


def test_only_the_cycle_with_an_open_month_is_active():
    """The closed cycle is listed as closed although its draft was never sent."""
    assert closed_cycles("DEMO") == {"2026-06"}
    assert {c["origin_cycle"]: c["is_historical"] for c in repo.list_cycles()} == {"2026-06": True, "2026-07": False}
    closed, current = (repo.get_current_submission(c, "DEMO") for c in ("2026-06", "2026-07"))
    assert (closed["status"], closed["stored_status"], closed["cycle_closed"]) == ("CLOSED_NOT_SUBMITTED", "DRAFT", True)
    assert (current["status"], current["cycle_closed"]) == ("DRAFT", False)
    assert [s["status"] for s in repo.list_submissions_for_cycle("2026-06")] == ["CLOSED_NOT_SUBMITTED"]


def test_the_default_cycle_is_the_newest_open_one():
    """Closing the newest month leaves every cycle closed: the newest one is the default."""
    assert list_visible_cycles(None)["default_cycle"] == "2026-07"
    _run("2026-08", "2026-09")
    assert list_visible_cycles(None)["default_cycle"] == "2026-08"
    _sql("UPDATE \"ARCF_SUBMISSIONS\" SET \"STATUS\" = 'CLOSED_HISTORICAL' WHERE \"ORIGIN_CYCLE\" = '2026-08'")
    assert list_visible_cycles(None)["default_cycle"] == "2026-07"
    _sql("UPDATE \"ARCF_SUBMISSIONS\" SET \"STATUS\" = 'CLOSED_HISTORICAL'")
    assert list_visible_cycles(None)["default_cycle"] == "2026-08"


def test_the_draft_of_a_closed_cycle_is_locked_and_kept():
    """No edit, invoice edit, submission or revision; the stored row stays a draft. The open cycle works."""
    sid = repo.get_current_submission("2026-06", "DEMO")["submission_id"]
    edit = dict(currency="GBP", bp_value_dc=120.0, reason="test reason", edit_source="MANUAL", **BP)
    with pytest.raises(CycleClosedError, match="receipts of 2026-07 are complete"):
        repo.update_submission_line(submission_id=sid, **edit)
    with pytest.raises(CycleClosedError):
        repo.update_submission_invoices(submission_id=sid, currency="GBP", bp_invoices_dc=1.0, reason="test reason", edit_source="MANUAL", **BP)
    with pytest.raises(CycleClosedError):
        repo.submit_submission(sid, "bp", "business_partner")
    _sql("UPDATE \"ARCF_SUBMISSIONS\" SET \"STATUS\" = 'CHANGES_REQUESTED' WHERE \"SUBMISSION_ID\" = :s", s=sid)
    with pytest.raises(CycleClosedError):
        repo.start_revision(sid, "bp", "business_partner")
    assert repo.get_submission_by_id(sid)["stored_status"] == "CHANGES_REQUESTED"
    open_sid = repo.get_current_submission("2026-07", "DEMO")["submission_id"]
    repo.update_submission_line(submission_id=open_sid, **edit)
    assert repo.submit_submission(open_sid, "bp", "business_partner")["status"] == "SUBMITTED"


def test_a_new_run_does_not_change_the_draft_of_a_closed_cycle():
    """Running a closed cycle again leaves its draft as it was; the one of an open cycle follows the new run."""
    before = {c: repo.get_current_submission(c, "DEMO") for c in ("2026-06", "2026-07")}
    _run("2026-06", "2026-07", total=111.0)
    _run("2026-07", "2026-08", total=111.0)
    after = {c: repo.get_current_submission(c, "DEMO") for c in before}
    assert after["2026-06"]["run_id"] == before["2026-06"]["run_id"] and after["2026-06"]["lines"][0]["ai_baseline_dc"] == 100.0
    assert after["2026-07"]["run_id"] != before["2026-07"]["run_id"] and after["2026-07"]["lines"][0]["ai_baseline_dc"] == 111.0


def test_a_draft_that_was_never_sent_is_not_a_forecast_of_the_bp():
    """The comparison uses the figure of the current process, the month has its receipts and no alert asks for it."""
    payload = build_monitoring_payload("2026-06", "hedged_fx", "DEMO", "hedge_manager")
    point = next(p for p in payload["portfolio_series"] if p["target_month"] == "2026-07")
    assert (point["actual"], point["bp_forecast"], payload["submission_status"]) == (130.0, 150.0, "CLOSED_NOT_SUBMITTED")
    audit = compute_audit_accuracy_payload("ALL_FX", 1)
    assert {p["target_month"]: (p["actual"], p["bp_forecast"]) for p in audit["monthly_series"]}["2026-07"] == (130.0, 150.0)
    run, sub = repo.get_latest_run("2026-06", "DEMO"), repo.get_current_submission("2026-06", "DEMO")
    assert not is_cycle_open(run, sub) and is_cycle_open(repo.get_latest_run("2026-07", "DEMO"), repo.get_current_submission("2026-07", "DEMO"))
    assert "PENDING_SUBMISSION" not in [a["category"] for a in build_risk_alerts(run=run, h1_lines=[], submission=sub, all_h1_history=[])]
    overview = build_consolidation_overview("2026-06")
    assert (overview["submitted_count"], overview["pending_count"]) == (0, 0) and "never submitted before the month closed" in overview["review_summary"]


def test_a_sent_submission_of_a_closed_cycle_keeps_its_status():
    """Only unsent submissions change: an approved one is still approved and its cycle is closed."""
    sid = repo.get_current_submission("2026-06", "DEMO")["submission_id"]
    _sql("UPDATE \"ARCF_SUBMISSIONS\" SET \"STATUS\" = 'APPROVED' WHERE \"SUBMISSION_ID\" = :s", s=sid)
    sub = repo.get_current_submission("2026-06", "DEMO")
    assert (sub["status"], sub["cycle_closed"]) == ("APPROVED", True)
    assert not is_cycle_open(repo.get_latest_run("2026-06", "DEMO"), sub)
    assert build_monitoring_payload("2026-06", "hedged_fx", "DEMO", "hedge_manager")["portfolio_series"][0]["bp_forecast"] == 100.0
