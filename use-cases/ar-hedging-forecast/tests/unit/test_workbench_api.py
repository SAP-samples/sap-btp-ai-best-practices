"""End-to-end backend tests for the 3-role AR Cash Forecast Workbench API.

Tests run against an isolated SQLite database seeded with real cycle fixtures
so live SAP HANA data is untouched during automated test runs.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from app.db.connection import reset_engine
from app.db.schema import reset_schema_ready
from app.main import app

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DATA_DIR = REPO_ROOT / "api" / "sample_data"

BP_HEADERS = {"X-Demo-Role": "business_partner"}
HM_HEADERS = {"X-Demo-Role": "hedge_manager"}
AUD_HEADERS = {"X-Demo-Role": "auditor"}


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    db_file = tmp_path / "test_arcf.db"
    monkeypatch.setenv("TEST_DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("AUTH_MODE", "public")
    monkeypatch.setenv("APP_ENV", "development")
    reset_engine()
    reset_schema_ready()

    # Seed isolated DB from self-contained api/sample_data/ bundle
    import sys

    scripts_dir = str(REPO_ROOT / "api" / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from seed_hana import seed_from_bundle

    counts = seed_from_bundle(SAMPLE_DATA_DIR, replace=True)
    assert counts["runs"] >= 7
    assert counts["forecast_lines"] >= 70
    assert counts["dp_tables_rows"] > 0

    with TestClient(app) as client:
        yield client

    reset_engine()
    reset_schema_ready()


def test_full_three_role_workflow_and_immutability(api_client: TestClient):
    # 1. Cycles & Monitoring available for all roles
    cycles_res = api_client.get("/api/cycles", headers=BP_HEADERS)
    assert cycles_res.status_code == 200
    default_cycle = cycles_res.json()["default_cycle"]
    assert default_cycle == "2026-08"

    mon_res = api_client.get(f"/api/cycles/{default_cycle}/monitoring", headers=HM_HEADERS)
    assert mon_res.status_code == 200
    mon = mon_res.json()
    assert len(mon["currencies"]) == 7
    assert mon["kpis"]["next_month_ai_eur"] > 0
    # Unedited BP submission must produce exact 0 EUR delta (no rounding drift)
    assert mon["kpis"]["bp_delta_eur"] == 0.0
    # Active open cycle must not leak future Sep 2026 actuals onto the Monitoring chart
    sep_point = next(p for p in mon["portfolio_series"] if p["target_month"] == "2026-09")
    assert sep_point["actual"] is None
    # Aug 2026 (no July BP / legacy baseline download) must keep Actuals + AI Forecast while BP and legacy baseline stay null
    aug_point = next(p for p in mon["portfolio_series"] if p["target_month"] == "2026-08")
    assert aug_point["actual"] is not None and aug_point["actual"] > 0
    assert aug_point["ai_forecast"] is not None and aug_point["ai_forecast"] > 0
    assert aug_point["bp_forecast"] is None
    assert aug_point["fbl5n_baseline"] is None
    assert aug_point["is_month_end_model"] is True
    assert mon["kpis"]["ai_accuracy"]["matched_months"] == mon["kpis"]["fbl5n_accuracy"]["n_months"] == 6
    assert mon["kpis"]["ai_accuracy"]["wape_by_currency_pct"] >= mon["kpis"]["ai_accuracy"]["wape_pct"]
    gbp_item = next(c for c in mon["currencies"] if c["currency"] == "GBP")
    gbp_aug = next(p for p in gbp_item["series"] if p["target_month"] == "2026-08")
    assert gbp_aug["actual"] is not None and gbp_aug["ai_forecast"] is not None
    assert gbp_aug["bp_forecast"] is None and gbp_aug["fbl5n_baseline"] is None

    # All incl. EUR must not compute a broken legacy baseline WAPE against EUR actuals
    mon_all = api_client.get(
        f"/api/cycles/{default_cycle}/monitoring?segment=all_incl_eur", headers=HM_HEADERS
    ).json()
    assert mon_all["kpis"]["fbl5n_accuracy"]["n_months"] == 0
    assert mon_all["kpis"]["ai_accuracy"]["matched_months"] == 0 and mon_all["kpis"]["ai_accuracy"]["n_months"] == 6

    # Auditor Horizon 1 must also include Aug 2026 Actuals + AI with null BP / legacy baseline, and hide future Sep actuals
    aud_h1 = api_client.get(
        "/api/audit/accuracy?currency=ALL_FX&horizon=1", headers=AUD_HEADERS
    ).json()
    aud_aug = next(p for p in aud_h1["monthly_series"] if p["target_month"] == "2026-08")
    assert aud_aug["actual"] is not None and aud_aug["ai_forecast"] is not None
    assert aud_aug["bp_forecast"] is None and aud_aug["fbl5n_baseline"] is None
    aud_sep = next(p for p in aud_h1["monthly_series"] if p["target_month"] == "2026-09")
    assert aud_sep["actual"] is None

    # Auditor Horizon >= 2 must leave BP values null (never fall back to AI)
    aud_h2 = api_client.get(
        "/api/audit/accuracy?currency=ALL_FX&horizon=2", headers=AUD_HEADERS
    ).json()
    assert aud_h2["bp_metrics"]["n_months"] == 0
    assert all(p["bp_forecast"] is None for p in aud_h2["monthly_series"])

    # Auditor Excel export of Override & Deviation Evaluations
    aud_xlsx = api_client.get(
        "/api/audit/accuracy/export.xlsx?currency=ALL_FX&horizon=1", headers=AUD_HEADERS
    )
    assert aud_xlsx.status_code == 200
    assert "spreadsheetml" in aud_xlsx.headers["content-type"]
    wb_aud = load_workbook(io.BytesIO(aud_xlsx.content))
    assert "Override Evaluations" in wb_aud.sheetnames
    assert "Accuracy Summary" in wb_aud.sheetnames

    # 2. Drill-down exposes the 4 business-named AI components
    dd_res = api_client.get(f"/api/cycles/{default_cycle}/lines/GBP/drilldown", headers=BP_HEADERS)
    assert dd_res.status_code == 200
    dd = dd_res.json()
    labels = [c["label"] for c in dd["components"]]
    assert labels == [
        "Open Invoices",
        "Open Sales Orders",
        "Sales Plan / Unordered Demand",
        "Unlinked Cash Receipts",
    ]
    assert len(dd["sales_org_plan_detail"]) > 0

    # 3. BP fetches DRAFT submission and edits GBP with mandatory reason
    sub_res = api_client.get(f"/api/cycles/{default_cycle}/submission", headers=BP_HEADERS)
    assert sub_res.status_code == 200
    sub = sub_res.json()
    sub_id = sub["submission_id"]
    assert sub["status"] == "DRAFT"
    gbp_line = next(ln for ln in sub["lines"] if ln["currency"] == "GBP")
    original_ai = gbp_line["ai_baseline_dc"]

    # Reason too short is rejected (422)
    bad_edit = api_client.patch(
        f"/api/submissions/{sub_id}/lines/GBP",
        json={"bp_value_dc": original_ai * 1.25, "reason": "ok"},
        headers=BP_HEADERS,
    )
    assert bad_edit.status_code == 422

    # Hedge Manager & Auditor cannot edit BP lines (403)
    assert (
        api_client.patch(
            f"/api/submissions/{sub_id}/lines/GBP",
            json={"bp_value_dc": original_ai * 1.25, "reason": "Unauthorized edit attempt"},
            headers=HM_HEADERS,
        ).status_code
        == 403
    )
    assert (
        api_client.patch(
            f"/api/submissions/{sub_id}/lines/GBP",
            json={"bp_value_dc": original_ai * 1.25, "reason": "Auditor cannot edit"},
            headers=AUD_HEADERS,
        ).status_code
        == 403
    )

    # Valid BP edit (+25% triggers LARGE_BP_OVERRIDE alert) while AI baseline remains untouched
    new_gbp = round(original_ai * 1.25, 2)
    edit_res = api_client.patch(
        f"/api/submissions/{sub_id}/lines/GBP",
        json={
            "bp_value_dc": new_gbp,
            "reason": "Key UK distributor confirmed accelerated settlement before month end.",
        },
        headers=BP_HEADERS,
    )
    assert edit_res.status_code == 200
    edited_sub = edit_res.json()
    edited_gbp = next(ln for ln in edited_sub["lines"] if ln["currency"] == "GBP")
    assert edited_gbp["ai_baseline_dc"] == original_ai
    assert edited_gbp["bp_value_dc"] == new_gbp
    assert edited_gbp["is_edited"] is True

    # 4. Excel export -> modify CHF -> import-preview -> import-confirm
    exp_res = api_client.get(
        f"/api/submissions/{sub_id}/export-bp-template", headers=BP_HEADERS
    )
    assert exp_res.status_code == 200
    wb = load_workbook(io.BytesIO(exp_res.content))
    ws = wb["BP Forecast Input"]
    chf_new = 0.0
    for r in range(3, ws.max_row + 1):
        if ws.cell(row=r, column=4).value == "CHF":
            cur_val = float(ws.cell(row=r, column=6).value)
            chf_new = round(cur_val * 0.90, 2)
            ws.cell(row=r, column=6, value=chf_new)
            break
    out_buf = io.BytesIO()
    wb.save(out_buf)

    prev_res = api_client.post(
        f"/api/submissions/{sub_id}/import-preview",
        files={
            "file": (
                "bp_edited.xlsx",
                out_buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
        headers=BP_HEADERS,
    )
    assert prev_res.status_code == 200
    changes = prev_res.json()["changes"]
    assert any(c["currency"] == "CHF" and c["proposed_bp_dc"] == chf_new for c in changes)

    conf_res = api_client.post(
        f"/api/submissions/{sub_id}/import-confirm",
        json={
            "items": [
                {
                    "currency": "CHF",
                    "bp_value_dc": chf_new,
                    "reason": "Swiss distributor batch payment slips into following month.",
                }
            ]
        },
        headers=BP_HEADERS,
    )
    assert conf_res.status_code == 200
    assert conf_res.json()["summary"]["edited_count"] == 2

    # 5. HM sends nudge, BP submits
    nudge_res = api_client.post(
        "/api/notifications/nudge",
        json={
            "origin_cycle": default_cycle,
            "company_code": sub["company_code"],
            "submission_id": sub_id,
            "message": "Please complete forecast submission before Treasury cut-off.",
        },
        headers=HM_HEADERS,
    )
    assert nudge_res.status_code == 200

    bp_notifs = api_client.get("/api/notifications", headers=BP_HEADERS).json()
    assert bp_notifs["unread_count"] >= 1

    submit_res = api_client.post(f"/api/submissions/{sub_id}/submit", headers=BP_HEADERS)
    assert submit_res.status_code == 200
    assert submit_res.json()["status"] == "SUBMITTED"

    # 6. HM checks Consolidation & alerts, then rejects back to BP
    cons_res = api_client.get(f"/api/cycles/{default_cycle}/consolidation", headers=HM_HEADERS)
    assert cons_res.status_code == 200
    cons = cons_res.json()
    assert cons["submitted_count"] == 1
    assert any(a["category"] == "LARGE_BP_OVERRIDE" and a["currency"] == "GBP" for a in cons["alerts"])

    rej_res = api_client.post(
        f"/api/submissions/{sub_id}/reject",
        json={
            "comment": "Please double-check the +25% uplift on GBP against confirmed remittance dates.",
            "flagged_currencies": ["GBP"],
        },
        headers=HM_HEADERS,
    )
    assert rej_res.status_code == 200
    assert rej_res.json()["status"] == "CHANGES_REQUESTED"

    # 7. BP starts revision v2 (preserving v1), adjusts GBP, resubmits
    rev_res = api_client.post(f"/api/submissions/{sub_id}/start-revision", headers=BP_HEADERS)
    assert rev_res.status_code == 200
    sub_v2 = rev_res.json()
    assert sub_v2["version_no"] == 2
    assert len(sub_v2["version_history"]) == 2
    sid_v2 = sub_v2["submission_id"]

    api_client.patch(
        f"/api/submissions/{sid_v2}/lines/GBP",
        json={
            "bp_value_dc": round(original_ai * 1.08, 2),
            "reason": "Revised down to +8% after receiving partial remittance confirmation.",
        },
        headers=BP_HEADERS,
    )
    assert api_client.post(f"/api/submissions/{sid_v2}/submit", headers=BP_HEADERS).status_code == 200

    # 8. HM approves -> exports XLSX & CSV -> acknowledges (immutable sequence)
    ap_res = api_client.post(f"/api/submissions/{sid_v2}/approve", headers=HM_HEADERS)
    assert ap_res.status_code == 200
    approval_id = ap_res.json()["approval_id"]
    assert ap_res.json()["status"] == "APPROVED"

    # Cannot acknowledge before exporting
    assert api_client.post(f"/api/approvals/{approval_id}/acknowledge", headers=HM_HEADERS).status_code == 409

    tx_xlsx = api_client.post(
        f"/api/approvals/{approval_id}/export?format=xlsx", headers=HM_HEADERS
    )
    assert tx_xlsx.status_code == 200
    assert "spreadsheetml" in tx_xlsx.headers["content-type"]

    tx_csv = api_client.post(
        f"/api/approvals/{approval_id}/export?format=csv", headers=HM_HEADERS
    )
    assert tx_csv.status_code == 200
    assert "approved_amount_dc" in tx_csv.text

    ack_res = api_client.post(f"/api/approvals/{approval_id}/acknowledge", headers=HM_HEADERS)
    assert ack_res.status_code == 200
    assert ack_res.json()["status"] == "ACKNOWLEDGED"

    # 9. HM triggers recalculation (recalibrate mode) -> new immutable run_id
    recalc_res = api_client.post(
        "/api/predictions/recalculate",
        json={
            "origin_cycle": default_cycle,
            "company_code": "DEMO",
            "mode": "recalibrate",
            "variant": "PLAN_ORG",
            "band_method": "rms_normal",
            "with_unlinked": True,
        },
        headers=HM_HEADERS,
    )
    assert recalc_res.status_code == 200
    assert recalc_res.json()["status"] == "COMPLETED"

    # BP & Auditor cannot trigger recalculation (403)
    assert (
        api_client.post(
            "/api/predictions/recalculate",
            json={"origin_cycle": default_cycle},
            headers=AUD_HEADERS,
        ).status_code
        == 403
    )

    # 10. Auditor reads accuracy oversight, runs/integrity, bank evidence, and audit trail
    acc_res = api_client.get("/api/audit/accuracy?currency=ALL_FX&horizon=1", headers=AUD_HEADERS)
    assert acc_res.status_code == 200
    acc = acc_res.json()
    # Six closed months have both forecasts; the month-end cycle is drawn and left out of the figures.
    assert acc["ai_metrics"]["n_months"] == acc["bp_metrics"]["n_months"] == acc["ai_metrics"]["matched_months"] == 6
    assert [p["target_month"] for p in acc["monthly_series"] if p["is_month_end_model"]] == ["2026-08"]
    assert acc["override_scoreboard"]["total_evaluated"] > 0

    runs_res = api_client.get("/api/audit/runs", headers=AUD_HEADERS)
    assert runs_res.status_code == 200
    runs = runs_res.json()
    assert runs["integrity_summary"]["ai_baselines_overwritten"] == 0
    assert runs["integrity_summary"]["override_reason_compliance_pct"] == 100.0
    assert runs["bank_evidence_summary"]["total_records"] >= 20

    trail_res = api_client.get("/api/audit/trail", headers=AUD_HEADERS)
    assert trail_res.status_code == 200
    actions = {e["action"] for e in trail_res.json()["events"]}
    assert {
        "BP_LINE_EDITED",
        "SUBMISSION_SUBMITTED",
        "HM_SUBMISSION_REJECTED",
        "BP_REVISION_STARTED",
        "HM_FORECAST_APPROVED",
        "TREASURY_PACKAGE_EXPORTED",
        "TREASURY_ACKNOWLEDGED",
        "MODEL_RUN_CREATED",
    }.issubset(actions)

    csv_trail = api_client.get("/api/audit/trail/export.csv", headers=AUD_HEADERS)
    assert csv_trail.status_code == 200
    assert "HM_FORECAST_APPROVED" in csv_trail.text


def test_white_label_and_no_demo_predictions_import():
    """Verify production code has zero client name references and zero demo_predictions imports."""
    forbidden_word = "phi" + "lips"
    # Company codes, business group and order types of the customer, written in two parts so that this file passes too.
    customer_codes = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(("NL" + "5A", "NL" + "42", "68" + "01", "YA" + "OR", "YK" + "E")) + r")(?![A-Za-z0-9])")
    targets = [
        REPO_ROOT / "xs-security.json",
        REPO_ROOT / "manifest.yaml",
        REPO_ROOT / "manifest-public.yaml",
        REPO_ROOT / "deploy.sh",
        REPO_ROOT / "setup-btp-roles.sh",
        REPO_ROOT / "approuter" / "xs-app.json",
        REPO_ROOT / "approuter" / "xs-app.public.json",
    ]
    targets.extend((REPO_ROOT / "api" / "app").rglob("*.py"))
    targets.extend((REPO_ROOT / "api" / "scripts").rglob("*.py"))
    targets.extend((REPO_ROOT / "bdc_etl_reference").rglob("*.py"))
    targets.extend((REPO_ROOT / "tests" / "unit").rglob("*.py"))
    targets.extend((REPO_ROOT / "ui" / "tests").rglob("*.ts"))
    targets.extend((REPO_ROOT / "ui" / "src").rglob("*.ts"))
    targets.extend((REPO_ROOT / "ui" / "src").rglob("*.tsx"))
    targets.extend((REPO_ROOT / "ui" / "src").rglob("*.css"))
    targets.append(REPO_ROOT / "ui" / "index.html")

    for path in targets:
        original = path.read_text(encoding="utf-8")
        content = original.lower()
        found = customer_codes.search(original)
        assert found is None, f"Customer code {found.group(0)} found in {path}"
        if "tests" in path.parts:
            continue
        assert forbidden_word not in content, f"Forbidden client name found in {path}"
        if path.suffix == ".py":
            assert "demo_predictions" not in content, f"Runtime import of demo_predictions found in {path}"
