"""The BP commits the expected invoice postings for next month on the submission.

The invoice postings are the open item exposure, one of the two exposures Treasury hedges. They are prefilled with the AI invoice
forecast; the BP keeps them or overwrites them, then they travel with the submission to approval,
the Treasury export and the monitoring payload. They never change the cash forecast (settlement
exposure).

The tests run on an isolated SQLite database seeded from the cached forecast files (same
fixture as ``test_workbench_api.py``); HANA is never touched.

Run with:
    PYTHONPATH=api .venv/bin/python -m pytest tests/unit/test_bp_invoice_postings.py -q
"""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from sqlalchemy import text

from app.db.connection import get_engine
from tests.unit.test_workbench_api import BP_HEADERS, HM_HEADERS, api_client  # noqa: F401  (fixture)

CYCLE = "2026-08"


def _submission(client: TestClient) -> dict:
    """Current submission of the open cycle, as the BP page loads it."""
    res = client.get(f"/api/cycles/{CYCLE}/submission", headers=BP_HEADERS)
    assert res.status_code == 200
    return res.json()


def _line_with_ai_invoices(sub: dict) -> dict:
    """First line whose run has an AI invoice forecast (the invoice-postings prefill)."""
    line = next((ln for ln in sub["lines"] if ln.get("ai_invoices_dc") is not None), None)
    if line is None:
        pytest.skip("The cached forecast files carry no AI invoice forecast for the open cycle")
    return line


def _line(sub: dict, ccy: str) -> dict:
    return next(ln for ln in sub["lines"] if ln["currency"] == ccy)


def test_open_draft_is_prefilled_with_the_ai_invoice_forecast(api_client: TestClient):
    sub = _submission(api_client)
    line = _line_with_ai_invoices(sub)
    assert line["bp_invoices_dc"] == line["ai_invoices_dc"]
    assert line["invoices_is_edited"] is False
    assert line["invoices_edit_source"] == "AI_PREFILLED"
    assert line["bp_invoices_eur"] == round(line["bp_invoices_dc"] * line["fx_rate_to_eur"], 2)


def test_edit_and_reset_invoice_postings_leaves_cash_untouched(api_client: TestClient):
    sub = _submission(api_client)
    line = _line_with_ai_invoices(sub)
    ccy, sid = line["currency"], sub["submission_id"]
    new_val = round(line["ai_invoices_dc"] * 1.1 + 100, 2)

    # A value different from AI needs a reason (422), negative values are rejected (422).
    no_reason = api_client.patch(
        f"/api/submissions/{sid}/lines/{ccy}/invoices", json={"bp_invoices_dc": new_val}, headers=BP_HEADERS
    )
    assert no_reason.status_code == 422
    negative = api_client.patch(
        f"/api/submissions/{sid}/lines/{ccy}/invoices",
        json={"bp_invoices_dc": -1.0, "reason": "Negative is not allowed"},
        headers=BP_HEADERS,
    )
    assert negative.status_code == 422
    # Only the BP may edit.
    assert (
        api_client.patch(
            f"/api/submissions/{sid}/lines/{ccy}/invoices",
            json={"bp_invoices_dc": new_val, "reason": "Hedge manager attempt"},
            headers=HM_HEADERS,
        ).status_code
        == 403
    )

    res = api_client.patch(
        f"/api/submissions/{sid}/lines/{ccy}/invoices",
        json={"bp_invoices_dc": new_val, "reason": "Large tender invoiced early next month"},
        headers=BP_HEADERS,
    )
    assert res.status_code == 200
    edited = _line(res.json(), ccy)
    assert edited["bp_invoices_dc"] == new_val
    assert edited["ai_invoices_dc"] == line["ai_invoices_dc"]
    assert edited["invoices_is_edited"] is True
    assert edited["bp_invoices_reason"] == "Large tender invoiced early next month"
    assert edited["invoices_edit_source"] == "MODAL"
    # The cash forecast (settlement exposure) is unchanged.
    assert edited["bp_value_dc"] == line["bp_value_dc"]
    assert edited["is_edited"] is False
    assert res.json()["summary"]["edited_count"] == 0

    reset = api_client.post(f"/api/submissions/{sid}/lines/{ccy}/invoices/reset", headers=BP_HEADERS)
    assert reset.status_code == 200
    back = _line(reset.json(), ccy)
    assert back["bp_invoices_dc"] == line["ai_invoices_dc"]
    assert back["invoices_is_edited"] is False
    assert back["bp_invoices_reason"] is None

    trail = api_client.get("/api/audit/trail", headers={"X-Demo-Role": "auditor"}).json()
    actions = {e["action"] for e in trail["events"]}
    assert {"BP_INVOICES_EDITED", "BP_INVOICES_RESET_TO_AI"}.issubset(actions)


def test_submit_refuses_invoice_postings_edit_without_reason(api_client: TestClient):
    sub = _submission(api_client)
    line = _line_with_ai_invoices(sub)
    # Simulate a reason lost outside the API: the value differs from AI but no reason is stored.
    with get_engine().begin() as conn:
        conn.execute(
            text(
                'UPDATE "ARCF_SUBMISSION_LINES" SET "BP_INVOICES_DC" = :v, "BP_INVOICES_REASON" = NULL '
                'WHERE "SUB_LINE_ID" = :id'
            ),
            {"v": line["ai_invoices_dc"] + 500.0, "id": line["sub_line_id"]},
        )
    res = api_client.post(f"/api/submissions/{sub['submission_id']}/submit", headers=BP_HEADERS)
    assert res.status_code == 409
    assert "invoice postings" in res.json()["detail"]


def test_excel_import_with_only_invoice_postings_changes_is_confirmable(api_client: TestClient):
    sub = _submission(api_client)
    line = _line_with_ai_invoices(sub)
    ccy, sid = line["currency"], sub["submission_id"]

    exp = api_client.get(f"/api/submissions/{sid}/export-bp-template", headers=BP_HEADERS)
    wb = load_workbook(io.BytesIO(exp.content))
    ws = wb["BP Forecast Input"]
    new_val = round(line["ai_invoices_dc"] + 1234.56, 2)
    for r in range(3, ws.max_row + 1):
        if ws.cell(row=r, column=4).value == ccy:
            # The 7th template column holds the BP's invoice postings, prefilled with the current BP value.
            assert ws.cell(row=r, column=7).value == line["bp_invoices_dc"]
            ws.cell(row=r, column=7, value=new_val)
    buf = io.BytesIO()
    wb.save(buf)

    prev = api_client.post(
        f"/api/submissions/{sid}/import-preview",
        files={"file": ("bp.xlsx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        headers=BP_HEADERS,
    ).json()
    assert prev["changes"] == []
    changed = [r for r in prev["invoice_postings"] if r["changed"]]
    assert [r["currency"] for r in changed] == [ccy]
    assert changed[0]["requires_reason"] is True
    assert prev["requires_reason"] is True

    conf = api_client.post(
        f"/api/submissions/{sid}/import-confirm",
        json={"items": [{"currency": ccy, "bp_invoices_dc": new_val, "invoices_reason": "Tender billed next month"}]},
        headers=BP_HEADERS,
    )
    assert conf.status_code == 200
    stored = _line(conf.json(), ccy)
    assert stored["bp_invoices_dc"] == new_val
    assert stored["invoices_edit_source"] == "EXCEL_IMPORT"
    assert stored["bp_value_dc"] == line["bp_value_dc"]

    # A cash item still needs its reason; an empty item is refused.
    bad = api_client.post(
        f"/api/submissions/{sid}/import-confirm",
        json={"items": [{"currency": ccy, "bp_value_dc": 10.0}]},
        headers=BP_HEADERS,
    )
    assert bad.status_code == 422
    empty = api_client.post(
        f"/api/submissions/{sid}/import-confirm", json={"items": [{"currency": ccy}]}, headers=BP_HEADERS
    )
    assert empty.status_code == 422


def test_monitoring_uses_the_open_submission_for_the_bp_point(api_client: TestClient):
    sub = _submission(api_client)
    line = _line_with_ai_invoices(sub)
    ccy = line["currency"]
    new_val = round(line["ai_invoices_dc"] + 777.0, 2)
    api_client.patch(
        f"/api/submissions/{sub['submission_id']}/lines/{ccy}/invoices",
        json={"bp_invoices_dc": new_val, "reason": "Distributor order moved forward"},
        headers=BP_HEADERS,
    )

    mon = api_client.get(f"/api/cycles/{CYCLE}/monitoring?segment=all_incl_eur", headers=HM_HEADERS).json()
    item = next(c for c in mon["currencies"] if c["currency"] == ccy)
    open_point = next(p for p in item["invoice_series"] if p["origin_cycle"] == CYCLE)
    assert open_point["bp_forecast"] == new_val
    assert open_point["actual"] is None

    # Portfolio point of the open month: sum of the submission BP values in EUR.
    port_open = next(p for p in mon["portfolio_invoice_series"] if p["origin_cycle"] == CYCLE)
    fresh = _submission(api_client)
    if all(ln["bp_invoices_dc"] is not None for ln in fresh["lines"]):
        expected = round(sum(ln["bp_invoices_dc"] * ln["fx_rate_to_eur"] for ln in fresh["lines"]), 2)
        assert port_open["bp_forecast"] == pytest.approx(expected, abs=0.05)


def test_approval_snapshot_and_treasury_export_carry_invoice_postings(api_client: TestClient):
    sub = _submission(api_client)
    line = _line_with_ai_invoices(sub)
    ccy, sid = line["currency"], sub["submission_id"]
    new_val = round(line["ai_invoices_dc"] + 2000.0, 2)
    api_client.patch(
        f"/api/submissions/{sid}/lines/{ccy}/invoices",
        json={"bp_invoices_dc": new_val, "reason": "Year-end shipment pulled in"},
        headers=BP_HEADERS,
    )
    assert api_client.post(f"/api/submissions/{sid}/submit", headers=BP_HEADERS).status_code == 200
    ap = api_client.post(f"/api/submissions/{sid}/approve", headers=HM_HEADERS)
    assert ap.status_code == 200
    approval_id = ap.json()["approval_id"]

    cons = api_client.get(f"/api/cycles/{CYCLE}/submission", headers=BP_HEADERS).json()
    row = next(r for r in cons["approval"]["snapshot"]["rows"] if r["currency"] == ccy)
    assert row["ai_invoices_dc"] == line["ai_invoices_dc"]
    assert row["bp_invoices_dc"] == new_val
    assert row["invoices_is_edited"] is True
    assert row["bp_invoices_reason"] == "Year-end shipment pulled in"

    xlsx = api_client.post(f"/api/approvals/{approval_id}/export?format=xlsx", headers=HM_HEADERS)
    assert xlsx.status_code == 200
    ws = load_workbook(io.BytesIO(xlsx.content))["Treasury Handoff"]
    # The table header is the row whose 4th cell is "Currency" (the meta block above also has a
    # "Company Code" label in column 1).
    header_row = next(r for r in range(1, ws.max_row + 1) if ws.cell(row=r, column=4).value == "Currency")
    headers = [ws.cell(row=header_row, column=c).value for c in range(1, ws.max_column + 1)]
    col = headers.index("Approved Expected Invoice Postings next month (DC)") + 1
    ccy_col = headers.index("Currency") + 1
    data_row = next(r for r in range(header_row + 1, ws.max_row + 1) if ws.cell(row=r, column=ccy_col).value == ccy)
    assert ws.cell(row=data_row, column=col).value == new_val

    csv_res = api_client.post(f"/api/approvals/{approval_id}/export?format=csv", headers=HM_HEADERS)
    assert "approved_invoices_dc" in csv_res.text


def test_backfill_fills_lines_created_before_the_columns(api_client: TestClient):
    from app.db.schema import backfill_submission_invoices

    sub = _submission(api_client)
    line = _line_with_ai_invoices(sub)
    with get_engine().begin() as conn:
        conn.execute(
            text(
                'UPDATE "ARCF_SUBMISSION_LINES" SET "AI_INVOICES_DC" = NULL, "BP_INVOICES_DC" = NULL, '
                '"INVOICES_EDIT_SOURCE" = NULL WHERE "SUB_LINE_ID" = :id'
            ),
            {"id": line["sub_line_id"]},
        )
        assert backfill_submission_invoices(conn) == 1
        assert backfill_submission_invoices(conn) == 0
    again = _line(_submission(api_client), line["currency"])
    assert again["ai_invoices_dc"] == line["ai_invoices_dc"]
    assert again["bp_invoices_dc"] == line["ai_invoices_dc"]
    assert again["invoices_edit_source"] == "AI_PREFILLED"


def test_revision_copies_the_bp_invoice_postings_value(api_client: TestClient):
    sub = _submission(api_client)
    line = _line_with_ai_invoices(sub)
    ccy, sid = line["currency"], sub["submission_id"]
    new_val = round(line["ai_invoices_dc"] + 321.0, 2)
    api_client.patch(
        f"/api/submissions/{sid}/lines/{ccy}/invoices",
        json={"bp_invoices_dc": new_val, "reason": "Service contract renewal billed"},
        headers=BP_HEADERS,
    )
    assert api_client.post(f"/api/submissions/{sid}/submit", headers=BP_HEADERS).status_code == 200
    rej = api_client.post(
        f"/api/submissions/{sid}/reject",
        json={"comment": "Please double-check the invoice postings estimate.", "flagged_currencies": [ccy]},
        headers=HM_HEADERS,
    )
    assert rej.status_code == 200
    v2 = api_client.post(f"/api/submissions/{sid}/start-revision", headers=BP_HEADERS).json()
    copied = _line(v2, ccy)
    assert copied["bp_invoices_dc"] == new_val
    assert copied["ai_invoices_dc"] == line["ai_invoices_dc"]
    assert copied["bp_invoices_reason"] == "Service contract renewal billed"
    assert copied["invoices_is_edited"] is True


def test_revision_prefills_invoice_postings_left_empty_by_the_backfill(api_client: TestClient):
    """A line marked NOT_ENTERED (submitted before the invoice postings existed) gets the AI value in v + 1.

    Without the prefill the revision would start with empty invoice postings, which submit does
    not flag, so the approval and the Treasury export would carry no invoice-postings value.
    """
    sub = _submission(api_client)
    line = _line_with_ai_invoices(sub)
    ccy, sid = line["currency"], sub["submission_id"]
    assert api_client.post(f"/api/submissions/{sid}/submit", headers=BP_HEADERS).status_code == 200
    # State the startup backfill leaves on a submitted line from before the feature.
    with get_engine().begin() as conn:
        conn.execute(
            text(
                'UPDATE "ARCF_SUBMISSION_LINES" SET "BP_INVOICES_DC" = NULL, '
                '"INVOICES_EDIT_SOURCE" = \'NOT_ENTERED\' WHERE "SUBMISSION_ID" = :sid'
            ),
            {"sid": sid},
        )
    rej = api_client.post(
        f"/api/submissions/{sid}/reject",
        json={"comment": "Please add the invoice postings estimate.", "flagged_currencies": [ccy]},
        headers=HM_HEADERS,
    )
    assert rej.status_code == 200
    v2 = api_client.post(f"/api/submissions/{sid}/start-revision", headers=BP_HEADERS).json()
    copied = _line(v2, ccy)
    assert copied["bp_invoices_dc"] == line["ai_invoices_dc"]
    assert copied["invoices_edit_source"] == "AI_PREFILLED"
    assert copied["invoices_is_edited"] is False
