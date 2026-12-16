"""The BP's expected invoice postings for next month, read from an Excel upload, must never become the cash forecast.

All values are SYNTHETIC test data.

Run with:
    PYTHONPATH=api .venv/bin/python -m pytest tests/unit/test_excel_invoice_column.py -q
"""

import io

from openpyxl import Workbook

from app.services.excel_service import parse_bp_template_xlsx

FORECAST_LINES = [
    {"currency": "GBP", "horizon": 1, "ai_total_dc": 1000.0, "ai_invoices_dc": 800.0, "p10_dc": 900.0, "p90_dc": 1100.0},
]
SUBMISSION = {"lines": [{"currency": "GBP", "bp_value_dc": 1000.0, "bp_reason": ""}]}


def _template(headers, row) -> bytes:
    """A one-row workbook shaped like the customer's BP template (header row + one AR line)."""
    wb = Workbook()
    ws = wb.active
    ws.append(headers)
    ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_customer_template_invoice_postings_are_read_as_invoices_not_cash():
    """A real BP template (only the invoice postings filled) leaves the cash forecast unchanged."""
    data = _template(
        ["AR/AP", "BG", "ICA/Third", "CCY", 'Adjustment on "Expected Settlement Exposure"',
         "Expected invoice postings in next month", 'Adjustment on "Expected Open Item Exposure"', "Companycode"],
        ["AR", "BG1", "Third", "GBP", None, 650.0, None, "CC01"],
    )
    out = parse_bp_template_xlsx(file_bytes=data, submission=SUBMISSION, forecast_lines=FORECAST_LINES)
    assert out["changes"] == []
    assert out["unchanged_currencies"] == ["GBP"]
    assert out["invoice_postings"] == [
        {
            "currency": "GBP",
            "bp_expected_invoices_dc": 650.0,
            "ai_invoices_dc": 800.0,
            # The test submission has no stored BP value for the invoice postings yet.
            "current_bp_invoices_dc": None,
            "changed": True,
            "requires_reason": True,
            "existing_reason": "",
        }
    ]
    # The invoice postings are stored now, so the old "not stored yet" warning is gone.
    assert not any("store" in w for w in out["warnings"])
    assert out["requires_reason"] is True


INVOICE_ONLY_HEADERS = ["AR/AP", "BG", "ICA/Third", "CCY", "Expected invoice postings in next month"]


def test_invoice_postings_equal_to_current_bp_value_are_not_a_change():
    """An invoice-postings value equal to the stored BP value is read but flagged unchanged, no reason needed."""
    submission = {"lines": [{"currency": "GBP", "bp_value_dc": 1000.0, "bp_invoices_dc": 700.0,
                             "bp_invoices_reason": "Large order shipped early"}]}
    out = parse_bp_template_xlsx(
        file_bytes=_template(INVOICE_ONLY_HEADERS, ["AR", "BG1", "Third", "GBP", 700.0]),
        submission=submission,
        forecast_lines=FORECAST_LINES,
    )
    row = out["invoice_postings"][0]
    assert row["changed"] is False
    assert row["requires_reason"] is False
    assert row["existing_reason"] == "Large order shipped early"
    assert out["requires_reason"] is False


def test_invoice_postings_back_to_ai_value_need_no_reason():
    """Moving the invoice postings back to the AI invoice forecast is a change without a mandatory reason."""
    submission = {"lines": [{"currency": "GBP", "bp_value_dc": 1000.0, "bp_invoices_dc": 700.0}]}
    out = parse_bp_template_xlsx(
        file_bytes=_template(INVOICE_ONLY_HEADERS, ["AR", "BG1", "Third", "GBP", 800.0]),
        submission=submission,
        forecast_lines=FORECAST_LINES,
    )
    row = out["invoice_postings"][0]
    assert row["changed"] is True
    assert row["requires_reason"] is False


def test_negative_invoice_postings_are_rejected_with_a_warning():
    """A negative invoice-posting value is skipped and reported."""
    out = parse_bp_template_xlsx(
        file_bytes=_template(INVOICE_ONLY_HEADERS, ["AR", "BG1", "Third", "GBP", -5.0]),
        submission=SUBMISSION,
        forecast_lines=FORECAST_LINES,
    )
    assert out["invoice_postings"] == []
    assert any("negative expected invoice postings" in w for w in out["warnings"])


def test_settlement_adjustment_changes_cash():
    """The settlement adjustment is applied on top of the AI cash forecast."""
    data = _template(
        ["AR/AP", "BG", "ICA/Third", "CCY", 'Adjustment on "Expected Settlement Exposure"'],
        ["AR", "BG1", "Third", "GBP", -100.0],
    )
    out = parse_bp_template_xlsx(file_bytes=data, submission=SUBMISSION, forecast_lines=FORECAST_LINES)
    assert out["changes"][0]["proposed_bp_dc"] == 900.0


def test_invoice_postings_on_a_line_without_bp_value_are_always_saved():
    """A line with no stored BP value (e.g. marked NOT_ENTERED) saves any Excel value, also the AI value.

    Comparing against the AI value instead would mark an Excel equal to the AI forecast as
    unchanged, so the BP's accepted value would never be stored.
    """
    submission = {"lines": [{"currency": "GBP", "bp_value_dc": 1000.0, "bp_invoices_dc": None}]}
    out = parse_bp_template_xlsx(
        file_bytes=_template(INVOICE_ONLY_HEADERS, ["AR", "BG1", "Third", "GBP", 800.0]),
        submission=submission,
        forecast_lines=FORECAST_LINES,
    )
    row = out["invoice_postings"][0]
    assert row["current_bp_invoices_dc"] is None
    assert row["changed"] is True
    # Equal to the AI forecast, so no reason is needed.
    assert row["requires_reason"] is False
