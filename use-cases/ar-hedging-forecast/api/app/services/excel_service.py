"""Excel (.xlsx) & CSV import/export for BP templates and Treasury hand-off packages.

* BP Template Export (.xlsx): matches the standard grouped-header BP Excel
  layout (``Settlement exposure`` / ``Open item exposure``) plus a read-only
  ``AI Reference (Immutable)`` sheet so BPs can review without altering their
  spreadsheet workflow.
* BP Template Import (.xlsx): parses uploaded BP spreadsheets without requiring
  extra reason columns, diffs every recognized currency against the immutable
  AI baseline, and returns a structured preview for the mandatory-reason modal.
  The expected invoice postings for next month (open item exposure) are
  previewed separately and never changes the cash forecast.
* Treasury Handoff Export (.xlsx and .csv): immutable approved exposure package
  in document currency and EUR equivalent with full audit traceability.
"""

from __future__ import annotations

import csv
import io
from typing import Any, Dict, List

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

NAVY = "1B365D"
SLATE = "335C67"
SUBHEADER = "D9E2EC"
STRIPE = "F4F7FA"
THIN = Side(style="thin", color="BCCCDC")
BORDER_ALL = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
NUM_FMT = "#,##0.00"
RATE_FMT = "0.000000"


def build_bp_template_xlsx(
    *,
    run: Dict[str, Any],
    submission: Dict[str, Any],
    forecast_lines: List[Dict[str, Any]],
) -> bytes:
    """Build the BP forecast Excel template (.xlsx) with immutable AI reference sheet."""
    wb = Workbook()

    # Sheet 1: BP Input Sheet (standard grouped headers)
    ws = wb.active
    ws.title = "BP Forecast Input"

    # Row 1: group headers, the two exposures Treasury hedges:
    # settlement exposure (cash settling next month) and open item exposure (incl. new invoices).
    ws.merge_cells("E1:F1")
    ws["E1"] = "Settlement exposure"
    ws.merge_cells("G1:H1")
    ws["G1"] = "Open item exposure"

    for col_idx in range(1, 11):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=NAVY if col_idx <= 6 else SLATE)
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = BORDER_ALL
    ws.row_dimensions[1].height = 24

    headers = [
        "AR/AP",
        "BG",
        "ICA/Third",
        "CCY",
        'Adjustment on "Expected Settlement Exposure"',
        "Expected cash receipts next month (AI + adjustment)",
        "Expected invoice postings in next month",
        'Adjustment on "Expected Open Item Exposure"',
        "Companycode",
        "Forecastmonth",
    ]
    for col_idx, label in enumerate(headers, 1):
        cell = ws.cell(row=2, column=col_idx, value=label)
        cell.font = Font(bold=True, color="102A43")
        cell.fill = PatternFill("solid", fgColor=SUBHEADER)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER_ALL
    ws.row_dimensions[2].height = 36

    sub_by_ccy = {ln["currency"]: ln for ln in submission.get("lines", [])}
    h1_lines = [ln for ln in forecast_lines if int(ln["horizon"]) == 1]

    for idx, fl in enumerate(h1_lines, start=3):
        ccy = fl["currency"]
        sl = sub_by_ccy.get(ccy)
        bp_val = float(sl["bp_value_dc"]) if sl else float(fl["ai_total_dc"])
        delta = float(sl["bp_delta_dc"]) if sl and sl["is_edited"] else None

        # Expected invoice postings (open item exposure): the BP's current final
        # value, which starts as the AI estimate (layers B + C) and keeps any BP edit. Without a
        # submission line the AI estimate is used.
        invoice_postings_value = sl.get("bp_invoices_dc") if sl else fl.get("ai_invoices_dc")
        values = [
            "AR",
            fl["bg"],
            "Third",
            ccy,
            delta,
            round(bp_val, 2),
            round(float(invoice_postings_value), 2) if invoice_postings_value is not None else None,
            None,
            fl["company_code"],
            fl["target_month"],
        ]
        for col_idx, val in enumerate(values, 1):
            c = ws.cell(row=idx, column=col_idx, value=val)
            c.border = BORDER_ALL
            if col_idx in (5, 6, 7, 8):
                c.number_format = NUM_FMT
                c.alignment = Alignment(horizontal="right")
            if idx % 2 == 0:
                c.fill = PatternFill("solid", fgColor=STRIPE)

    widths = [10, 10, 12, 10, 26, 26, 26, 26, 15, 16]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A3"

    # Sheet 2: Immutable AI Reference Breakdown
    ref = wb.create_sheet("AI Reference (Immutable)")
    ref_headers = [
        "Currency",
        "Target Month",
        "Open Invoices (DC)",
        "Open Sales Orders (DC)",
        "Sales Plan / Unordered (DC)",
        "Unlinked Cash Receipts (DC)",
        "AI Total Forecast (DC)",
        "AI P10 Low (DC)",
        "AI P90 High (DC)",
        "Confidence",
        "FX Rate to EUR",
        "AI Total (EUR)",
    ]
    for col_idx, label in enumerate(ref_headers, 1):
        cell = ref.cell(row=1, column=col_idx, value=label)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=NAVY)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER_ALL
    ref.row_dimensions[1].height = 30

    for idx, fl in enumerate(h1_lines, start=2):
        vals = [
            fl["currency"],
            fl["target_month"],
            float(fl["ai_open_invoices"]),
            float(fl["ai_open_orders"]),
            float(fl["ai_sales_plan"]),
            float(fl["ai_unlinked_cash"]),
            float(fl["ai_total_dc"]),
            float(fl["p10_dc"]) if fl.get("p10_dc") is not None else None,
            float(fl["p90_dc"]) if fl.get("p90_dc") is not None else None,
            fl["confidence_tier"],
            float(fl["fx_rate_to_eur"]),
            float(fl["ai_total_eur"]),
        ]
        for col_idx, val in enumerate(vals, 1):
            c = ref.cell(row=idx, column=col_idx, value=val)
            c.border = BORDER_ALL
            if col_idx in (3, 4, 5, 6, 7, 8, 9, 12):
                c.number_format = NUM_FMT
            elif col_idx == 11:
                c.number_format = RATE_FMT
    for col_idx in range(1, len(ref_headers) + 1):
        ref.column_dimensions[get_column_letter(col_idx)].width = 20
    ref.freeze_panes = "A2"

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def parse_bp_template_xlsx(
    *,
    file_bytes: bytes,
    submission: Dict[str, Any],
    forecast_lines: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Parse an uploaded BP Excel workbook and return changed currency rows for confirmation."""
    wb = load_workbook(io.BytesIO(file_bytes), data_only=True)
    ws = wb.active

    # Locate header row containing CCY
    header_row = None
    col_map: Dict[str, int] = {}
    for r_idx in range(1, min(15, ws.max_row + 1)):
        row_vals = [str(ws.cell(row=r_idx, column=c).value or "").strip() for c in range(1, ws.max_column + 1)]
        upper_vals = [v.upper() for v in row_vals]
        if "CCY" in upper_vals or "CURRENCY" in upper_vals:
            header_row = r_idx
            for c_idx, text_val in enumerate(upper_vals, start=1):
                if text_val in ("CCY", "CURRENCY"):
                    col_map["ccy"] = c_idx
                elif "AR/AP" in text_val:
                    col_map["ar_ap"] = c_idx
                elif "ICA" in text_val or "THIRD" in text_val:
                    col_map["ica_third"] = c_idx
                elif "COMPANY" in text_val:
                    col_map["company"] = c_idx
                elif "INVOICE POSTINGS" in text_val:
                    # Expected invoice postings: an invoice quantity, never the cash forecast.
                    col_map["invoices"] = c_idx
                elif "EXPECTED CASH RECEIPTS" in text_val:
                    col_map["expected"] = c_idx
                elif "ADJUSTMENT" in text_val and "SETTLEMENT" in text_val:
                    col_map["adj_settle"] = c_idx
                # The open item adjustment is not part of the cash forecast and is not mapped.
            break

    if header_row is None or "ccy" not in col_map:
        raise ValueError(
            "Could not find a valid BP forecast header row containing 'CCY' in the uploaded Excel file."
        )

    h1_by_ccy = {ln["currency"]: ln for ln in forecast_lines if int(ln["horizon"]) == 1}
    sub_by_ccy = {ln["currency"]: ln for ln in submission.get("lines", [])}

    changes: List[Dict[str, Any]] = []
    unchanged: List[str] = []
    warnings: List[str] = []
    invoice_postings: List[Dict[str, Any]] = []

    for r_idx in range(header_row + 1, ws.max_row + 1):
        raw_ccy = ws.cell(row=r_idx, column=col_map["ccy"]).value
        if not raw_ccy:
            continue
        ccy = str(raw_ccy).strip().upper()

        if "ar_ap" in col_map:
            ar_ap = str(ws.cell(row=r_idx, column=col_map["ar_ap"]).value or "").strip().upper()
            if ar_ap and ar_ap != "AR":
                warnings.append(f"Row {r_idx} ({ccy}): skipped non-AR row ({ar_ap}).")
                continue
        if "ica_third" in col_map:
            ica = str(ws.cell(row=r_idx, column=col_map["ica_third"]).value or "").strip().upper()
            if ica and ica != "THIRD":
                warnings.append(f"Row {r_idx} ({ccy}): skipped non-Third-Party row ({ica}).")
                continue
        if ccy not in h1_by_ccy:
            warnings.append(f"Row {r_idx}: unrecognized currency '{ccy}' skipped.")
            continue

        ai_val = float(h1_by_ccy[ccy]["ai_total_dc"])
        current_bp = float(sub_by_ccy[ccy]["bp_value_dc"]) if ccy in sub_by_ccy else ai_val
        p10 = h1_by_ccy[ccy].get("p10_dc")
        p90 = h1_by_ccy[ccy].get("p90_dc")

        inv_raw = ws.cell(row=r_idx, column=col_map["invoices"]).value if "invoices" in col_map else None
        if inv_raw is not None and str(inv_raw).strip() != "":
            inv_row = _invoice_posting_row(ccy, float(inv_raw), h1_by_ccy[ccy], sub_by_ccy.get(ccy))
            if inv_row is None:
                warnings.append(
                    f"Row {r_idx} ({ccy}): negative expected invoice postings {float(inv_raw):,.2f} ignored."
                )
            else:
                invoice_postings.append(inv_row)

        exp_raw = ws.cell(row=r_idx, column=col_map["expected"]).value if "expected" in col_map else None
        adj_raw = ws.cell(row=r_idx, column=col_map["adj_settle"]).value if "adj_settle" in col_map else None

        proposed: float
        if exp_raw is not None and str(exp_raw).strip() != "":
            proposed = round(float(exp_raw), 2)
        elif adj_raw is not None and str(adj_raw).strip() != "":
            proposed = round(ai_val + float(adj_raw), 2)
        else:
            unchanged.append(ccy)
            continue

        if proposed < 0:
            warnings.append(f"Row {r_idx} ({ccy}): negative forecast {proposed:,.2f} ignored.")
            continue

        delta_vs_ai = round(proposed - ai_val, 2)
        delta_pct = round((delta_vs_ai / ai_val) * 100.0, 2) if abs(ai_val) > 1e-6 else 0.0
        if abs(proposed - current_bp) < 0.01 and abs(delta_vs_ai) < 0.01:
            unchanged.append(ccy)
            continue

        changes.append(
            {
                "currency": ccy,
                "ai_baseline_dc": round(ai_val, 2),
                "current_bp_dc": round(current_bp, 2),
                "proposed_bp_dc": proposed,
                "delta_vs_ai_dc": delta_vs_ai,
                "delta_vs_ai_pct": delta_pct,
                "outside_p10_p90": bool(
                    (p10 is not None and proposed < float(p10))
                    or (p90 is not None and proposed > float(p90))
                ),
                "existing_reason": (sub_by_ccy[ccy].get("bp_reason") or "") if ccy in sub_by_ccy else "",
            }
        )

    return {
        "changes": changes,
        "unchanged_currencies": unchanged,
        "warnings": warnings,
        "invoice_postings": invoice_postings,
        "requires_reason": len(changes) > 0 or any(r["requires_reason"] for r in invoice_postings),
    }


def _invoice_posting_row(
    ccy: str,
    raw_value: float,
    forecast_line: Dict[str, Any],
    sub_line: Dict[str, Any] | None,
) -> Dict[str, Any] | None:
    """Preview row of one currency's expected invoice postings for next month.

    The invoice postings are the open item exposure and never change the cash forecast.

    Args:
        ccy: currency of the row.
        raw_value: value read from the Excel cell.
        forecast_line: horizon-1 forecast line of the currency (gives the AI invoice forecast).
        sub_line: current submission line, or None.

    Returns:
        None for a negative value (rejected). Otherwise a dict with ``currency``,
        ``bp_expected_invoices_dc`` (Excel value), ``ai_invoices_dc``, ``current_bp_invoices_dc``,
        ``changed`` (differs from the current BP value, or the line has no BP value yet), ``requires_reason`` (changed and differs
        from the AI value) and ``existing_reason``.
    """
    value = round(raw_value, 2)
    if value < 0:
        return None
    ai_inv = forecast_line.get("ai_invoices_dc")
    ai_inv = round(float(ai_inv), 2) if ai_inv is not None else None
    # Stored BP value of the line. A line without one (for example a line the startup backfill
    # marked NOT_ENTERED) has nothing to compare against, so any value in the Excel is a change
    # and is saved; otherwise a value equal to the AI forecast would be dropped silently.
    current = sub_line.get("bp_invoices_dc") if sub_line else None
    current = round(float(current), 2) if current is not None else None
    changed = current is None or abs(value - current) >= 0.01
    differs_from_ai = ai_inv is None or abs(value - ai_inv) >= 0.01
    return {
        "currency": ccy,
        "bp_expected_invoices_dc": value,
        "ai_invoices_dc": ai_inv,
        "current_bp_invoices_dc": current,
        "changed": changed,
        "requires_reason": changed and differs_from_ai,
        "existing_reason": (sub_line.get("bp_invoices_reason") or "") if sub_line else "",
    }


def _opt_float(value: Any) -> float | None:
    """Float or None (approvals made before the invoice postings were stored have no value)."""
    return None if value is None else float(value)


def build_treasury_export_xlsx(approval: Dict[str, Any]) -> bytes:
    """Build the immutable Treasury hand-off Excel workbook (.xlsx)."""
    snap = approval.get("snapshot") or {}
    rows = snap.get("rows") or []

    wb = Workbook()
    ws = wb.active
    ws.title = "Treasury Handoff"

    meta_rows = [
        ("Treasury Cash Forecast Handoff Package", ""),
        ("Approval ID", approval["approval_id"]),
        ("Submission ID", approval["submission_id"]),
        ("Origin Cycle", approval["origin_cycle"]),
        ("Company Code", approval["company_code"]),
        ("Approved By", approval["approved_by"]),
        ("Approved At (UTC)", str(approval["approved_at"])),
        ("Status", approval["status"]),
    ]
    for r_idx, (k, v) in enumerate(meta_rows, start=1):
        c1 = ws.cell(row=r_idx, column=1, value=k)
        c2 = ws.cell(row=r_idx, column=2, value=v)
        if r_idx == 1:
            c1.font = Font(bold=True, size=13, color=NAVY)
        else:
            c1.font = Font(bold=True, color="102A43")

    start_row = len(meta_rows) + 2
    headers = [
        "Company Code",
        "BG",
        "Segment",
        "Currency",
        "Target Month",
        "Approved Forecast (DC)",
        "FX Rate to EUR",
        "Approved Forecast (EUR)",
        "AI Baseline (DC)",
        "BP Delta (DC)",
        "BP Delta (%)",
        "Status",
        "BP Reason",
        # Open item exposure (expected invoice postings), appended so the cash columns keep their place.
        "AI Expected Invoice Postings next month (DC)",
        "Approved Expected Invoice Postings next month (DC)",
        "Invoice Postings Status",
        "Invoice Postings BP Reason",
    ]
    for col_idx, h in enumerate(headers, 1):
        c = ws.cell(row=start_row, column=col_idx, value=h)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor=NAVY)
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = BORDER_ALL
    ws.row_dimensions[start_row].height = 28

    for idx, r in enumerate(rows, start=start_row + 1):
        vals = [
            r["company_code"],
            r["bg"],
            "Hedged FX" if r["is_hedged_fx"] else "Domestic EUR",
            r["currency"],
            r["target_month"],
            float(r["approved_amount_dc"]),
            float(r["fx_rate_to_eur"]),
            float(r["approved_amount_eur"]),
            float(r["ai_baseline_dc"]),
            float(r["bp_delta_dc"]),
            float(r["bp_delta_pct"]) / 100.0,
            "Edited" if r["is_edited"] else "AI Accepted",
            r.get("bp_reason") or "",
            _opt_float(r.get("ai_invoices_dc")),
            _opt_float(r.get("bp_invoices_dc")),
            "Edited" if r.get("invoices_is_edited") else "AI Accepted",
            r.get("bp_invoices_reason") or "",
        ]
        for col_idx, v in enumerate(vals, 1):
            c = ws.cell(row=idx, column=col_idx, value=v)
            c.border = BORDER_ALL
            if col_idx in (6, 8, 9, 10, 14, 15):
                c.number_format = NUM_FMT
            elif col_idx == 7:
                c.number_format = RATE_FMT
            elif col_idx == 11:
                c.number_format = "0.0%"

    for col_idx in range(1, len(headers) + 1):
        ws.column_dimensions[get_column_letter(col_idx)].width = 42 if col_idx in (13, 17) else 20

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def build_treasury_export_csv(approval: Dict[str, Any]) -> str:
    """Build the immutable Treasury hand-off CSV package."""
    snap = approval.get("snapshot") or {}
    rows = snap.get("rows") or []
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "approval_id",
            "submission_id",
            "origin_cycle",
            "company_code",
            "bg",
            "segment",
            "currency",
            "target_month",
            "approved_amount_dc",
            "fx_rate_to_eur",
            "approved_amount_eur",
            "ai_baseline_dc",
            "bp_delta_dc",
            "bp_delta_pct",
            "is_edited",
            "bp_reason",
            "ai_invoices_dc",
            "approved_invoices_dc",
            "invoices_is_edited",
            "bp_invoices_reason",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                approval["approval_id"],
                approval["submission_id"],
                approval["origin_cycle"],
                r["company_code"],
                r["bg"],
                "HEDGED_FX" if r["is_hedged_fx"] else "DOMESTIC_EUR",
                r["currency"],
                r["target_month"],
                r["approved_amount_dc"],
                r["fx_rate_to_eur"],
                r["approved_amount_eur"],
                r["ai_baseline_dc"],
                r["bp_delta_dc"],
                r["bp_delta_pct"],
                r["is_edited"],
                r.get("bp_reason") or "",
                r.get("ai_invoices_dc"),
                r.get("bp_invoices_dc"),
                bool(r.get("invoices_is_edited")),
                r.get("bp_invoices_reason") or "",
            ]
        )
    return buf.getvalue()


def build_audit_overrides_xlsx(accuracy_data: Dict[str, Any]) -> bytes:
    """Build an Auditor Excel workbook (.xlsx) with Override & Deviation Evaluations + Summary."""
    wb = Workbook()

    # Sheet 1: Override & Deviation Evaluations
    ws = wb.active
    ws.title = "Override Evaluations"
    headers = [
        "Cycle",
        "Target Month",
        "Entity",
        "Currency",
        "Actual Bank Receipts (DC)",
        "AI Forecast (DC)",
        "BP Forecast (DC)",
        "Delta BP vs AI (DC)",
        "AI Error (%)",
        "BP Error (%)",
        "Verdict",
        "Edit Source",
        "Logged Reason",
    ]
    for col_idx, label in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col_idx, value=label)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=NAVY)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER_ALL
    ws.row_dimensions[1].height = 30

    evals = accuracy_data.get("override_evaluations") or []
    for idx, ev in enumerate(evals, start=2):
        vals = [
            ev["origin_cycle"],
            ev["target_month"],
            ev["company_code"],
            ev["currency"],
            ev["actual_dc"],
            ev["ai_forecast_dc"],
            ev["bp_forecast_dc"],
            ev["delta_dc"],
            (ev["ai_error_pct"] / 100.0) if ev["ai_error_pct"] is not None else None,
            (ev["bp_error_pct"] / 100.0) if ev["bp_error_pct"] is not None else None,
            ev["verdict"],
            ev["edit_source"],
            ev["reason"],
        ]
        for col_idx, v in enumerate(vals, 1):
            c = ws.cell(row=idx, column=col_idx, value=v)
            c.border = BORDER_ALL
            if col_idx in (5, 6, 7, 8):
                c.number_format = NUM_FMT
            elif col_idx in (9, 10):
                c.number_format = "0.0%"
            if idx % 2 == 0:
                c.fill = PatternFill("solid", fgColor=STRIPE)

    widths = [12, 14, 12, 10, 22, 20, 20, 20, 14, 14, 16, 18, 44]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A2"

    # Sheet 2: Accuracy Summary
    ws2 = wb.create_sheet("Accuracy Summary")
    ai_m = accuracy_data.get("ai_metrics") or {}
    bp_m = accuracy_data.get("bp_metrics") or {}
    sb = accuracy_data.get("override_scoreboard") or {}
    summary_rows = [
        ("Filter Scope", accuracy_data.get("currency_filter")),
        ("Unit", accuracy_data.get("unit")),
        ("Horizon (Months Ahead)", accuracy_data.get("horizon")),
        ("Months With Both Forecasts", ai_m.get("matched_months")),
        ("AI Model WAPE by Currency (%)", ai_m.get("wape_by_currency_pct")),
        ("AI Model WAPE, Currencies Netted (%)", ai_m.get("wape_pct")),
        ("AI Model Bias (%)", ai_m.get("bias_pct")),
        ("AI Months >+10% Over", f"{ai_m.get('months_over_10pct', 0)} / {ai_m.get('n_months', 0)}"),
        ("BP Adjusted WAPE by Currency (%)", bp_m.get("wape_by_currency_pct")),
        ("BP Adjusted WAPE, Currencies Netted (%)", bp_m.get("wape_pct")),
        ("BP Adjusted Bias (%)", bp_m.get("bias_pct")),
        ("Evaluated Overrides", sb.get("total_evaluated", 0)),
        ("AI Closer Count", sb.get("ai_closer", 0)),
        ("BP Closer Count", sb.get("bp_closer", 0)),
        ("Tie Count", sb.get("tie", 0)),
        ("P10–P90 Band Coverage (%)", accuracy_data.get("band_coverage_pct")),
    ]
    for r_idx, (k, v) in enumerate(summary_rows, start=1):
        c1 = ws2.cell(row=r_idx, column=1, value=k)
        c2 = ws2.cell(row=r_idx, column=2, value="N/A" if v is None else v)
        c1.font = Font(bold=True, color="102A43")
        c1.border = BORDER_ALL
        c2.border = BORDER_ALL
    ws2.column_dimensions["A"].width = 30
    ws2.column_dimensions["B"].width = 24

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
