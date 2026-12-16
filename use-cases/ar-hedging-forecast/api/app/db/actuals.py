"""Real figures added to the forecast lines when they are read: receipts, invoices and the current process.

A forecast run is immutable and is made before the month happens, so it cannot hold the receipts. They are
read from their own tables every time:
* bank receipts of closed months (``ARCF_DP_BANK_ACTUALS_MONTHLY``); the open month is never sent;
* invoices posted in closed months (``ARCF_DP_INVOICE``);
* figures of the customer's current process (``ARCF_BASELINE_EXPOSURE``), or the ones stored with the
  initial seed when that table has no row.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
from sqlalchemy import text

from ..forecasting.calibration import actual_receipts, closed_months
from ..forecasting.hana_sources import fetch_data_until, fetch_dp_bank_actuals_monthly
from .connection import get_engine, is_sqlite_engine, row_to_dict

Cell = Tuple[str, str]


def posted_invoices(company_code: str) -> Dict[Cell, float]:
    """Invoices posted per month and currency, without the reversed ones.

    Args:
        company_code: company code.

    Returns:
        {(month ``YYYY-MM``, currency): amount in document currency}.
    """
    engine = get_engine()
    yes, no = (1, 0) if is_sqlite_engine(engine) else (True, False)
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT SUBSTR("POSTING_DATE", 1, 7) AS posting_month, "CURRENCY" AS currency, SUM("AMOUNT_DC") AS amount_dc
                FROM "ARCF_DP_INVOICE"
                WHERE "COMPANY_CODE" = :co AND "ITEM_ROLE" = 'ROOT' AND "IN_WINDOW" = :yes AND "IS_REVERSED" = :no
                GROUP BY SUBSTR("POSTING_DATE", 1, 7), "CURRENCY"
                """
            ),
            {"co": company_code, "yes": yes, "no": no},
        ).mappings().all()
    return {(str(r["posting_month"]), str(r["currency"]).strip().upper()): float(r["amount_dc"] or 0.0) for r in map(row_to_dict, rows)}


def baseline_exposure(company_code: str) -> Dict[Cell, Dict[str, Any]]:
    """Figures of the current process per cycle and currency.

    Args:
        company_code: company code.

    Returns:
        {(cycle, currency): row of ``ARCF_BASELINE_EXPOSURE``}.
    """
    with get_engine().connect() as conn:
        rows = conn.execute(text('SELECT * FROM "ARCF_BASELINE_EXPOSURE" WHERE "COMPANY_CODE" = :co'), {"co": company_code}).mappings().all()
    return {(str(r["origin_cycle"]), str(r["currency"]).strip().upper()): r for r in map(row_to_dict, rows)}


def _money(value: Any) -> Optional[float]:
    """Amount rounded to cents, or None."""
    return None if value is None or pd.isna(value) else round(float(value), 2)


def overlay_actuals(lines: List[Dict[str, Any]], *, with_invoices: bool = False) -> List[Dict[str, Any]]:
    """Put the real figures into forecast lines.

    Args:
        lines: forecast lines (lower-case columns); they are changed in place.
        with_invoices: also read the posted invoices (a larger query).

    Returns:
        The same lines with actual_febep_dc / _eur, fbl5n_baseline_dc / _eur, bp_hist_expected_inv_dc and
        actual_invoices_dc of their own months. Open months have no real figures.
    """
    for company in sorted({str(ln["company_code"]) for ln in lines}):
        own = [ln for ln in lines if str(ln["company_code"]) == company]
        bank = fetch_dp_bank_actuals_monthly(company)
        until = fetch_data_until(company)
        receipts, closed = actual_receipts(bank, until), set(closed_months(bank, until))
        invoices = posted_invoices(company) if with_invoices else None
        baseline = baseline_exposure(company)
        for ln in own:
            _overlay_line(ln, receipts, closed, invoices, baseline)
    return lines


def _overlay_line(
    ln: Dict[str, Any], receipts: Dict[Cell, float], closed: Iterable[str], invoices: Optional[Dict[Cell, float]], baseline: Dict[Cell, Dict[str, Any]]
) -> None:
    """Put the real figures into one line."""
    month, ccy, fx = str(ln["target_month"]), str(ln["currency"]), float(ln["fx_rate_to_eur"])
    is_closed = month in closed
    received = receipts.get((month, ccy), 0.0) if is_closed else None
    ln["actual_febep_dc"] = _money(received)
    ln["actual_febep_eur"] = _money(None if received is None else received * fx)
    if invoices is not None:
        ln["actual_invoices_dc"] = _money(invoices.get((month, ccy), 0.0)) if is_closed else None
    else:
        ln["actual_invoices_dc"] = None
    row = baseline.get((str(ln["origin_cycle"]), ccy)) if int(ln["horizon"]) == 1 else None
    if row is not None:
        ln["fbl5n_baseline_dc"] = _money(row["receipts_dc"])
        ln["fbl5n_baseline_eur"] = _money(None if row["receipts_dc"] is None else float(row["receipts_dc"]) * fx)
        ln["bp_hist_expected_inv_dc"] = _money(row["expected_invoices_dc"])
