"""Calibrated P10-P90 range of the AI invoice postings of a cycle, and its columns in ``ARCF_FORECAST_LINES``.

The invoice postings forecast (``AI_INVOICES_DC``: layers B + C invoiced in the target month) gets its own
range, built like the cash range in two steps:

1. a deviation before calibration, ``INV_IND_SD`` (``invoice_uncertainty.propagate_invoice_uncertainty``);
2. a factor k learned on past invoice forecasts of the same company code against the invoices really posted
   (``db.actuals.posted_invoices``), with ``uncertainty.calibrate_total_band``. Cash and invoices have
   their own k: an error in the payment timing says nothing about an error in the invoiced amount.

Example: AI invoice postings 5.9 M, INV_IND_SD 0.4 M and k = 1.3 give an 80 % half-width of about
t(0.90) * 1.3 * 0.4 M = 0.7 M, so P10 = 5.2 M and P90 = 6.6 M.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ..db import repository as repo
from ..db.actuals import posted_invoices
from .calibration import build_invoice_past_frame, calibrate_cycle, closed_months, select_calibration_runs
from .hana_sources import fetch_data_until
from .uncertainty import derive_invoice_confidence

Bands = Dict[Tuple[int, str], Dict[str, Any]]


def past_invoice_forecasts(
    company_code: str, *, variant: str, origin_cycle: str, cutoffs: Dict[str, str], bank_actuals: pd.DataFrame
) -> pd.DataFrame:
    """Past invoice postings forecasts and real invoices that calibrate the invoice range of a cycle.

    The same runs as the cash calibration are used (``calibration.select_calibration_runs``); a month counts
    once its bank data is closed, as for cash.

    Args:
        company_code: company code.
        variant: variant of the current forecast.
        origin_cycle: current cycle.
        cutoffs: cut-off date of each cycle in the calendar.
        bank_actuals: monthly bank receipts (only used to know which months are closed).

    Returns:
        Frame ``calibration.PAST_COLUMNS``; empty when no past run stored an invoice deviation.
    """
    run_ids = select_calibration_runs(repo.list_company_runs(company_code), variant=variant, cutoffs=cutoffs, origin_cycle=origin_cycle)
    if not run_ids:
        return build_invoice_past_frame([], {}, [])
    closed = closed_months(bank_actuals, fetch_data_until(company_code))
    return build_invoice_past_frame(repo.get_lines_of_runs(run_ids), posted_invoices(company_code), closed)


def calibrate_invoice_lines(lines: pd.DataFrame, past: pd.DataFrame, *, origin_cycle: str, method: str) -> Bands:
    """Calibrated invoice range of every currency line of a cycle that has an invoice forecast.

    Args:
        lines: ``CycleResult.lines`` (H, TARGET_MONTH, CCY, INVOICES_DC, INV_IND_SD).
        past: ``past_invoice_forecasts`` output.
        origin_cycle: cycle month.
        method: calibration method (same as the cash range).

    Returns:
        {(months ahead, currency): columns of ``calibrate_total_band``}; lines without invoice forecast are
        not in it.
    """
    if lines.empty or "INV_IND_SD" not in lines:
        return {}
    has = lines["INVOICES_DC"].notna() & lines["INV_IND_SD"].notna()
    current = lines.loc[has, ["H", "TARGET_MONTH", "CCY", "INVOICES_DC", "INV_IND_SD"]].rename(
        columns={"CCY": "SEGMENT", "INVOICES_DC": "FORECAST", "INV_IND_SD": "IND_SD"}
    )
    if current.empty:
        return {}
    current["FORECAST"] = current["FORECAST"].astype(float)
    current["IND_SD"] = current["IND_SD"].astype(float)
    return calibrate_cycle(current, past, origin_cycle=origin_cycle, method=method)


def invoice_line_fields(forecast: Optional[float], ind_sd: Optional[float], shares: Dict[str, float], band: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Columns ``INV_*`` of one forecast line.

    Args:
        forecast: AI invoice postings of the line (None when there is no invoice forecast).
        ind_sd: invoice deviation before calibration.
        shares: ``uncertainty.compute_invoice_variance_shares`` output.
        band: row of ``calibrate_invoice_lines`` for the line, or None.

    Returns:
        Lower-case column values; the range columns are None when there is no band (never invented).
    """
    empty = {
        "inv_ind_sd_dc": None, "inv_p10_dc": None, "inv_p33_dc": None, "inv_p90_dc": None, "inv_half_width_80_dc": None,
        "inv_confidence_tier": None, "inv_confidence_reason": None, "inv_band_k_source": None, "inv_band_k_factor": None,
        "inv_band_n_past_obs": None, "inv_share_var_b": None, "inv_share_var_plan": None, "inv_share_var_c0": None,
    }
    if forecast is None or band is None:
        return empty
    half = float(band["HALF_WIDTH_80"])
    tier, reason = derive_invoice_confidence(float(forecast), half)
    return {
        "inv_ind_sd_dc": None if ind_sd is None else round(float(ind_sd), 2),
        "inv_p10_dc": round(float(band["P10"]), 2), "inv_p33_dc": round(float(band["P33"]), 2), "inv_p90_dc": round(float(band["P90"]), 2),
        "inv_half_width_80_dc": round(half, 2), "inv_confidence_tier": tier, "inv_confidence_reason": reason,
        "inv_band_k_source": str(band["K_SOURCE"]), "inv_band_k_factor": float(band["K_FACTOR"]),
        "inv_band_n_past_obs": int(band["N_PAST_OBS"]),
        "inv_share_var_b": shares.get("inv_share_var_b"), "inv_share_var_plan": shares.get("inv_share_var_plan"),
        "inv_share_var_c0": shares.get("inv_share_var_c0"),
    }


def invoice_band_columns() -> List[str]:
    """Names of the ``INV_*`` columns written by ``invoice_line_fields`` (lower case)."""
    return list(invoice_line_fields(None, None, {}, None).keys())

