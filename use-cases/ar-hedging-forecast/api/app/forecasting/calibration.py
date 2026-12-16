"""Ranges of a forecast, calibrated on the errors of past forecasts.

Which past forecasts count: complete runs of the same company code and variant, with a sales plan when the
variant uses one, forecast on the cut-off of the calendar; the latest of each cycle. Runs of the application
made before ``BAND_N_PAST_OBS`` existed are left out: their deviations came from another calculation. The
real receipts are read from the bank table, for closed months only; a closed month without lines of a
currency is a receipt of 0.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .segments import SEGMENT_ALL, SEGMENT_HEDGED
from .uncertainty import calibrate_total_band, invert_ind_sd

logger = logging.getLogger(__name__)

PAST_COLUMNS: List[str] = ["ORIGIN_CYCLE", "TARGET_MONTH", "H", "SEGMENT", "FORECAST", "ACTUAL", "IND_SD"]
RUN_TYPE_FULL = "FULL_PIPELINE"
RUN_TYPE_SEED = "INITIAL_SEED"
COMPLETE_RUN_TYPES: Tuple[str, ...] = (RUN_TYPE_FULL, RUN_TYPE_SEED)


def closed_months(bank_actuals: pd.DataFrame, data_until: Optional[str] = None) -> List[str]:
    """Months whose bank receipts are complete.

    Args:
        bank_actuals: rows with value_month.
        data_until: last day the loaded data covers (``YYYY-MM-DD``). A month is closed when the data
            covers its last working day (banks send no statement at weekends). Without it, the last month
            with bank lines counts as open.

    Returns:
        Sorted months ``YYYY-MM``.
    """
    if bank_actuals.empty:
        return []
    months = sorted(set(bank_actuals["value_month"].astype(str).str[:7]))
    if data_until is None:
        return months[:-1]
    last = pd.Timestamp(data_until)
    return [m for m in months if pd.offsets.BDay().rollback(pd.Period(m, "M").end_time.normalize()) <= last]


def actual_receipts(bank_actuals: pd.DataFrame, data_until: Optional[str] = None) -> Dict[Tuple[str, str], float]:
    """Real receipts per closed month and currency.

    Args:
        bank_actuals: rows with value_month, currency, actual_febep_dc.
        data_until: see ``closed_months``.

    Returns:
        Amounts in document currency for the currencies that ever had lines; a closed month without
        lines of one of them is 0.
    """
    if bank_actuals.empty:
        return {}
    months = closed_months(bank_actuals, data_until)
    currencies = sorted(set(bank_actuals["currency"].astype(str).str.strip().str.upper()))
    out = {(m, c): 0.0 for m in months for c in currencies}
    for r in bank_actuals.itertuples(index=False):
        key = (str(r.value_month)[:7], str(r.currency).strip().upper())
        if key in out:
            out[key] += float(r.actual_febep_dc)
    return out


def select_calibration_runs(
    runs: Sequence[Dict[str, Any]], *, variant: str, cutoffs: Dict[str, str], origin_cycle: str
) -> List[str]:
    """Run ids of the past forecasts that may calibrate a cycle, one per cycle.

    Args:
        runs: rows of ``ARCF_FORECAST_RUNS`` of the company code, any order.
        variant: variant of the current forecast.
        cutoffs: cut-off date of each cycle in the calendar (``YYYY-MM-DD``).
        origin_cycle: current cycle.

    Returns:
        Run ids.
    """
    latest: Dict[str, Dict[str, Any]] = {}
    for r in runs:
        cycle = str(r["origin_cycle"])
        if (
            cycle >= origin_cycle
            or r["variant"] != variant
            or r["run_type"] not in COMPLETE_RUN_TYPES
            or not bool(r["with_unlinked"])
            or (variant == "PLAN_ORG" and not r.get("plan_snapshot_date"))
            or cutoffs.get(cycle) != str(r["cutoff_date"])[:10]
        ):
            continue
        if cycle not in latest or str(r["created_at"]) > str(latest[cycle]["created_at"]):
            latest[cycle] = r
    return [r["run_id"] for r in latest.values()]


def _recount(lines: pd.DataFrame, row: Any) -> int:
    """Past errors that were available when a stored line was calibrated.

    Args:
        lines: all past lines.
        row: the line.

    Returns:
        Number of observations of the last level of the calibration.
    """
    if row.band_k_source == "PRIOR":
        return 0
    same = lines[
        (lines["currency"] == row.currency) & (lines["origin_cycle"] < row.origin_cycle) & (lines["target_month"] < row.origin_cycle)
    ]
    exact = int((same["horizon"] == row.horizon).sum())
    return max(exact, min(4, len(same))) if exact < 4 else exact


def line_sd(row: Any, lines: pd.DataFrame) -> Optional[float]:
    """Standard deviation of a stored line: the stored one, or the one recovered from its range.

    Args:
        row: forecast line with the run's band_method and run_type.
        lines: all past lines (to count past errors again).

    Returns:
        Deviation, or None when it cannot be recovered or comes from an earlier calculation.
    """
    if row.run_type == RUN_TYPE_FULL and pd.isna(row.band_n_past_obs):
        return None
    if pd.notna(row.ind_sd_dc) and float(row.ind_sd_dc) > 0.0:
        return float(row.ind_sd_dc)
    if float(row.ai_total_dc) <= 0.0:
        return 0.0
    plain = {c: None if pd.isna(getattr(row, c)) else float(getattr(row, c)) for c in ("half_width_80_dc", "band_k_factor", "p33_dc", "p50_dc", "p90_dc")}
    return invert_ind_sd(
        plain["half_width_80_dc"], plain["band_k_factor"], str(row.band_method),
        n_obs=None if pd.isna(row.band_n_past_obs) else int(row.band_n_past_obs),
        p33=plain["p33_dc"], p50=plain["p50_dc"], p90=plain["p90_dc"], recount=_recount(lines, row),
    )


def build_past_frame(
    line_rows: Sequence[Dict[str, Any]],
    segment_rows: Sequence[Dict[str, Any]],
    bank_actuals: pd.DataFrame,
    *,
    with_unlinked: bool = True,
    data_until: Optional[str] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Past forecasts and real receipts, in the form ``calibrate_total_band`` expects.

    Args:
        line_rows: stored lines of the selected runs, with band_method and run_type of the run.
        segment_rows: stored totals of the same runs.
        bank_actuals: monthly bank receipts.
        with_unlinked: False removes the unlinked receipts from the past forecasts and deviations.
        data_until: see ``closed_months``.

    Returns:
        (frame ``PAST_COLUMNS``, warnings about the lines that were left out).
    """
    if not line_rows:
        return pd.DataFrame(columns=PAST_COLUMNS), []
    lines = pd.DataFrame(line_rows)
    actual = actual_receipts(bank_actuals, data_until)
    closed = set(closed_months(bank_actuals, data_until))
    rows: List[Dict[str, Any]] = []
    lost: Dict[str, int] = {}
    for r in lines.itertuples(index=False):
        sd = line_sd(r, lines)
        if sd is None:
            lost[str(r.origin_cycle)] = lost.get(str(r.origin_cycle), 0) + 1
            continue
        if str(r.target_month) not in closed:
            continue
        unlinked, share_u = float(r.ai_unlinked_cash), _share(r.share_var_u)
        rows.append(
            {
                "ORIGIN_CYCLE": str(r.origin_cycle), "TARGET_MONTH": str(r.target_month), "H": int(r.horizon), "SEGMENT": str(r.currency),
                "FORECAST": float(r.ai_total_dc) - (0.0 if with_unlinked else unlinked),
                "ACTUAL": actual.get((str(r.target_month), str(r.currency)), 0.0),
                "IND_SD": sd * (1.0 if with_unlinked else float(np.sqrt(1.0 - share_u))),
            }
        )
    rows += _past_segments(lines, segment_rows, actual, closed, with_unlinked)
    warnings = [f"{n} past lines of cycle {c} left out of the range calibration (their deviation is not known)." for c, n in sorted(lost.items())]
    for message in warnings:
        logger.warning("%s", message)
    return pd.DataFrame(rows, columns=PAST_COLUMNS), warnings


def build_invoice_past_frame(
    line_rows: Sequence[Dict[str, Any]], posted: Dict[Tuple[str, str], float], closed: Sequence[str]
) -> pd.DataFrame:
    """Past invoice postings forecasts and the invoices really posted, in the form ``calibrate_total_band`` expects.

    Only lines that stored both an invoice forecast (``ai_invoices_dc``) and its deviation
    (``inv_ind_sd_dc``) count: runs made before the invoice range existed are left out, never guessed.

    Args:
        line_rows: stored lines of the selected runs (lower-case columns).
        posted: {(month ``YYYY-MM``, currency): invoices posted} (``db.actuals.posted_invoices``).
        closed: closed months; a closed month without invoices of a currency is 0.

    Returns:
        Frame ``PAST_COLUMNS`` with one row per currency line (no totals).
    """
    closed_set = {str(m) for m in closed}
    rows: List[Dict[str, Any]] = []
    for r in line_rows:
        forecast, sd = r.get("ai_invoices_dc"), r.get("inv_ind_sd_dc")
        if forecast is None or sd is None or pd.isna(forecast) or pd.isna(sd) or str(r["target_month"]) not in closed_set:
            continue
        ccy = str(r["currency"]).strip().upper()
        rows.append(
            {
                "ORIGIN_CYCLE": str(r["origin_cycle"]), "TARGET_MONTH": str(r["target_month"]), "H": int(r["horizon"]), "SEGMENT": ccy,
                "FORECAST": float(forecast), "ACTUAL": float(posted.get((str(r["target_month"]), ccy), 0.0)), "IND_SD": float(sd),
            }
        )
    return pd.DataFrame(rows, columns=PAST_COLUMNS)


def _share(value: Any) -> float:
    """Variance share between 0 and 1; missing is 0."""
    return 0.0 if value is None or pd.isna(value) else float(np.clip(float(value), 0.0, 1.0))


def _past_segments(
    lines: pd.DataFrame, segment_rows: Sequence[Dict[str, Any]], actual: Dict[Tuple[str, str], float], closed: set, with_unlinked: bool
) -> List[Dict[str, Any]]:
    """Past totals with their real receipts, in EUR at the rate of their run."""
    rows = []
    for s in segment_rows:
        if str(s["target_month"]) not in closed:
            continue
        own = lines[(lines["run_id"] == s["run_id"]) & (lines["horizon"] == int(s["horizon"]))]
        if s["segment"] == SEGMENT_HEDGED:
            own = own[own["is_hedged_fx"].astype(bool)]
        elif s["segment"] != SEGMENT_ALL:
            continue
        fx = own["fx_rate_to_eur"].astype(float)
        unlinked = float((own["ai_unlinked_cash"].astype(float) * fx).sum())
        rows.append(
            {
                "ORIGIN_CYCLE": str(s["origin_cycle"]), "TARGET_MONTH": str(s["target_month"]), "H": int(s["horizon"]), "SEGMENT": str(s["segment"]),
                "FORECAST": float(s["forecast_eur"]) - (0.0 if with_unlinked else unlinked),
                "ACTUAL": float(sum(actual.get((str(s["target_month"]), c), 0.0) * f for c, f in zip(own["currency"], fx))),
                "IND_SD": float(s["ind_sd_eur"]) * (1.0 if with_unlinked else float(np.sqrt(1.0 - _share(s.get("share_var_u"))))),
            }
        )
    return rows


def calibrate_cycle(
    current: pd.DataFrame, past: pd.DataFrame, *, origin_cycle: str, method: str
) -> Dict[Tuple[int, str], Dict[str, Any]]:
    """Ranges of every line and total of a cycle.

    Args:
        current: rows with H, TARGET_MONTH, SEGMENT (currency or total), FORECAST, IND_SD.
        past: ``build_past_frame`` output.
        origin_cycle: cycle month.
        method: calibration method.

    Returns:
        {(months ahead, segment): columns of ``calibrate_total_band``}.
    """
    frame = current.assign(ORIGIN_CYCLE=origin_cycle).reset_index(drop=True)
    cal = calibrate_total_band(frame, past, cut_cycle=origin_cycle, method=method, donor_mode="none")
    return {(int(r["H"]), str(r["SEGMENT"])): r for r in cal.to_dict("records")}
