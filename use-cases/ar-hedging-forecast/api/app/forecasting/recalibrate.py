"""Recompute the ranges of a stored forecast without calling SAP-RPT-1.

It starts from the latest complete run of the cycle with the same variant and uses the same calibration as
the complete run, so both give the same range. Changing the variant needs a complete run: the recent average
of layer C cannot be rebuilt from stored totals.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..db import repository as repo
from .calibration import COMPLETE_RUN_TYPES, calibrate_cycle, line_sd
from .engine import VALID_VARIANTS, band_fields, calendar_cutoffs, past_forecasts, segment_record
from .hana_sources import fetch_dp_bank_actuals_monthly, fetch_dp_cycle_calendar
from .invoice_bands import calibrate_invoice_lines, invoice_line_fields, past_invoice_forecasts
from .segments import SEGMENT_HEDGED
from .uncertainty import CALIBRATION_METHODS, derive_confidence

_COPIED = (
    "target_month", "horizon", "bg", "currency", "is_hedged_fx", "ai_open_invoices", "ai_open_orders", "ai_sales_plan",
    "fx_rate_to_eur", "ai_invoices_dc",
)
_SHARES = ("share_var_a", "share_var_f_rate", "share_var_f_vol_b", "share_var_f_vol_c", "share_var_u")


def _base_run(origin_cycle: str, company_code: str, variant: str, with_unlinked: bool) -> Dict[str, Any]:
    """Latest complete run of the cycle that a recalibration may start from.

    Args:
        origin_cycle: cycle month.
        company_code: company code.
        variant: wanted variant.
        with_unlinked: whether the unlinked receipts are wanted.

    Returns:
        Row of ``ARCF_FORECAST_RUNS``.

    Raises:
        KeyError: the cycle has no run.
        ValueError: no complete run with that variant (or with unlinked receipts).
    """
    runs = [r for r in repo.list_company_runs(company_code) if r["origin_cycle"] == origin_cycle]
    if not runs:
        raise KeyError(f"Cycle {origin_cycle} not found for entity {company_code}")
    complete = [r for r in runs if r["run_type"] in COMPLETE_RUN_TYPES and r["variant"] == variant]
    if not complete:
        raise ValueError(
            f"Cycle {origin_cycle} has no complete run with variant {variant}. Run the full RPT forecast with that variant."
        )
    usable = [r for r in complete if r["with_unlinked"] or not with_unlinked]
    if not usable:
        raise ValueError(f"The complete runs of cycle {origin_cycle} have no unlinked receipts. Run the full RPT forecast with them.")
    return usable[-1]


def _without_unlinked(sd: float, share_u: Optional[float], with_unlinked: bool) -> float:
    """Deviation with or without the part of the unlinked receipts."""
    return sd if with_unlinked else sd * float(np.sqrt(max(0.0, 1.0 - float(share_u or 0.0))))


def _shares_without_u(line: Dict[str, Any]) -> Dict[str, float]:
    """Variance shares of the parts that stay when the unlinked receipts are taken out."""
    rest = 1.0 - float(line.get("share_var_u") or 0.0)
    return {c: round(float(line.get(c) or 0.0) / rest, 4) if c != "share_var_u" and rest > 0 else 0.0 for c in _SHARES}


def run_recalibrate(
    *,
    origin_cycle: str,
    company_code: str,
    variant: str = "PLAN_ORG",
    band_method: str = "rms_student_t",
    with_unlinked: bool = True,
    actor_user: str = "system",
    actor_role: str = "hedge_manager",
) -> Dict[str, Any]:
    """Recompute the ranges of a cycle and store them as a new run.

    Args:
        origin_cycle: cycle month.
        company_code: company code.
        variant: variant of the stored complete run.
        band_method: calibration method.
        with_unlinked: False takes the unlinked receipts out of the forecast.
        actor_user: display name for the audit trail.
        actor_role: role for the audit trail.

    Returns:
        Summary of the new run.

    Raises:
        KeyError: the cycle has no run.
        ValueError: unknown variant or method, no complete run to start from, or a stored line whose
            deviation is not known.
    """
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}; expected one of {VALID_VARIANTS}")
    if band_method not in CALIBRATION_METHODS:
        raise ValueError(f"Unsupported band_method {band_method!r}; expected one of {CALIBRATION_METHODS}")
    base = _base_run(origin_cycle, company_code, variant, with_unlinked)
    base_lines = repo.get_lines_of_runs([base["run_id"]])
    frame = pd.DataFrame(base_lines)
    deviations = [line_sd(r, frame) for r in frame.itertuples(index=False)]
    if any(sd is None for sd in deviations):
        raise ValueError(f"The stored run of cycle {origin_cycle} has lines without a known deviation. Run the full RPT forecast.")

    current: List[Dict[str, Any]] = []
    lines: List[Dict[str, Any]] = []
    for ln, sd in zip(base_lines, deviations):
        unlinked = float(ln["ai_unlinked_cash"]) if with_unlinked else 0.0
        total = round(float(ln["ai_open_invoices"]) + float(ln["ai_open_orders"]) + float(ln["ai_sales_plan"]) + unlinked, 2)
        ind_sd = round(_without_unlinked(float(sd), ln.get("share_var_u"), with_unlinked), 2)
        current.append(
            {"H": int(ln["horizon"]), "TARGET_MONTH": ln["target_month"], "SEGMENT": ln["currency"], "FORECAST": total, "IND_SD": ind_sd}
        )
        lines.append(
            {
                **{c: ln.get(c) for c in _COPIED}, "ai_unlinked_cash": unlinked, "ai_total_dc": total,
                "ai_total_eur": round(total * float(ln["fx_rate_to_eur"]), 2), "ind_sd_dc": ind_sd,
                **({c: ln.get(c) for c in _SHARES} if with_unlinked else _shares_without_u(ln)),
            }
        )
    base_segments = repo.get_segment_bands([base["run_id"]])
    segments: List[Dict[str, Any]] = []
    for sg in base_segments:
        own = [ln for ln in lines if int(ln["horizon"]) == int(sg["horizon"]) and (sg["segment"] != SEGMENT_HEDGED or ln["is_hedged_fx"])]
        ind_sd = round(_without_unlinked(float(sg["ind_sd_eur"]), sg.get("share_var_u"), with_unlinked), 2)
        total = round(sum(float(ln["ai_total_eur"]) for ln in own), 2)
        current.append({"H": int(sg["horizon"]), "TARGET_MONTH": sg["target_month"], "SEGMENT": sg["segment"], "FORECAST": total, "IND_SD": ind_sd})
        segments.append({**sg, "ind_sd": ind_sd, "share_u": float(sg.get("share_var_u") or 0.0) if with_unlinked else 0.0})

    calendar = fetch_dp_cycle_calendar(company_code)
    bank_actuals = fetch_dp_bank_actuals_monthly(company_code)
    past, warnings = past_forecasts(
        company_code, variant=variant, origin_cycle=origin_cycle, calendar=calendar,
        bank_actuals=bank_actuals, with_unlinked=with_unlinked,
    )
    bands = calibrate_cycle(pd.DataFrame(current), past, origin_cycle=origin_cycle, method=band_method)
    for ln in lines:
        band = bands[(int(ln["horizon"]), ln["currency"])]
        tier, reason = derive_confidence(ln["ai_total_dc"], float(band["HALF_WIDTH_80"]), base["plan_role"], int(ln["horizon"]))
        ln.update(band_fields(band), confidence_tier=tier, confidence_reason=reason)
    # Invoice postings range: same stored deviation and variance shares, recalibrated on today's past.
    base_of = {(int(b["horizon"]), b["currency"]): b for b in base_lines}
    inv_lines = pd.DataFrame(
        [
            {
                "H": int(ln["horizon"]), "TARGET_MONTH": ln["target_month"], "CCY": ln["currency"],
                "INVOICES_DC": ln.get("ai_invoices_dc"), "INV_IND_SD": base_of[(int(ln["horizon"]), ln["currency"])].get("inv_ind_sd_dc"),
            }
            for ln in lines
        ]
    )
    inv_past = past_invoice_forecasts(
        company_code, variant=variant, origin_cycle=origin_cycle, cutoffs=calendar_cutoffs(calendar), bank_actuals=bank_actuals
    )
    inv_bands = calibrate_invoice_lines(inv_lines, inv_past, origin_cycle=origin_cycle, method=band_method)
    for ln in lines:
        key = (int(ln["horizon"]), ln["currency"])
        stored = base_of[key]
        shares = {c: stored.get(c) for c in ("inv_share_var_b", "inv_share_var_plan", "inv_share_var_c0")}
        ln.update(invoice_line_fields(ln.get("ai_invoices_dc"), stored.get("inv_ind_sd_dc"), shares, inv_bands.get(key)))
    run_id = repo.save_new_forecast_run(
        run_meta={
            **{c: base[c] for c in ("origin_cycle", "company_code", "bg", "cutoff_date", "download_date", "plan_role", "plan_snapshot_date")},
            "variant": variant, "band_method": band_method, "with_unlinked": with_unlinked, "run_type": "RECALIBRATE",
            "data_warnings": warnings, "load_id": base.get("load_id"),
        },
        lines=lines, actor_user=actor_user, actor_role=actor_role, sync_open_draft=True,
        segments=[
            segment_record(sg["target_month"], sg["horizon"], sg["segment"], sg["ind_sd"], sg["share_u"], bands[(int(sg["horizon"]), sg["segment"])])
            for sg in segments
        ],
    )
    return {
        "run_id": run_id, "origin_cycle": origin_cycle, "company_code": company_code, "variant": variant, "band_method": band_method,
        "with_unlinked": with_unlinked, "lines_count": len(lines), "warnings": warnings,
    }
