"""From a standard deviation to a calibrated P10 / P33 / P50 / P90 range.

Pure statistical module (no HANA or AI Core). The range of a forecast is built in two steps: the standard
deviation expected for it (``line_sd_from_ci`` here, ``cash_uncertainty`` and ``unlinked`` for the rest),
and a factor k that widens or narrows it according to the errors of past forecasts
(``calibrate_total_band``). With few past errors k is pulled towards a default and the quantiles come from
a Student t, which is wider than the normal. ``invert_ind_sd`` undoes the second step for stored ranges.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

CALIBRATION_METHODS: Tuple[str, ...] = ("rms_student_t", "rms_normal", "conformal_abs_z")
DONOR_MODES: Tuple[str, ...] = ("none", "always", "until-own")
TOTAL_SEGMENTS: Tuple[str, ...] = ("ALL_INCL_EUR", "TOTAL_FX_EUR")

Z80 = float(norm.ppf(0.90))       # ~1.28155
Z90 = Z80
Z95 = float(norm.ppf(0.95))       # ~1.64485
Z67 = float(norm.ppf(2.0 / 3.0))  # ~0.43073

DEFAULT_SHRINKAGE_M0 = 4.0
DEFAULT_PRIOR_K = 1.25
DEFAULT_Z_CAP = 5.0
DEFAULT_REL_SD_FLOOR = 0.02
DEFAULT_C0_FALLBACK_CV = 0.35
DEFAULT_PLAN_FALLBACK_RATIO_SD = 0.15


def quadrature(values: Iterable[float]) -> float:
    """Combine independent standard deviations in quadrature: ``sqrt(sum(v^2))``."""
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.sum(np.square(arr))))


def line_sd_from_ci(
    low: np.ndarray | pd.Series,
    high: np.ndarray | pd.Series,
    amount: np.ndarray | pd.Series,
    z_ci: float = Z95,
    seed_std: Optional[np.ndarray | pd.Series] = None,
) -> np.ndarray:
    """Convert per-line SAP-RPT-1.6 ``[LOW, HIGH]`` share bounds and exposure into an SD."""
    lo = np.asarray(low, dtype=float)
    hi = np.asarray(high, dtype=float)
    amt = np.asarray(amount, dtype=float)
    width = np.clip(np.where(np.isfinite(hi) & np.isfinite(lo), hi - lo, 0.0), 0.0, None)
    sd_ci = (width * np.clip(amt, 0.0, None)) / (2.0 * float(z_ci))
    if seed_std is None:
        return sd_ci
    ss = np.clip(np.nan_to_num(np.asarray(seed_std, dtype=float), nan=0.0), 0.0, None)
    return np.sqrt(np.square(sd_ci) + np.square(ss * np.clip(amt, 0.0, None)))


def combine_total_sd(
    sd_a: float | np.ndarray,
    sd_f: float | np.ndarray,
    sd_u: float | np.ndarray = 0.0,
) -> float | np.ndarray:
    """Combine Layer A, Model F, and Unlinked U standard deviations in quadrature."""
    if np.ndim(sd_a) == 0 and np.ndim(sd_f) == 0 and np.ndim(sd_u) == 0:
        return quadrature([float(sd_a), float(sd_f), float(sd_u)])
    a = np.nan_to_num(np.asarray(sd_a, dtype=float), nan=0.0)
    f = np.nan_to_num(np.asarray(sd_f, dtype=float), nan=0.0)
    u = np.nan_to_num(np.asarray(sd_u, dtype=float), nan=0.0)
    return np.sqrt(np.square(a) + np.square(f) + np.square(u))


def _segment_family(segment: str) -> str:
    return "TOTAL" if str(segment) in TOTAL_SEGMENTS else "CCY"


def calibration_quantiles(method: str, n_obs: int) -> Tuple[float, float]:
    """Quantiles that turn a standard deviation into the half-widths of the P10-P90 and P33 ranges.

    Args:
        method: calibration method.
        n_obs: past errors behind the factor k (0 = none).

    Returns:
        (80 % half-width, P33 half-width) per unit of ``k x standard deviation``.
    """
    if method != "rms_student_t":
        return Z90, Z67
    df = max(3.0, float(n_obs) if n_obs > 0 else DEFAULT_SHRINKAGE_M0)
    return float(student_t.ppf(0.90, df)), float(student_t.ppf(2.0 / 3.0, df))


def _quantile_from_shape(p33: float, p50: float, p90: float) -> Optional[float]:
    """80 % quantile of a stored Student t range, from the relation between its P33 and its P90.

    Args:
        p33: stored P33.
        p50: stored P50.
        p90: stored P90.

    Returns:
        The quantile, or None when the rounding of the stored values leaves several possibilities.
    """
    width = p90 - p50
    if width <= 0.0 or p33 <= 0.0:
        return None
    shape, tolerance = (p50 - p33) / width, 0.02 / width
    pairs = [calibration_quantiles("rms_student_t", n) for n in range(3, 400)]
    fits = [c80 for c80, c33 in pairs if abs(c33 / c80 - shape) <= tolerance]
    return float(np.mean(fits)) if fits and max(fits) / min(fits) - 1.0 < 1e-3 else None


def invert_ind_sd(
    half_width: Optional[float],
    k_factor: Optional[float],
    method: str,
    *,
    n_obs: Optional[int] = None,
    p33: Optional[float] = None,
    p50: Optional[float] = None,
    p90: Optional[float] = None,
    recount: Optional[int] = None,
) -> Optional[float]:
    """Standard deviation behind a stored range: ``half width / (quantile x k)``.

    Args:
        half_width: stored half-width of the P10-P90 range.
        k_factor: stored factor k.
        method: calibration method of the stored range.
        n_obs: stored number of past errors, the best source of the quantile.
        p33: stored P33.
        p50: stored P50.
        p90: stored P90; P33 and P90 together show the quantile when ``n_obs`` is missing.
        recount: past errors of that cycle counted again, the last resort.

    Returns:
        The standard deviation, or None when it cannot be recovered.
    """
    if not half_width or not k_factor or float(half_width) <= 0.0 or float(k_factor) <= 0.0:
        return None
    quantile: Optional[float] = None
    if method != "rms_student_t" or n_obs is not None:
        quantile = calibration_quantiles(method, int(n_obs or 0))[0]
    elif None not in (p33, p50, p90):
        quantile = _quantile_from_shape(float(p33), float(p50), float(p90))
    if quantile is None and recount is not None:
        quantile = calibration_quantiles(method, int(recount))[0]
    return None if quantile is None else float(half_width) / (quantile * float(k_factor))


def _conformal_quantile(abs_z: np.ndarray, alpha: float) -> float:
    n = len(abs_z)
    if n == 0:
        return np.nan
    s = np.sort(abs_z)
    rank = int(math.ceil((n + 1) * (1.0 - float(alpha))))
    idx = min(max(rank, 1), n) - 1
    return float(s[idx])


def _shrink_k2(n_local: int, k_local: float, m0: float, k_parent: float) -> float:
    if n_local <= 0 or not np.isfinite(k_local):
        return float(k_parent)
    return float(
        np.sqrt(
            (float(n_local) * k_local * k_local + float(m0) * k_parent * k_parent)
            / (float(n_local) + float(m0))
        )
    )


def _shrink_linear(n_local: int, q_local: float, m0: float, q_parent: float) -> float:
    if n_local <= 0 or not np.isfinite(q_local):
        return float(q_parent)
    return float((float(n_local) * q_local + float(m0) * q_parent) / (float(n_local) + float(m0)))


def calibrate_total_band(
    forecast_df: pd.DataFrame,
    past_df: Optional[pd.DataFrame],
    cut_cycle: str,
    *,
    method: str = "rms_student_t",
    min_past: int = 4,
    shrinkage_m0: float = DEFAULT_SHRINKAGE_M0,
    prior_k: float = DEFAULT_PRIOR_K,
    z_cap: float = DEFAULT_Z_CAP,
    rel_sd_floor: float = DEFAULT_REL_SD_FLOOR,
    donor_mode: str = "none",
) -> pd.DataFrame:
    """Strictly out-of-sample hierarchical empirical-Bayes calibration of P10/P33/P50/P90."""
    if method not in CALIBRATION_METHODS:
        raise ValueError(f"Unsupported band calibration method: {method!r}")
    if donor_mode not in DONOR_MODES:
        raise ValueError(f"Unsupported donor_mode: {donor_mode!r}")

    out = forecast_df.copy().reset_index(drop=True)
    if out.empty:
        return out

    cut_p = pd.Period(str(cut_cycle)[:7], "M")
    max_closed = cut_p - 1

    pe = pd.DataFrame()
    if past_df is not None and not past_df.empty:
        pe = past_df.copy()
        orig_col = "ORIGIN_CYCLE" if "ORIGIN_CYCLE" in pe.columns else "CYCLE"
        pe["_TM"] = pd.PeriodIndex(pe["TARGET_MONTH"].astype(str).str[:7], freq="M")
        pe["_ORIG"] = pd.PeriodIndex(pe[orig_col].astype(str).str[:7], freq="M")
        pe["ACTUAL"] = pd.to_numeric(pe["ACTUAL"], errors="coerce")
        pe["FORECAST"] = pd.to_numeric(pe["FORECAST"], errors="coerce")
        pe["IND_SD"] = pd.to_numeric(pe["IND_SD"], errors="coerce").fillna(0.0)
        pe["H"] = pd.to_numeric(pe["H"], errors="coerce").astype(int)
        pe = pe[
            (pe["_TM"] <= max_closed)
            & (pe["_ORIG"] < cut_p)
            & pe["ACTUAL"].notna()
            & pe["FORECAST"].notna()
        ].copy()
        if not pe.empty:
            if "CAL_DONOR" in pe.columns:
                pe["_IS_DONOR"] = pe["CAL_DONOR"].fillna(False).astype(bool)
                if donor_mode == "none":
                    pe = pe[~pe["_IS_DONOR"]].copy()
            else:
                pe["_IS_DONOR"] = False
        if not pe.empty:
            pe["_SD_EFF"] = np.maximum(
                pe["IND_SD"].to_numpy(dtype=float),
                float(rel_sd_floor) * np.maximum(pe["FORECAST"].to_numpy(dtype=float), 0.0),
            )
            pe = pe[pe["_SD_EFF"] > 0.0].copy()
            pe["_Z"] = (pe["ACTUAL"].to_numpy(dtype=float) - pe["FORECAST"].to_numpy(dtype=float)) / pe["_SD_EFF"].to_numpy(dtype=float)
            pe["_FAMILY"] = [_segment_family(s) for s in pe["SEGMENT"]]

    def _local_scale(z_arr: np.ndarray) -> float:
        if len(z_arr) == 0:
            return np.nan
        if method == "rms_normal":
            return float(np.sqrt(np.mean(np.square(z_arr))))
        if method == "rms_student_t":
            zc = np.clip(z_arr, -float(z_cap), float(z_cap))
            return float(np.sqrt(np.mean(np.square(zc))))
        az = np.clip(np.abs(z_arr), 0.0, float(z_cap))
        return float(_conformal_quantile(az, alpha=0.20) / Z90)

    def _shrink(n_loc: int, val_loc: float, val_par: float) -> float:
        if method == "conformal_abs_z":
            return _shrink_linear(n_loc, val_loc, shrinkage_m0, val_par)
        return _shrink_k2(n_loc, val_loc, shrinkage_m0, val_par)

    has_donor = (not pe.empty) and bool(pe["_IS_DONOR"].any())
    pe_own = pe[~pe["_IS_DONOR"]] if has_donor else pe

    records = []
    for row in out.itertuples(index=False):
        f_val = float(row.FORECAST)
        sd_raw = float(row.IND_SD) if np.isfinite(row.IND_SD) else 0.0
        sd_eff = max(sd_raw, float(rel_sd_floor) * max(f_val, 0.0))
        seg = str(row.SEGMENT)
        h_val = int(row.H)
        fam = _segment_family(seg)

        k_curr = float(prior_k)
        k_src = "PRIOR"
        n_exact = 0
        n_seg = 0
        n_eff_df = 0
        n_donor = 0

        if not pe.empty:
            pe_row = pe
            if donor_mode == "until-own" and has_donor:
                n_own_exact = int(
                    ((pe_own["_FAMILY"] == fam) & (pe_own["SEGMENT"] == seg) & (pe_own["H"] == h_val)).sum()
                )
                if n_own_exact >= int(min_past):
                    pe_row = pe_own
            sub_fam = pe_row[pe_row["_FAMILY"] == fam]
            sub_fam_h = sub_fam[sub_fam["H"] == h_val]
            sub_seg = sub_fam[sub_fam["SEGMENT"] == seg]
            sub_exact = sub_seg[sub_seg["H"] == h_val]
            n_seg = int(len(sub_seg))
            n_exact = int(len(sub_exact))
            if has_donor and not sub_exact.empty:
                n_donor = int(sub_exact["_IS_DONOR"].sum())

            levels: List[Tuple[str, pd.DataFrame]] = []
            prev_n: Optional[int] = None
            for lbl, sub_df in (
                ("SHRUNK_FAMILY", sub_fam),
                ("SHRUNK_H", sub_fam_h),
                ("SHRUNK_SEG", sub_seg),
                ("EXACT" if n_exact >= int(min_past) else "SHRUNK_EXACT", sub_exact),
            ):
                n_cur = int(len(sub_df))
                if n_cur > 0 and (prev_n is None or n_cur < prev_n):
                    levels.append((lbl, sub_df))
                    prev_n = n_cur
                elif n_cur > 0 and n_cur == prev_n and levels:
                    levels[-1] = (lbl, sub_df)

            for lbl, sub_df in levels:
                n_cur = int(len(sub_df))
                k_curr = _shrink(n_cur, _local_scale(sub_df["_Z"].to_numpy(dtype=float)), k_curr)
                k_src = lbl
                n_eff_df = n_cur

            if 0 < n_exact < int(min_past):
                n_eff_df = max(n_exact, int(min(shrinkage_m0, n_seg)))

        c80, c33 = calibration_quantiles(method, n_eff_df)
        hw80 = max(0.0, c80 * k_curr * sd_eff)
        hw33 = max(0.0, c33 * k_curr * sd_eff)
        p50 = f_val
        p10 = max(0.0, f_val - hw80)
        p33 = max(p10, max(0.0, f_val - hw33))
        p90 = max(p50, f_val + hw80)

        records.append(
            {
                "P10": round(p10, 2),
                "P33": round(p33, 2),
                "P50": round(p50, 2),
                "P90": round(p90, 2),
                "IND_SD_EFF": round(sd_eff, 2),
                "K_FACTOR": round(k_curr, 4),
                "HALF_WIDTH_80": round(hw80, 2),
                "HALF_WIDTH_33": round(hw33, 2),
                "K_SOURCE": k_src,
                "N_PAST_EXACT": n_exact,
                "N_PAST_SEG": n_seg,
                "N_PAST_OBS": n_eff_df,
                "N_PAST_DONOR": n_donor,
                "BAND_METHOD": method,
            }
        )

    cal_cols = pd.DataFrame(records)
    return pd.concat([out, cal_cols], axis=1)


def derive_confidence(
    forecast: float,
    half_width_80: Optional[float],
    plan_role: str = "HEADLINE",
    horizon: int = 1,
) -> Tuple[str, str]:
    """Map calibrated 80% half-width and plan freshness to High / Medium / Low."""
    if plan_role == "FLAGGED" and horizon >= 2:
        return (
            "Low",
            "The sales-plan snapshot is of a month before the cut-off; wider forward uncertainty.",
        )
    if half_width_80 is None or forecast <= 1.0:
        return (
            ("Medium", "Open-item coverage available; empirical calibration history building.")
            if horizon == 1
            else ("Low", "Forward horizon with limited calibration history.")
        )

    rel = abs(half_width_80) / max(abs(forecast), 1.0)
    if rel <= 0.20:
        return (
            "High",
            f"Tight P10–P90 range (±{rel * 100:.1f}% of forecast) with strong open-item backing.",
        )
    if rel <= 0.35:
        return (
            "Medium",
            f"Moderate P10–P90 dispersion (±{rel * 100:.1f}% of forecast) across open items and orders.",
        )
    return (
        "Low",
        f"Wide P10–P90 range (±{rel * 100:.1f}% of forecast); high behavioral or volume variance.",
    )


def compute_variance_shares(
    sd_a: float,
    sd_f_rate: float,
    sd_f_vol_b: float,
    sd_f_vol_c: float,
    sd_u: float,
) -> Dict[str, float]:
    """Compute normalized variance shares summing to 1.0."""
    comps = {
        "share_var_a": max(0.0, sd_a) ** 2,
        "share_var_f_rate": max(0.0, sd_f_rate) ** 2,
        "share_var_f_vol_b": max(0.0, sd_f_vol_b) ** 2,
        "share_var_f_vol_c": max(0.0, sd_f_vol_c) ** 2,
        "share_var_u": max(0.0, sd_u) ** 2,
    }
    total = sum(comps.values())
    if total <= 1e-12:
        return {k: 0.0 for k in comps}
    return {k: round(v / total, 4) for k, v in comps.items()}


def compute_invoice_variance_shares(sd_vol_b: float, sd_plan: float, sd_c0: float) -> Dict[str, float]:
    """Variance shares of the AI invoice postings, summing to 1.0 (all 0.0 when there is no variance).

    Args:
        sd_vol_b: deviation from the open sales orders volume (layer B).
        sd_plan: deviation from the sales plan billing (layer C, plan active).
        sd_c0: deviation from the recent average of new invoices (layer C without plan).

    Returns:
        {"inv_share_var_b", "inv_share_var_plan", "inv_share_var_c0"}: fraction of the invoice variance
        each source explains, rounded to 4 decimals.
    """
    comps = {
        "inv_share_var_b": max(0.0, sd_vol_b) ** 2,
        "inv_share_var_plan": max(0.0, sd_plan) ** 2,
        "inv_share_var_c0": max(0.0, sd_c0) ** 2,
    }
    total = sum(comps.values())
    if total <= 1e-12:
        return {k: 0.0 for k in comps}
    return {k: round(v / total, 4) for k, v in comps.items()}


def derive_invoice_confidence(forecast: Optional[float], half_width_80: Optional[float]) -> Tuple[str, str]:
    """High / Medium / Low for the AI invoice postings, with the same thresholds as the cash range.

    Args:
        forecast: AI invoice postings of the month (document currency).
        half_width_80: half of the calibrated P10-P90 width.

    Returns:
        (tier, plain reason). Without a forecast or a range the tier is Low.
    """
    if forecast is None or half_width_80 is None or abs(forecast) <= 1.0:
        return "Low", "No calibrated range for the invoice postings of this month."
    rel = abs(half_width_80) / abs(forecast)
    if rel <= 0.20:
        return "High", f"Tight P10–P90 range (±{rel * 100:.1f}% of forecast) on open orders and sales plan."
    if rel <= 0.35:
        return "Medium", f"Moderate P10–P90 range (±{rel * 100:.1f}% of forecast) on open orders and sales plan."
    return "Low", f"Wide P10–P90 range (±{rel * 100:.1f}% of forecast); high order or sales-plan volume variance."
