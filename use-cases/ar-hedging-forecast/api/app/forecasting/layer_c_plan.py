"""Layer C from the sales plan: plan-to-invoice factor per sales organisation and its split.

For one sales organisation and month:

    layer C = max(0, factor x plan - invoices already posted (cut-off month only) - layer B)

The factor is the sum of invoices over the sum of plan of its past months. An organisation with few
months is pulled towards the ratio of all of them together; ``w`` is the number of fictitious
months at the total ratio that are added to its own (Buhlmann credibility, estimated per cut-off).

The amount is split into payer and currency with the organisation's own recent invoices. When it has
none, the amount cannot be split: it is left out of the forecast and reported, because spreading it
over the other organisations would create invoices nobody issues.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .layer_c_history import select_snapshot

W_TOTAL_ONLY = 1e9  # weight so large that the factor equals the total ratio
C_ROW_COLUMNS: List[str] = [
    "SALES_ORG", "PAYER", "WAERS", "HORIZON_K", "ISSUE_MONTH", "AMOUNT_DC", "AMOUNT_EUR", "SOURCE",
]
ALPHA_COLUMNS: List[str] = [
    "SALES_ORG", "N_MONTHS", "PLAN_EUR", "REAL_EUR", "R_ORG", "R_TOTAL",
    "W", "ALPHA", "ALPHA_SOURCE", "RATIO_SD", "RATIO_VAR",
]
PLAN_CUT_COLUMNS: List[str] = [
    "HORIZON_K", "ISSUE_MONTH", "SALES_ORG", "PLAN_EUR", "SNAPSHOT_DATE", "PLAN_VERSION", "SNAPSHOT_AGE_DAYS",
]
C_ORG_COLUMNS: List[str] = [
    "SALES_ORG", "HORIZON_K", "ISSUE_MONTH", "PLAN_EUR", "ALPHA", "ALPHA_SOURCE", "EXPECTED_EUR", "BILLED_EUR",
    "B_EUR", "RAW_C_EUR", "C_EUR", "NEGATIVE", "SNAPSHOT_DATE", "PLAN_VERSION", "SNAPSHOT_AGE_DAYS",
]
UNSPLIT_COLUMNS: List[str] = ["SALES_ORG", "HORIZON_K", "C_EUR"]
C_ROW_TYPES: Dict[str, type] = {"HORIZON_K": int, "AMOUNT_DC": float, "AMOUNT_EUR": float}


def empty_c_rows() -> pd.DataFrame:
    """Layer C rows without any row, with numeric amounts."""
    return pd.DataFrame(columns=C_ROW_COLUMNS).astype(C_ROW_TYPES)


def estimate_weight_w(table: pd.DataFrame, default_w: float) -> Tuple[float, Dict[str, object]]:
    """Estimate w = sigma2 / tau2 from the dispersion of the monthly plan ratios.

    Args:
        table: ``layer_c_history.plan_vs_real`` output.
        default_w: value used when w cannot be estimated.

    Returns:
        (w, info) where info has SIGMA2 (noise between months of one organisation), TAU2 (real
        difference between organisations), N_ORGS, N_ORGS_2M and W_SOURCE.
    """
    info: Dict[str, object] = {"SIGMA2": np.nan, "TAU2": np.nan, "N_ORGS": 0, "N_ORGS_2M": 0}
    if table.empty:
        info["W_SOURCE"] = "DEFAULT_NO_HISTORY"
        return float(default_w), info
    g = table.groupby("SALES_ORG").agg(
        N=("RATIO", "size"), MEAN=("RATIO", "mean"), VAR=("RATIO", "var"), P=("PLAN_EUR", "sum")
    )
    info["N_ORGS"] = int(len(g))
    two = g[g["N"] >= 2]
    info["N_ORGS_2M"] = int(len(two))
    if len(two) < 2:
        info["W_SOURCE"] = "DEFAULT_FEW_MONTHS"
        return float(default_w), info
    v_two = two["P"] / two["P"].sum()
    sigma2 = float((v_two * two["VAR"]).sum())
    v_all = g["P"] / g["P"].sum()
    r_bar = float((v_all * g["MEAN"]).sum())
    tau2 = float((v_all * (g["MEAN"] - r_bar) ** 2).sum() - (v_all * sigma2 / g["N"]).sum())
    info["SIGMA2"], info["TAU2"] = sigma2, tau2
    if tau2 <= 0:
        info["W_SOURCE"] = "TOTAL_ONLY_NO_BETWEEN_DIFF"
        return W_TOTAL_ONLY, info
    info["W_SOURCE"] = "ESTIMATED"
    return float(sigma2 / tau2), info


def resolve_weight_w(table: pd.DataFrame, setting: str, default_w: float) -> Tuple[float, Dict[str, object]]:
    """Weight w to use: estimated when ``setting`` is ``auto``, the given number otherwise.

    Args:
        table: ``layer_c_history.plan_vs_real`` output.
        setting: ``layer_c_alpha_weight`` of the configuration.
        default_w: value used when w cannot be estimated.

    Returns:
        (w, info of ``estimate_weight_w``).
    """
    w, info = estimate_weight_w(table, default_w)
    if str(setting).strip().lower() == "auto":
        return w, info
    return float(setting), info


def alpha_by_org(table: pd.DataFrame, orgs: Iterable[str], w: Optional[float], mode: str = "org") -> pd.DataFrame:
    """Plan-to-invoice factor of each sales organisation at a cut-off.

    Args:
        table: ``layer_c_history.plan_vs_real`` output.
        orgs: organisations that need a factor.
        w: weight of the total ratio, in months.
        mode: ``org`` (own ratio pulled towards the total), ``total`` or ``one`` (plan as it is).

    Returns:
        DataFrame ``ALPHA_COLUMNS``. ALPHA_SOURCE says how the factor was obtained.
    """
    tot_plan = float(table["PLAN_EUR"].sum()) if not table.empty else 0.0
    r_total = float(table["REAL_EUR"].sum()) / tot_plan if tot_plan > 0 else np.nan
    per = (
        table.groupby("SALES_ORG").agg(
            N_MONTHS=("MONTH", "nunique"), PLAN_EUR=("PLAN_EUR", "sum"),
            REAL_EUR=("REAL_EUR", "sum"), RATIO_VAR=("RATIO", "var"),
        )
        if not table.empty
        else pd.DataFrame(columns=["N_MONTHS", "PLAN_EUR", "REAL_EUR", "RATIO_VAR"])
    )
    rows = []
    for org in orgs:
        own = per.loc[org] if org in per.index else None
        n = int(own["N_MONTHS"]) if own is not None else 0
        p = float(own["PLAN_EUR"]) if own is not None else 0.0
        r = float(own["REAL_EUR"]) if own is not None else 0.0
        r_var = float(own["RATIO_VAR"]) if own is not None and pd.notna(own["RATIO_VAR"]) else np.nan
        r_sd = float(np.sqrt(r_var)) if np.isfinite(r_var) and r_var >= 0.0 else np.nan
        r_org = r / p if p > 0 else np.nan
        if mode == "one":
            alpha, src = 1.0, "ONE"
        elif np.isnan(r_total):
            alpha, src = 1.0, "NO_HISTORY"
        elif mode == "total":
            alpha, src = r_total, "TOTAL"
        elif n == 0:
            alpha, src = r_total, "TOTAL_NO_OWN_MONTHS"
        else:
            ww = float(w) if w is not None else 0.0
            alpha = r_total if ww >= W_TOTAL_ONLY else (n * r_org + ww * r_total) / (n + ww)
            src = "ORG_SHRUNK"
        rows.append(
            {
                "SALES_ORG": org, "N_MONTHS": n, "PLAN_EUR": p, "REAL_EUR": r, "R_ORG": r_org, "R_TOTAL": r_total,
                "W": w if mode == "org" else np.nan, "ALPHA": float(alpha), "ALPHA_SOURCE": src,
                "RATIO_SD": r_sd, "RATIO_VAR": r_var,
            }
        )
    return pd.DataFrame(rows, columns=ALPHA_COLUMNS)


def plan_for_cut(
    plan_org: pd.DataFrame, cutoff: pd.Timestamp, cycle_month: str, version: str, horizons: Sequence[int]
) -> pd.DataFrame:
    """Plan per sales organisation of each month s + k as known at the cut-off.

    Args:
        plan_org: ``layer_c_history.plan_by_org`` output.
        cutoff: cut-off date.
        cycle_month: cycle month s.
        version: plan version.
        horizons: months k after the cut-off month.

    Returns:
        DataFrame ``PLAN_CUT_COLUMNS`` with the organisations that have a positive plan
        (SNAPSHOT_AGE_DAYS = days from the snapshot to the cut-off).
    """
    s_p = pd.Period(cycle_month, "M")
    parts = []
    for k in horizons:
        month = str(s_p + int(k))
        snapshot = select_snapshot(plan_org, cutoff, month, version)
        if snapshot is None:
            continue
        p = plan_org[
            (plan_org["SNAPSHOT_DATE"] == snapshot)
            & (plan_org["PLAN_VERSION"] == str(version))
            & (plan_org["TARGET_MONTH"] == month)
            & (plan_org["PLAN_EUR"] > 0)
        ][["SALES_ORG", "PLAN_EUR"]].copy()
        p["HORIZON_K"], p["ISSUE_MONTH"] = int(k), month
        p["SNAPSHOT_DATE"], p["PLAN_VERSION"] = snapshot, str(version)
        p["SNAPSHOT_AGE_DAYS"] = int((pd.Timestamp(cutoff).normalize() - pd.Timestamp(snapshot)).days)
        parts.append(p)
    return pd.concat(parts, ignore_index=True)[PLAN_CUT_COLUMNS] if parts else pd.DataFrame(columns=PLAN_CUT_COLUMNS)


def plan_based_layer_c(
    plan_cut: pd.DataFrame, alpha: pd.DataFrame, billed_month_s: pd.DataFrame, b_org: pd.DataFrame
) -> pd.DataFrame:
    """Layer C per sales organisation: ``max(0, factor x plan - billed (k = 0 only) - layer B)``.

    Args:
        plan_cut: ``plan_for_cut`` output.
        alpha: ``alpha_by_org`` output.
        billed_month_s: invoices of the cut-off month known at the cut-off [SALES_ORG, BILLED_EUR].
        b_org: layer B forecast per organisation [SALES_ORG, HORIZON_K, B_EUR].

    Returns:
        DataFrame ``C_ORG_COLUMNS``; NEGATIVE marks the organisations whose invoices and orders
        already exceed the expected amount (their layer C is 0).
    """
    t = plan_cut.merge(alpha[["SALES_ORG", "ALPHA", "ALPHA_SOURCE"]], on="SALES_ORG", how="left")
    t["ALPHA"] = t["ALPHA"].fillna(1.0)
    t["ALPHA_SOURCE"] = t["ALPHA_SOURCE"].fillna("MISSING_ONE")
    t["EXPECTED_EUR"] = t["ALPHA"] * t["PLAN_EUR"]
    t = t.merge(billed_month_s.groupby("SALES_ORG", as_index=False)["BILLED_EUR"].sum(), on="SALES_ORG", how="left")
    t["BILLED_EUR"] = np.where(t["HORIZON_K"] == 0, t["BILLED_EUR"].fillna(0.0), 0.0)
    bk = b_org.groupby(["SALES_ORG", "HORIZON_K"], as_index=False)["B_EUR"].sum()
    t = t.merge(bk, on=["SALES_ORG", "HORIZON_K"], how="left")
    t["B_EUR"] = t["B_EUR"].astype(float).fillna(0.0)
    t["RAW_C_EUR"] = t["EXPECTED_EUR"] - t["BILLED_EUR"] - t["B_EUR"]
    t["C_EUR"] = t["RAW_C_EUR"].clip(lower=0.0)
    t["NEGATIVE"] = t["RAW_C_EUR"] < 0
    return t[C_ORG_COLUMNS]


def split_plan_c(
    c_org: pd.DataFrame, c0: pd.DataFrame, fx: Dict[str, float]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split the plan-based layer C of each organisation into payer and currency.

    Args:
        c_org: ``plan_based_layer_c`` output.
        c0: recent average invoices (``layer_c.c0_by_org``); they give the shares.
        fx: {currency: EUR per unit} known at the cut-off.

    Returns:
        (rows ``C_ROW_COLUMNS`` with SOURCE = PLAN, amounts left out ``UNSPLIT_COLUMNS``).
    """
    rows, unsplit = [], []
    positive = c0[c0["AMOUNT_EUR"] > 0]
    for r in c_org.itertuples(index=False):
        if r.C_EUR <= 0:
            continue
        shares = positive[(positive["SALES_ORG"] == r.SALES_ORG) & (positive["HORIZON_K"] == r.HORIZON_K)]
        if shares.empty:
            shares = positive[positive["SALES_ORG"] == r.SALES_ORG]
        if shares.empty:
            unsplit.append({"SALES_ORG": r.SALES_ORG, "HORIZON_K": int(r.HORIZON_K), "C_EUR": float(r.C_EUR)})
            continue
        g = shares.groupby(["PAYER", "WAERS"], as_index=False)[["AMOUNT_DC", "AMOUNT_EUR"]].sum()
        eur = r.C_EUR * (g["AMOUNT_EUR"] / g["AMOUNT_EUR"].sum())
        own_ratio = g["AMOUNT_DC"] / g["AMOUNT_EUR"]
        rate = g["WAERS"].map(fx)
        dc = np.where(rate.notna() & (rate > 0), eur / rate.where(rate > 0, 1.0), eur * own_ratio)
        rows.append(
            pd.DataFrame(
                {
                    "SALES_ORG": r.SALES_ORG, "PAYER": g["PAYER"], "WAERS": g["WAERS"],
                    "HORIZON_K": int(r.HORIZON_K), "ISSUE_MONTH": r.ISSUE_MONTH,
                    "AMOUNT_DC": dc, "AMOUNT_EUR": eur, "SOURCE": "PLAN",
                }
            )
        )
    plan_rows = pd.concat(rows, ignore_index=True)[C_ROW_COLUMNS] if rows else empty_c_rows()
    return plan_rows, pd.DataFrame(unsplit, columns=UNSPLIT_COLUMNS)


def assemble_layer_c(c0: pd.DataFrame, plan_rows: pd.DataFrame, c_org: pd.DataFrame) -> pd.DataFrame:
    """Final layer C: plan rows for the planned organisations, recent average for the rest.

    Args:
        c0: recent average invoices.
        plan_rows: first output of ``split_plan_c``.
        c_org: ``plan_based_layer_c`` output. An organisation is planned for a month when it has a
            positive plan, even when its layer C is 0.

    Returns:
        DataFrame ``C_ROW_COLUMNS``.
    """
    planned = set(zip(c_org["SALES_ORG"], c_org["HORIZON_K"].astype(int)))
    keep = [(o, int(k)) not in planned for o, k in zip(c0["SALES_ORG"], c0["HORIZON_K"])]
    parts = [f for f in (c0[keep], plan_rows) if not f.empty]
    return pd.concat(parts, ignore_index=True)[C_ROW_COLUMNS] if parts else empty_c_rows()
