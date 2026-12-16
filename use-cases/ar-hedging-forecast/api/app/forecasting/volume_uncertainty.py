"""How uncertain the future invoices are: recent average, sales plan and open orders.

Three situations per sales organisation and issue month, never added up twice:
* plan active (layer C above 0): the invoices are factor x plan, so layer B cancels out of B + C. The
  uncertainty is the spread of the monthly ratio invoices / plan. It is one error for the whole plan of the
  organisation: all its payers move together.
* plan capped (layer C is 0): the invoices are layer B, with its own uncertainty.
* no plan, or rest of the cut-off month: layer B plus the recent average, each with its own uncertainty.

Example: a plan of 10 M with an error of 15 % is 1.5 M. Treating each of 100 equal payers as independent
would reduce it to 0.15 M.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .labels import SMALL_CUSTOMER_LINE
from .layer_c_history import history_amounts_at_cut
from .sales_org import normalize_sales_org
from .uncertainty import DEFAULT_C0_FALLBACK_CV, DEFAULT_PLAN_FALLBACK_RATIO_SD, quadrature

PLAN_ACTIVE = "PLAN_ACTIVE"
PLAN_CAPPED = "PLAN_CAPPED"
DEFAULT_PLAN_PRIOR_M = 3.0
TOTAL_ONLY_WEIGHT = 1e8
C0_SD_COLUMNS: List[str] = [
    "SALES_ORG", "WAERS", "HORIZON_K", "ISSUE_MONTH", "N_VAR_CYCLES", "C0_MEAN_DC", "C0_MEAN_EUR", "C0_SD_DC", "C0_SD_EUR",
]
PLAN_SD_COLUMNS: List[str] = [
    "SALES_ORG", "HORIZON_K", "ISSUE_MONTH", "REGIME", "N_ORG_MONTHS", "RATIO_V_HAT", "PLAN_I_SD_EUR",
]
B_SD_COLUMNS: List[str] = ["LINE_B", "PAYER_POOLED", "WAERS", "ISSUE_MONTH", "IND_SD_DC", "IND_SD_EUR"]


def c0_uncertainty_by_org(
    rows: pd.DataFrame,
    cycle_month: str,
    cutoff: pd.Timestamp,
    *,
    horizons: Sequence[int],
    mean_window: int = 3,
    var_window: int = 12,
    fallback_cv: float = DEFAULT_C0_FALLBACK_CV,
) -> pd.DataFrame:
    """Standard deviation of the recent average (C0) per organisation, currency and month ahead.

    Args:
        rows: billing rows of past cycles (``layer_b_panel``).
        cycle_month: cycle month s.
        cutoff: cut-off day.
        horizons: months ahead.
        mean_window: cycles averaged by C0.
        var_window: cycles used for the spread; a cycle without invoices counts 0.
        fallback_cv: relative deviation when there is only one past cycle.

    Returns:
        DataFrame ``C0_SD_COLUMNS``. The spread is scaled by ``sqrt(1 + 1 / cycles averaged)``.
    """
    non_b = rows[~rows["IN_B"].astype(bool)].copy() if not rows.empty else rows
    if non_b.empty:
        return pd.DataFrame(columns=C0_SD_COLUMNS)
    ts, month = pd.Timestamp(cutoff), pd.Period(str(cycle_month), "M")
    known, non_b["AMOUNT_DC"], non_b["AMOUNT_EUR"] = history_amounts_at_cut(non_b, ts)
    mature = non_b[known & (non_b["TARGET_MONTH"].astype(str) <= str(month - 1)) & (pd.to_datetime(non_b["ORIGIN"]) < ts)]
    parts = []
    for k in (int(h) for h in horizons):
        eligible = mature[mature["HORIZON_K"] == k]
        cycles = sorted(eligible["CYCLE_MONTH"].astype(str).unique())[-int(var_window) :]
        if not cycles:
            continue
        recent = cycles[-int(mean_window) :]
        scale = float(np.sqrt(1.0 + 1.0 / len(recent)))
        sub = eligible[eligible["CYCLE_MONTH"].astype(str).isin(cycles)]
        per_cycle = sub.groupby(["SALES_ORG", "WAERS", "CYCLE_MONTH"])[["AMOUNT_DC", "AMOUNT_EUR"]].sum()
        out = pd.DataFrame(index=per_cycle.index.droplevel("CYCLE_MONTH").unique())
        for unit in ("DC", "EUR"):
            grid = per_cycle[f"AMOUNT_{unit}"].unstack("CYCLE_MONTH").reindex(columns=cycles).fillna(0.0)
            out[f"C0_MEAN_{unit}"] = grid[recent].sum(axis=1) / len(recent)
            if len(cycles) >= 2:
                out[f"C0_SD_{unit}"] = grid.std(axis=1, ddof=1) * scale
            else:
                out[f"C0_SD_{unit}"] = out[f"C0_MEAN_{unit}"].abs() * float(fallback_cv) * scale
        out["HORIZON_K"], out["ISSUE_MONTH"], out["N_VAR_CYCLES"] = k, str(month + k), len(cycles)
        parts.append(out.reset_index())
    return pd.concat(parts, ignore_index=True)[C0_SD_COLUMNS] if parts else pd.DataFrame(columns=C0_SD_COLUMNS)


def _ratio_prior(ratio_table: pd.DataFrame, w_info: Dict[str, object], fallback_ratio_sd: float) -> float:
    """Variance of the ratio invoices / plan inside an organisation, over all of them."""
    sigma2 = float(w_info.get("SIGMA2", np.nan)) if w_info else np.nan
    if np.isfinite(sigma2) and sigma2 > 0.0:
        return sigma2
    if len(ratio_table) >= 2:
        var = float(pd.to_numeric(ratio_table["RATIO"], errors="coerce").dropna().var(ddof=1))
        if np.isfinite(var) and var > 0.0:
            return var
    return float(fallback_ratio_sd) ** 2


def plan_billing_uncertainty_by_org(
    c_org: pd.DataFrame,
    ratio_table: pd.DataFrame,
    alpha: pd.DataFrame,
    w_info: Dict[str, object],
    *,
    prior_m: float = DEFAULT_PLAN_PRIOR_M,
    fallback_ratio_sd: float = DEFAULT_PLAN_FALLBACK_RATIO_SD,
) -> pd.DataFrame:
    """Standard deviation of the invoices of each planned organisation and month.

    Args:
        c_org: ``layer_c_plan.plan_based_layer_c`` output.
        ratio_table: ``layer_c_history.plan_vs_real`` output.
        alpha: ``layer_c_plan.alpha_by_org`` output (weight W).
        w_info: second output of ``layer_c_plan.estimate_weight_w``.
        prior_m: fictitious months of the common variance.
        fallback_ratio_sd: deviation of the ratio when there is no history.

    Returns:
        DataFrame ``PLAN_SD_COLUMNS``; 0 when the plan is capped (the uncertainty is layer B's).
    """
    if c_org.empty:
        return pd.DataFrame(columns=PLAN_SD_COLUMNS)
    common = _ratio_prior(ratio_table, w_info, fallback_ratio_sd)
    stats: Dict[str, Tuple[int, float]] = {}
    for org, g in ratio_table.groupby("SALES_ORG") if not ratio_table.empty else []:
        ratios = pd.to_numeric(g["RATIO"], errors="coerce").dropna().to_numpy(dtype=float)
        stats[str(org)] = (len(ratios), float(np.var(ratios, ddof=1)) if len(ratios) >= 2 else 0.0)
    weights = dict(zip(alpha["SALES_ORG"].astype(str), pd.to_numeric(alpha["W"], errors="coerce")))
    rows = []
    for r in c_org.itertuples(index=False):
        org = str(r.SALES_ORG)
        n, variance = stats.get(org, (0, 0.0))
        row = {
            "SALES_ORG": org, "HORIZON_K": int(r.HORIZON_K), "ISSUE_MONTH": str(r.ISSUE_MONTH)[:7],
            "REGIME": PLAN_CAPPED, "N_ORG_MONTHS": n, "RATIO_V_HAT": np.nan, "PLAN_I_SD_EUR": 0.0,
        }
        if float(r.C_EUR) > 0.0:
            dof = max(0, n - 1)
            v_hat = (dof * variance + float(prior_m) * common) / max(1.0, dof + float(prior_m))
            w = weights.get(org, np.nan)
            if np.isfinite(w) and w >= TOTAL_ONLY_WEIGHT:
                months = float(len(ratio_table))
            else:
                months = n + (float(w) if np.isfinite(w) and w >= 0.0 else float(prior_m))
            sd = max(0.0, float(r.PLAN_EUR)) * float(np.sqrt(v_hat * (1.0 + 1.0 / max(1.0, months))))
            row.update(REGIME=PLAN_ACTIVE, RATIO_V_HAT=v_hat, PLAN_I_SD_EUR=sd)
        rows.append(row)
    return pd.DataFrame(rows, columns=PLAN_SD_COLUMNS)


def plan_active_keys(plan_sd: pd.DataFrame, regime: str = PLAN_ACTIVE) -> Set[Tuple[str, pd.Period]]:
    """(organisation, issue month) pairs in a regime.

    Args:
        plan_sd: ``plan_billing_uncertainty_by_org`` output.
        regime: PLAN_ACTIVE or PLAN_CAPPED.

    Returns:
        Set of pairs.
    """
    sub = plan_sd[plan_sd["REGIME"] == regime] if not plan_sd.empty else plan_sd
    return {(str(o), pd.Period(str(m)[:7], "M")) for o, m in zip(sub.get("SALES_ORG", []), sub.get("ISSUE_MONTH", []))}


def build_layer_b_line_sd(
    b_preds: pd.DataFrame,
    payer_weights: pd.DataFrame,
    open_items: pd.DataFrame,
    cutoff: pd.Timestamp,
    active: Set[Tuple[str, pd.Period]],
    payer_pool_map: Dict[Tuple[str, str, pd.Period], str],
) -> pd.DataFrame:
    """Standard deviation of layer B per line, without the part that belongs to active plans.

    Args:
        b_preds: ``layer_b.predict_layer_b_cycle`` output.
        payer_weights: share of each payer inside a line.
        open_items: order items open at the cut-off, with VKORG.
        cutoff: cut-off day.
        active: (organisation, issue month) pairs whose plan is active.
        payer_pool_map: (payer, currency, issue month) -> pooled payer of model F.

    Returns:
        DataFrame ``B_SD_COLUMNS``. LINE_B keeps the original line, so that the small-customer line stays one block.
    """
    ts = pd.Timestamp(cutoff)
    preds = b_preds[pd.to_datetime(b_preds["ORIGIN"]) == ts] if not b_preds.empty else b_preds
    if preds.empty:
        return pd.DataFrame(columns=B_SD_COLUMNS)
    weights = payer_weights[pd.to_datetime(payer_weights["ORIGIN"]) == ts]
    m = preds.assign(ISSUE_MONTH=pd.PeriodIndex(preds["ISSUE_MONTH"].astype(str).str[:7], freq="M")).merge(
        weights[["LINE", "PAYER", "WAERK", "STATUS", "WEIGHT_DC", "WEIGHT_EUR"]], on=["LINE", "WAERK", "STATUS"], how="left"
    )
    m["PAYER"] = m["PAYER"].fillna(m["LINE"]).astype(str)
    m["WAERS"] = m["WAERK"].astype(str).str.strip().str.upper()

    items = open_items[pd.to_datetime(open_items["ORIGIN"]) == ts]
    shares = items.assign(SALES_ORG=normalize_sales_org(items["VKORG"])).groupby(
        ["PAYER", "WAERK", "STATUS", "SALES_ORG"], as_index=False
    )["OPEN_EUR"].sum()
    total = shares.groupby(["PAYER", "WAERK", "STATUS"])["OPEN_EUR"].transform("sum")
    shares["ORG_SHARE"] = np.where(total > 0, shares["OPEN_EUR"] / total.where(total > 0, 1.0), 0.0)
    orgs_of: Dict[Tuple[str, str, str], List[Tuple[str, float]]] = {}
    for r in shares.itertuples(index=False):
        orgs_of.setdefault((str(r.PAYER), str(r.WAERK), str(r.STATUS)), []).append((str(r.SALES_ORG), float(r.ORG_SHARE)))
    outside_plan = np.array(
        [
            float(np.clip(1.0 - sum(s for o, s in orgs_of.get((p, str(c), str(st)), []) if (o, im) in active), 0.0, 1.0))
            for p, c, st, im in zip(m["PAYER"], m["WAERK"], m["STATUS"], m["ISSUE_MONTH"])
        ]
    )
    for unit in ("DC", "EUR"):
        sd = pd.to_numeric(m[f"IND_SD_{unit}"], errors="coerce").fillna(0.0)
        m[f"SD_{unit}"] = sd * m[f"WEIGHT_{unit}"].fillna(1.0).astype(float) * outside_plan
    m["PAYER_POOLED"] = [payer_pool_map.get(key, SMALL_CUSTOMER_LINE) for key in zip(m["PAYER"], m["WAERS"], m["ISSUE_MONTH"])]
    # The payers of one line and status move together (sum); the statuses are independent (quadrature).
    by_status = m.groupby(["LINE", "PAYER_POOLED", "WAERS", "STATUS", "ISSUE_MONTH"], as_index=False)[["SD_DC", "SD_EUR"]].sum()
    out = by_status.groupby(["LINE", "PAYER_POOLED", "WAERS", "ISSUE_MONTH"], as_index=False).agg(
        IND_SD_DC=("SD_DC", quadrature), IND_SD_EUR=("SD_EUR", quadrature)
    )
    return out.rename(columns={"LINE": "LINE_B"})[B_SD_COLUMNS]
