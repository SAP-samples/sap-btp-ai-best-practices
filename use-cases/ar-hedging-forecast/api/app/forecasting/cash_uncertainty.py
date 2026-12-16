"""From uncertain invoices and uncertain payment shares to the uncertainty of the monthly cash.

Cash is invoices I times payment share S. For independent I and S the exact variance of the product
(Goodman 1960) is ``I^2 var(S) + S^2 var(I) + var(S) var(I)``. What matters is what moves together:
* the payment share of a model F line is the same for its layer B and layer C invoices, and for all the
  small payers of the small-customer line;
* the error of a sales plan is the same for all the payers of the organisation;
* the error of a layer B line is the same for the payers pooled in it.
Blocks that move together are added up first; different blocks are combined in quadrature.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .labels import SMALL_CUSTOMER_LINE
from .model_f import as_month
from .uncertainty import Z95, quadrature
from .volume_uncertainty import PLAN_ACTIVE, PLAN_CAPPED, plan_active_keys

UNITS = ("DC", "EUR")
F_SD_COLUMNS: List[str] = ["TARGET_MONTH", "H", "CCY"] + [
    f"F_{part}_SD_{unit}" for part in ("RATE", "VOL_B", "VOL_C", "TOT") for unit in UNITS
]
Cell = Tuple[pd.Period, str]
Blocks = Dict[Cell, Dict[str, List[float]]]


class _Shares:
    """Payment share and its deviation per model F line, with fallbacks for lines without a curve."""

    def __init__(self, curve: pd.DataFrame) -> None:
        """Index the curve.

        Args:
            curve: rows with LINE, WAERS, ISSUE_MONTH, TARGET_MONTH, PRED_SHARE, SIGMA_S.
        """
        keys = ["WAERS", "ISSUE_MONTH", "TARGET_MONTH"]
        lines = curve.groupby(["LINE", *keys], as_index=False)[["PRED_SHARE", "SIGMA_S"]].mean()
        self._line = {(r.LINE, r.WAERS, r.ISSUE_MONTH, r.TARGET_MONTH): (r.PRED_SHARE, r.SIGMA_S) for r in lines.itertuples(index=False)}
        by_ccy = lines.groupby(keys, as_index=False)[["PRED_SHARE", "SIGMA_S"]].mean()
        self._ccy = {(r.WAERS, r.ISSUE_MONTH, r.TARGET_MONTH): (r.PRED_SHARE, r.SIGMA_S) for r in by_ccy.itertuples(index=False)}

    def of_block(self, block: pd.DataFrame, ccy: str, issue: pd.Period, target: pd.Period) -> Tuple[float, float]:
        """Share and deviation of a block, weighted by amount.

        Args:
            block: rows with F_LINE and W_AMT.
            ccy: currency.
            issue: issue month.
            target: cash month.

        Returns:
            (share, deviation); the currency average when the block has no amount.
        """
        default = self._ccy.get((ccy, issue, target), (0.0, 0.0))
        total = float(block["W_AMT"].sum()) if not block.empty else 0.0
        if total <= 0.0:
            return default
        pooled = self._line.get((SMALL_CUSTOMER_LINE, ccy, issue, target), default)
        share = deviation = 0.0
        for line, weight in zip(block["F_LINE"], block["W_AMT"]):
            s, sd = self._line.get((line, ccy, issue, target), pooled)
            share += float(weight) * float(s)
            deviation += float(weight) * float(sd)
        return share / total, deviation / total


def _normalize_curve(curve: pd.DataFrame, target_months: Sequence[pd.Period]) -> pd.DataFrame:
    """Curve with SIGMA_S, LINE and TARGET_MONTH, limited to the wanted months."""
    cv = curve.assign(ISSUE_MONTH=as_month(curve["ISSUE_MONTH"]))
    cv["PAYER"] = cv["PAYER"].astype(str).str.strip()
    cv["LINE"] = cv["PAYER"]
    cv["WAERS"] = cv["WAERS"].astype(str).str.strip().str.upper()
    cv["SIGMA_S"] = np.clip(cv["HIGH_SHARE"] - cv["LOW_SHARE"], 0.0, None) / (2.0 * Z95)
    ordinals = cv["ISSUE_MONTH"].astype("int64") + cv["LAG_J"].astype("int64")
    cv["TARGET_MONTH"] = pd.PeriodIndex.from_ordinals(ordinals.to_numpy(), freq="M")
    return cv[cv["TARGET_MONTH"].isin(list(target_months))]


def _add(blocks: Blocks, cell: Cell, sd_dc: float, sd_eur: float) -> None:
    """Add one independent block to a currency and month."""
    entry = blocks.setdefault(cell, {"DC": [], "EUR": []})
    entry["DC"].append(sd_dc)
    entry["EUR"].append(sd_eur)


def _rate_blocks(cohorts: pd.DataFrame, cv: pd.DataFrame) -> Blocks:
    """Uncertainty of the payment shares: B and C of the same line are added up before."""
    total = cohorts.groupby(["PAYER", "WAERS", "ISSUE_MONTH"], as_index=False)[["AMOUNT_DC", "AMOUNT_EUR"]].sum()
    m = total.merge(cv, on=["PAYER", "WAERS", "ISSUE_MONTH"], how="inner")
    out: Blocks = {}
    for r in m.itertuples(index=False):
        _add(out, (r.TARGET_MONTH, r.WAERS), abs(r.AMOUNT_DC) * r.SIGMA_S, abs(r.AMOUNT_EUR) * r.SIGMA_S)
    return out


def _layer_b_blocks(b_line_sd: pd.DataFrame, cv: pd.DataFrame) -> Blocks:
    """Uncertainty of the open-order volume, one block per original layer B line and issue month."""
    out: Blocks = {}
    if b_line_sd.empty:
        return out
    cols = ["WAERS", "ISSUE_MONTH", "TARGET_MONTH", "PRED_SHARE", "SIGMA_S"]
    bl = b_line_sd.assign(ISSUE_MONTH=as_month(b_line_sd["ISSUE_MONTH"]))
    m = bl.merge(cv[["PAYER", *cols]].rename(columns={"PAYER": "PAYER_POOLED"}), on=["PAYER_POOLED", "WAERS", "ISSUE_MONTH"], how="left")
    no_curve = m["TARGET_MONTH"].isna()
    if no_curve.any():
        rest = m.loc[no_curve, bl.columns].merge(cv.loc[cv["LINE"] == SMALL_CUSTOMER_LINE, cols], on=["WAERS", "ISSUE_MONTH"], how="inner")
        m = pd.concat([f for f in (m[~no_curve], rest) if not f.empty], ignore_index=True) if len(rest) or (~no_curve).any() else rest
    if m.empty:
        return out
    factor = np.sqrt(np.square(m["PRED_SHARE"]) + np.square(m["SIGMA_S"]))
    for unit in UNITS:
        m[f"CASH_SD_{unit}"] = m[f"IND_SD_{unit}"].abs() * factor
    grouped = m.groupby(["TARGET_MONTH", "WAERS", "LINE_B", "ISSUE_MONTH"], as_index=False)[["CASH_SD_DC", "CASH_SD_EUR"]].sum()
    for r in grouped.itertuples(index=False):
        _add(out, (r.TARGET_MONTH, r.WAERS), r.CASH_SD_DC, r.CASH_SD_EUR)
    return out


def _org_rows(frame: pd.DataFrame, unit_cols: Tuple[str, str], cv: pd.DataFrame) -> pd.DataFrame:
    """Invoices per organisation with the model F line of each payer.

    Args:
        frame: rows with SALES_ORG, PAYER, WAERS, ISSUE_MONTH and the two amount columns.
        unit_cols: (document currency column, EUR column).
        cv: normalised curve.

    Returns:
        DataFrame [SALES_ORG, WAERS, ISSUE_MONTH, F_LINE, W_AMT, AMT_DC, AMT_EUR].
    """
    cols = ["SALES_ORG", "WAERS", "ISSUE_MONTH", "F_LINE", "W_AMT", "AMT_DC", "AMT_EUR"]
    if frame.empty:
        return pd.DataFrame(columns=cols)
    out = frame.assign(ISSUE_MONTH=as_month(frame["ISSUE_MONTH"]))
    out["WAERS"] = out["WAERS"].astype(str).str.strip().str.upper()
    lines = set(zip(cv["LINE"], cv["WAERS"], cv["ISSUE_MONTH"]))
    out["F_LINE"] = [
        p if (p, c, m) in lines else SMALL_CUSTOMER_LINE
        for p, c, m in zip(out["PAYER"].astype(str), out["WAERS"], out["ISSUE_MONTH"])
    ]
    out["AMT_DC"], out["AMT_EUR"] = (pd.to_numeric(out[c], errors="coerce").fillna(0.0) for c in unit_cols)
    out["W_AMT"] = out["AMT_EUR"].clip(lower=0.0)
    return out[cols]


def _plan_blocks(out: Blocks, plan_sd: pd.DataFrame, org_rows: pd.DataFrame, shares: _Shares, months: Sequence[pd.Period]) -> None:
    """Uncertainty of the active plans, split over the currencies of the organisation."""
    for r in plan_sd.itertuples(index=False):
        if r.REGIME != PLAN_ACTIVE or float(r.PLAN_I_SD_EUR) <= 0.0:
            continue
        issue = pd.Period(str(r.ISSUE_MONTH)[:7], "M")
        sub = org_rows[(org_rows["SALES_ORG"] == str(r.SALES_ORG)) & (org_rows["ISSUE_MONTH"] == issue)]
        per_ccy = sub.groupby("WAERS")[["AMT_DC", "AMT_EUR"]].sum()
        total = float(per_ccy["AMT_EUR"].sum())
        if total <= 0.0:
            continue
        for ccy, amount in per_ccy.iterrows():
            if amount["AMT_EUR"] <= 0.0:
                continue
            sd_eur = float(r.PLAN_I_SD_EUR) * float(amount["AMT_EUR"]) / total
            sd_dc = sd_eur * float(amount["AMT_DC"]) / float(amount["AMT_EUR"])
            _spread(out, sd_dc, sd_eur, sub[sub["WAERS"] == ccy], str(ccy), issue, shares, months)


def _c0_blocks(
    out: Blocks, c0_sd: pd.DataFrame, planned: set, c_rows: pd.DataFrame, shares: _Shares, months: Sequence[pd.Period]
) -> None:
    """Uncertainty of the recent average, for the organisations and months without a plan."""
    for r in c0_sd.itertuples(index=False):
        issue, ccy = pd.Period(str(r.ISSUE_MONTH)[:7], "M"), str(r.WAERS).strip().upper()
        if (str(r.SALES_ORG), issue) in planned or (r.C0_SD_DC <= 0.0 and r.C0_SD_EUR <= 0.0):
            continue
        block = c_rows[(c_rows["SALES_ORG"] == str(r.SALES_ORG)) & (c_rows["WAERS"] == ccy) & (c_rows["ISSUE_MONTH"] == issue)]
        _spread(out, float(r.C0_SD_DC), float(r.C0_SD_EUR), block, ccy, issue, shares, months)


def _spread(
    out: Blocks, sd_dc: float, sd_eur: float, block: pd.DataFrame, ccy: str, issue: pd.Period, shares: _Shares, months: Sequence[pd.Period]
) -> None:
    """Turn the deviation of one block of invoices into deviations of its cash months."""
    for month in months:
        if month.ordinal < issue.ordinal:
            continue
        share, deviation = shares.of_block(block, ccy, issue, month)
        if share == 0.0 and deviation == 0.0:
            continue
        factor = float(np.sqrt(share * share + deviation * deviation))
        _add(out, (month, ccy), sd_dc * factor, sd_eur * factor)


def propagate_f_uncertainty(
    cohorts: pd.DataFrame,
    curve: pd.DataFrame,
    *,
    cut_cycle: str,
    target_months: Sequence[pd.Period],
    b_line_sd: pd.DataFrame,
    c_rows: pd.DataFrame,
    b_org: pd.DataFrame,
    c0_sd: pd.DataFrame,
    plan_sd: pd.DataFrame,
    currencies: Sequence[str],
) -> pd.DataFrame:
    """Standard deviation of the cash from future invoices per currency and month.

    Args:
        cohorts: ``model_f.combine_cohorts`` output (pooled payers).
        curve: ``model_f.predict_curve_at_cut`` output.
        cut_cycle: cycle month s.
        target_months: cash months.
        b_line_sd: ``volume_uncertainty.build_layer_b_line_sd`` output.
        c_rows: layer C rows before pooling.
        b_org: layer B per organisation (``layer_c.layer_b_by_org``).
        c0_sd: ``volume_uncertainty.c0_uncertainty_by_org`` output.
        plan_sd: ``volume_uncertainty.plan_billing_uncertainty_by_org`` output.
        currencies: currencies of the output.

    Returns:
        DataFrame ``F_SD_COLUMNS``: payment shares (RATE), layer B volume, layer C volume and total.
    """
    months = sorted(target_months)
    cv = _normalize_curve(curve, months)
    shares = _Shares(cv)
    rate = _rate_blocks(cohorts.assign(ISSUE_MONTH=as_month(cohorts["ISSUE_MONTH"])), cv)
    vol_b = _layer_b_blocks(b_line_sd, cv)
    vol_c: Blocks = {}
    c_norm = _org_rows(c_rows, ("AMOUNT_DC", "AMOUNT_EUR"), cv)
    b_norm = _org_rows(b_org, ("B_DC", "B_EUR"), cv)
    both = [f for f in (b_norm, c_norm) if not f.empty]
    _plan_blocks(vol_c, plan_sd, pd.concat(both, ignore_index=True) if both else c_norm, shares, months)
    planned = plan_active_keys(plan_sd, PLAN_ACTIVE) | plan_active_keys(plan_sd, PLAN_CAPPED)
    _c0_blocks(vol_c, c0_sd, planned, c_norm, shares, months)

    first = pd.Period(str(cut_cycle)[:7], "M").ordinal
    rows = []
    for month in months:
        for ccy in currencies:
            row = {"TARGET_MONTH": str(month), "H": month.ordinal - first, "CCY": ccy}
            for unit in UNITS:
                parts = [quadrature(b.get((month, ccy), {}).get(unit, [])) for b in (rate, vol_b, vol_c)]
                for name, value in zip(("RATE", "VOL_B", "VOL_C"), parts):
                    row[f"F_{name}_SD_{unit}"] = value
                row[f"F_TOT_SD_{unit}"] = quadrature(parts)
            rows.append(row)
    return pd.DataFrame(rows, columns=F_SD_COLUMNS)
