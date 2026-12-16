"""Model F: when the bank receives the invoices that layers B and C expect.

SAP-RPT-1 predicts which part of an invoice cohort (payer x currency x issue month) is paid 0, 1, 2 ...
months after the issue month. Five fixed draws of up to 500 past cohorts, weighted by EUR, are averaged.
The shares of one cohort never add up to more than 1; what is missing to 1 is never paid through the bank
(credit notes, netting) or is paid later.

At a cut-off before month end the invoices still to come in that month are month-end invoices, which are
paid later than an average invoice. They use their own curve, learned from past month-end invoices
(``cohort_history`` with ``min_issue_day``).
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .cohort_history import MODEL_F_FEATURES, TARGET, CohortHistory, build_cohort_features, build_cohort_history
from .cohort_rules import layer_a_mask, original_invoices
from .config import ForecastConfig
from .labels import SMALL_CUSTOMER_LINE

CURVE_COLUMNS = [
    "ORIGIN", "PAYER", "WAERS", "ISSUE_MONTH", "LAG_J", "PRED_SHARE", "LOW_SHARE", "HIGH_SHARE", "POOL_RATE", "SEED_STD", "CURVE",
]
CASH_COLUMNS = ["LAYER", "PAYER", "WAERS", "ISSUE_MONTH", "LAG_J", "TARGET_MONTH", "CASH_DC", "CASH_EUR"]


def as_month(values: pd.Series) -> pd.Series:
    """Issue months as monthly periods, from text, dates or periods.

    Args:
        values: issue month column.

    Returns:
        Periods with the same index.
    """
    if isinstance(values.dtype, pd.PeriodDtype):
        return values
    return pd.Series(pd.PeriodIndex(values.astype(str).str[:7], freq="M"), index=values.index)


def billed_to_cut_eur(roots: pd.DataFrame, cut: pd.Timestamp) -> pd.Series:
    """Gross EUR invoiced in the cut-off month and already in layer A, per payer.

    Args:
        roots: ``ARCF_DP_INVOICE`` rows.
        cut: cut-off day.

    Returns:
        Series payer -> EUR. It only decides which payers have their own line.
    """
    w = original_invoices(roots)
    ts = pd.Timestamp(cut)
    budat = pd.to_datetime(w["BUDAT"])
    known = layer_a_mask(budat, w["CPUDT"], ts) & (budat.dt.to_period("M") == pd.Period(ts, "M"))
    sub = w[known.to_numpy(dtype=bool)]
    return pd.to_numeric(sub["DMBTR"], errors="coerce").fillna(0.0).groupby(sub["KUNNR"].astype(str).str.strip()).sum()


def pool_payers_at_cut(
    cohorts: pd.DataFrame, cut: pd.Timestamp, billed_eur: pd.Series, min_payer_eur: float
) -> pd.Series:
    """Line of each forecast invoice: its payer, or the small-customer line when the payer's whole month is small.

    Args:
        cohorts: rows with PAYER, ISSUE_MONTH, AMOUNT_EUR.
        cut: cut-off day.
        billed_eur: ``billed_to_cut_eur`` output, added to the rest of the cut-off month.
        min_payer_eur: monthly EUR a payer needs to have its own line.

    Returns:
        Line per row, aligned with ``cohorts``.
    """
    if cohorts.empty:
        return pd.Series(dtype="object")
    work = cohorts.assign(ISSUE_MONTH=as_month(cohorts["ISSUE_MONTH"]))
    payer = work["PAYER"].astype(str)
    month_total = work.groupby(["ISSUE_MONTH", "PAYER"], sort=False)["AMOUNT_EUR"].transform("sum").to_numpy(dtype=float)
    in_cut_month = (work["ISSUE_MONTH"] == pd.Period(pd.Timestamp(cut), "M")).to_numpy(dtype=bool)
    billed = payer.map(billed_eur.to_dict()).fillna(0.0).to_numpy(dtype=float)
    small = (month_total + np.where(in_cut_month, billed, 0.0)) < float(min_payer_eur)
    return pd.Series(np.where((payer == SMALL_CUSTOMER_LINE).to_numpy(dtype=bool) | small, SMALL_CUSTOMER_LINE, payer), index=cohorts.index, dtype="object")


def combine_cohorts(
    b_cohorts: pd.DataFrame, c_rows: pd.DataFrame, cut: pd.Timestamp, billed_eur: pd.Series, min_payer_eur: float
) -> Tuple[pd.DataFrame, Dict[Tuple[str, str, pd.Period], str]]:
    """Put the invoices of layers B and C together, with one pooling of small payers for both.

    Args:
        b_cohorts: ``layer_b.layer_b_to_invoice_cohorts`` output.
        c_rows: layer C rows.
        cut: cut-off day.
        billed_eur: ``billed_to_cut_eur`` output.
        min_payer_eur: monthly EUR a payer needs to have its own line.

    Returns:
        (cohorts [PAYER, WAERS, ISSUE_MONTH, LAYER, AMOUNT_DC, AMOUNT_EUR] with the pooled payer,
        map (payer, currency, issue month) -> pooled payer).
    """
    keys, amounts = ["PAYER", "WAERS", "ISSUE_MONTH"], ["AMOUNT_DC", "AMOUNT_EUR"]
    parts = []
    for frame, layer in ((b_cohorts, "LAYER_B"), (c_rows, "LAYER_C")):
        if not frame.empty:
            rows = frame.assign(ISSUE_MONTH=as_month(frame["ISSUE_MONTH"]))[[*keys, *amounts]]
            parts.append(rows.groupby(keys, as_index=False)[amounts].sum().assign(LAYER=layer))
    if not parts:
        return pd.DataFrame(columns=[*keys, "LAYER", *amounts]), {}
    both = pd.concat(parts, ignore_index=True)
    raw = list(zip(both["PAYER"].astype(str), both["WAERS"].astype(str), both["ISSUE_MONTH"]))
    both["PAYER"] = pool_payers_at_cut(both, cut, billed_eur, min_payer_eur)
    payer_map = dict(zip(raw, both["PAYER"].astype(str)))
    return both.groupby([*keys, "LAYER"], as_index=False)[amounts].sum(), payer_map


def _sample_amount_weighted(ctx: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Draw up to ``n`` context cohorts without replacement, weighted by EUR.

    Args:
        ctx: context rows with AMOUNT_EUR.
        n: rows to draw.
        seed: random seed.

    Returns:
        Drawn rows in their original order.
    """
    if len(ctx) <= n:
        return ctx.reset_index(drop=True)
    w = pd.to_numeric(ctx["AMOUNT_EUR"], errors="coerce").fillna(1.0).clip(lower=1.0).to_numpy(dtype=float)
    idx = np.random.default_rng(int(seed)).choice(len(ctx), size=int(n), replace=False, p=w / w.sum())
    return ctx.iloc[np.sort(idx)].reset_index(drop=True)


def enforce_share_bounds(curve: pd.DataFrame) -> pd.DataFrame:
    """Clip shares to [0, 1] and cap the sum over the months of each cohort at 1.

    Args:
        curve: rows with PAYER, WAERS, ISSUE_MONTH, PRED_SHARE, LOW_SHARE, HIGH_SHARE.

    Returns:
        Copy with bounded shares (never scaled up).
    """
    out = curve.copy()
    if out.empty:
        return out
    out["PRED_SHARE"] = pd.to_numeric(out["PRED_SHARE"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    for col in ("LOW_SHARE", "HIGH_SHARE"):
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(out["PRED_SHARE"]).clip(0.0, 1.0)
    low, high = np.minimum(out["LOW_SHARE"], out["HIGH_SHARE"]), np.maximum(out["LOW_SHARE"], out["HIGH_SHARE"])
    out["LOW_SHARE"], out["HIGH_SHARE"] = low, high
    total = out.groupby(["PAYER", "WAERS", "ISSUE_MONTH"], sort=False)["PRED_SHARE"].transform("sum")
    scale = np.where(total > 1.0, 1.0 / total.where(total > 1.0, 1.0), 1.0)
    for col in ("PRED_SHARE", "LOW_SHARE", "HIGH_SHARE"):
        out[col] = (out[col] * scale).clip(0.0, 1.0)
    return out


def _predict_shares(
    ctx: pd.DataFrame, query: pd.DataFrame, config: ForecastConfig, rpt_regress_fn: Callable
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean of the SAP-RPT-1 draws; the currency's past share where there is no context or no answer.

    Args:
        ctx: context cohorts.
        query: cohorts to predict.
        config: forecasting configuration.
        rpt_regress_fn: SAP-RPT-1 regression.

    Returns:
        (share, low, high, standard deviation between draws) per query row.
    """
    fallback = query["CCY_RATE_PREV6"].fillna(0.0).clip(0.0, 1.0).to_numpy(dtype=float)
    if ctx.empty:
        return fallback, fallback, fallback, np.zeros(len(query), dtype=float)
    preds, lows, highs = [], [], []
    for seed in config.seeds:
        res = rpt_regress_fn(_sample_amount_weighted(ctx, config.draw_rows, int(seed)), query, MODEL_F_FEATURES, TARGET)
        pred = pd.to_numeric(res["PRED"], errors="coerce").to_numpy(dtype=float)
        pred = np.where(np.isnan(pred), fallback, pred)
        preds.append(np.clip(pred, 0.0, 1.0))
        for name, store in (("LOW", lows), ("HIGH", highs)):
            bound = pd.to_numeric(res[name], errors="coerce").to_numpy(dtype=float) if name in res.columns else pred
            store.append(np.clip(np.where(np.isnan(bound), pred, bound), 0.0, 1.0))
    stack = np.column_stack(preds)
    return stack.mean(axis=1), np.column_stack(lows).mean(axis=1), np.column_stack(highs).mean(axis=1), stack.std(axis=1)


def predict_payment_curve(
    history: CohortHistory,
    cohorts: pd.DataFrame,
    t0: pd.Timestamp,
    *,
    horizon_months: int,
    config: ForecastConfig,
    rpt_regress_fn: Callable[[pd.DataFrame, pd.DataFrame, Sequence[str], str], pd.DataFrame],
) -> pd.DataFrame:
    """Payment curve of the cohorts for the months after ``t0``.

    Args:
        history: whole-month or tail cohort history.
        cohorts: pooled invoices [PAYER, WAERS, ISSUE_MONTH, AMOUNT_DC, AMOUNT_EUR].
        t0: last day of the month before the cut-off month.
        horizon_months: months of cash after ``t0``.
        config: forecasting configuration.
        rpt_regress_fn: SAP-RPT-1 regression ``(context, query, features, target) -> PRED, LOW, HIGH``.

    Returns:
        Rows per cohort and month after issue, shares bounded.
    """
    t0_p = pd.Period(t0, "M")
    q = pd.DataFrame(
        {
            "COHORT_M": as_month(cohorts["ISSUE_MONTH"]),
            "LINE": cohorts["PAYER"].astype(str).str.strip(),
            "WAERS": cohorts["WAERS"].astype(str).str.strip().str.upper(),
            "AMOUNT_DC": pd.to_numeric(cohorts["AMOUNT_DC"], errors="coerce").fillna(0.0),
            "AMOUNT_EUR": pd.to_numeric(cohorts["AMOUNT_EUR"], errors="coerce").fillna(0.0),
        }
    ).groupby(["COHORT_M", "LINE", "WAERS"], as_index=False)[["AMOUNT_DC", "AMOUNT_EUR"]].sum()
    lead = (q["COHORT_M"].astype("int64") - int(t0_p.ordinal)).astype(int)
    parts = []
    for lag_j in range(int(config.model_f_max_lag) + 1):
        wanted = q[(lead >= 1) & (lead <= int(horizon_months) - lag_j)].reset_index(drop=True)
        if wanted.empty:
            continue
        ctx, query = build_cohort_features(history, wanted, t0, lag_j, config)
        part = pd.DataFrame(
            {"ORIGIN": pd.Timestamp(t0), "PAYER": query["LINE"].astype(str), "WAERS": query["WAERS"].astype(str),
             "ISSUE_MONTH": query["COHORT_M"], "LAG_J": lag_j}
        )
        part["PRED_SHARE"], part["LOW_SHARE"], part["HIGH_SHARE"], part["SEED_STD"] = _predict_shares(ctx, query, config, rpt_regress_fn)
        part["POOL_RATE"] = query["CCY_TERM_RATE_PREV6"].fillna(query["CCY_RATE_PREV6"]).fillna(0.0).to_numpy(dtype=float)
        parts.append(part)
    return enforce_share_bounds(pd.concat(parts, ignore_index=True)) if parts else pd.DataFrame(columns=CURVE_COLUMNS[:-1])


def predict_curve_at_cut(
    roots: pd.DataFrame,
    events: pd.DataFrame,
    cohorts: pd.DataFrame,
    cutoff: pd.Timestamp,
    *,
    knb1: Optional[pd.DataFrame] = None,
    t052: Optional[pd.DataFrame] = None,
    config: ForecastConfig,
    rpt_regress_fn: Callable[[pd.DataFrame, pd.DataFrame, Sequence[str], str], pd.DataFrame],
) -> pd.DataFrame:
    """Payment curve at a cut-off, with the month-end curve for the rest of the cut-off month.

    Args:
        roots: ``ARCF_DP_INVOICE`` rows.
        events: payment events.
        cohorts: invoices of layers B and C, PAYER already pooled with ``pool_payers_at_cut``.
        cutoff: cut-off day.
        knb1: customer master terms.
        t052: payment terms master.
        config: forecasting configuration.
        rpt_regress_fn: SAP-RPT-1 regression.

    Returns:
        DataFrame ``CURVE_COLUMNS``; CURVE is TAIL for the cut-off month and FULL for later months.
    """
    if cohorts.empty:
        return pd.DataFrame(columns=CURVE_COLUMNS)
    ts = pd.Timestamp(cutoff)
    s_p = pd.Period(ts, "M")
    issue = as_month(cohorts["ISSUE_MONTH"])
    parts = []
    for tag, sub, min_issue_day in (("TAIL", cohorts[issue == s_p], int(ts.day)), ("FULL", cohorts[issue != s_p], None)):
        if sub.empty:
            continue
        history = build_cohort_history(
            roots, events, customer_terms=knb1, payment_terms=t052, min_payer_eur=config.cohort_min_payer_eur,
            max_lag=config.model_f_max_lag, min_issue_day=min_issue_day,
        )
        curve = predict_payment_curve(
            history, sub, (s_p - 1).end_time.normalize(), horizon_months=config.cut_curve_horizon_months,
            config=config, rpt_regress_fn=rpt_regress_fn,
        )
        parts.append(curve.assign(CURVE=tag))
    return pd.concat(parts, ignore_index=True)[CURVE_COLUMNS]


def invoices_to_cash(cohorts: pd.DataFrame, curve: pd.DataFrame) -> pd.DataFrame:
    """Cash per layer, payer, currency and month: invoices times payment shares.

    Args:
        cohorts: invoices [LAYER, PAYER, WAERS, ISSUE_MONTH, AMOUNT_DC, AMOUNT_EUR].
        curve: ``predict_curve_at_cut`` output.

    Returns:
        DataFrame ``CASH_COLUMNS`` with TARGET_MONTH as ``YYYY-MM``.
    """
    if cohorts.empty or curve.empty:
        return pd.DataFrame(columns=CASH_COLUMNS)
    inv = cohorts.assign(ISSUE_MONTH=as_month(cohorts["ISSUE_MONTH"]))
    crv = curve.assign(ISSUE_MONTH=as_month(curve["ISSUE_MONTH"]))
    m = inv.merge(crv[["PAYER", "WAERS", "ISSUE_MONTH", "LAG_J", "PRED_SHARE"]], on=["PAYER", "WAERS", "ISSUE_MONTH"], how="inner")
    m["TARGET_MONTH"] = [str(month + int(lag)) for month, lag in zip(m["ISSUE_MONTH"], m["LAG_J"])]
    for unit in ("DC", "EUR"):
        m[f"CASH_{unit}"] = m[f"AMOUNT_{unit}"].astype(float) * m["PRED_SHARE"].astype(float)
    return m[CASH_COLUMNS]
