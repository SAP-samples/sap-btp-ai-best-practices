"""Layer B: which part of each open-order line is invoiced 0 to 4 months after the cut-off.

SAP-RPT-1 predicts the rate (invoiced / open) of every line of ``layer_b_panel`` from past lines with a
known rate. Five fixed draws of up to 500 past lines, weighted by open EUR, are averaged. The shares of
one line over the months ahead never add up to more than 1; what is missing to 1 is the part that is
cancelled or invoiced later. The result is turned into invoices per payer, currency and month for model F.
"""

from __future__ import annotations

from typing import Callable, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import ForecastConfig
from .layer_b_features import LAYER_B_FEATURES, TARGET, build_layer_b_features
from .uncertainty import line_sd_from_ci, quadrature

PREDICTION_COLUMNS = [
    "ORIGIN", "LINE", "WAERK", "STATUS", "OPEN_DC", "OPEN_EUR", "HORIZON_K", "ISSUE_MONTH", "PRED_SHARE", "LOW_SHARE",
    "HIGH_SHARE", "POOL_RATE", "SEED_STD", "PRED_DC", "PRED_EUR", "IND_SD_DC", "IND_SD_EUR",
]
COHORT_COLUMNS = ["ORIGIN", "PAYER", "WAERS", "ISSUE_MONTH", "AMOUNT_DC", "AMOUNT_EUR", "IND_SD_DC", "IND_SD_EUR", "LAYER"]


def _sample_open_eur_weighted(ctx: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Draw up to ``n`` context rows without replacement, weighted by open EUR.

    Args:
        ctx: context rows with OPEN_EUR.
        n: rows to draw.
        seed: random seed.

    Returns:
        Drawn rows in their original order.
    """
    if len(ctx) <= n:
        return ctx.reset_index(drop=True)
    w = pd.to_numeric(ctx["OPEN_EUR"], errors="coerce").fillna(1.0).clip(lower=1.0).to_numpy(dtype=float)
    idx = np.random.default_rng(int(seed)).choice(len(ctx), size=int(n), replace=False, p=w / w.sum())
    return ctx.iloc[np.sort(idx)].reset_index(drop=True)


def enforce_layer_b_bounds(
    preds: pd.DataFrame,
    group_cols: Tuple[str, ...] = ("ORIGIN", "LINE", "WAERK", "STATUS"),
) -> pd.DataFrame:
    """Clip shares to [0, 1] and cap the sum over the months ahead of each line at 1.

    Args:
        preds: rows with PRED_SHARE, LOW_SHARE, HIGH_SHARE.
        group_cols: columns that identify a line.

    Returns:
        Copy with bounded shares (never scaled up).
    """
    out = preds.copy()
    if out.empty:
        return out
    out["PRED_SHARE"] = pd.to_numeric(out["PRED_SHARE"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    out["LOW_SHARE"] = pd.to_numeric(out["LOW_SHARE"], errors="coerce").fillna(out["PRED_SHARE"]).clip(0.0, 1.0)
    out["HIGH_SHARE"] = pd.to_numeric(out["HIGH_SHARE"], errors="coerce").fillna(out["PRED_SHARE"]).clip(0.0, 1.0)
    lo = np.minimum(out["LOW_SHARE"], out["HIGH_SHARE"])
    hi = np.maximum(out["LOW_SHARE"], out["HIGH_SHARE"])
    out["LOW_SHARE"], out["HIGH_SHARE"] = lo, hi

    tot = out.groupby(list(group_cols), sort=False)["PRED_SHARE"].transform("sum")
    scale = np.where(tot > 1.0, 1.0 / tot.where(tot > 1.0, 1.0), 1.0)
    for col in ("PRED_SHARE", "LOW_SHARE", "HIGH_SHARE"):
        out[col] = (out[col] * scale).clip(0.0, 1.0)
    return out


def _predict_shares(
    ctx: pd.DataFrame, query: pd.DataFrame, pool_rate: pd.Series, config: ForecastConfig, rpt_regress_fn: Callable
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean of the SAP-RPT-1 draws; the pooled past rate where there is no context or no answer.

    Args:
        ctx: context rows.
        query: lines to predict.
        pool_rate: pooled past rate of each query line.
        config: forecasting configuration.
        rpt_regress_fn: SAP-RPT-1 regression.

    Returns:
        (share, low, high, standard deviation between draws) per query row.
    """
    if ctx.empty:
        rate = pool_rate.to_numpy(dtype=float)
        return rate, rate, rate, np.zeros(len(query), dtype=float)
    preds, lows, highs = [], [], []
    for seed in config.seeds:
        res = rpt_regress_fn(_sample_open_eur_weighted(ctx, config.draw_rows, int(seed)), query, LAYER_B_FEATURES, TARGET)
        pred = pd.to_numeric(res["PRED"], errors="coerce").fillna(pool_rate).clip(0.0, 1.0)
        preds.append(pred.to_numpy(dtype=float))
        for name, store in (("LOW", lows), ("HIGH", highs)):
            bound = pd.to_numeric(res[name], errors="coerce").fillna(pred) if name in res.columns else pred
            store.append(bound.clip(0.0, 1.0).to_numpy(dtype=float))
    stack = np.column_stack(preds)
    return stack.mean(axis=1), np.column_stack(lows).mean(axis=1), np.column_stack(highs).mean(axis=1), stack.std(axis=1)


def predict_layer_b_cycle(
    panel: pd.DataFrame,
    cutoff: pd.Timestamp,
    *,
    horizons: Sequence[int],
    config: ForecastConfig,
    rpt_regress_fn: Callable[[pd.DataFrame, pd.DataFrame, Sequence[str], str], pd.DataFrame],
) -> pd.DataFrame:
    """Predict the invoices of the orders open at ``cutoff`` for each month ahead.

    Args:
        panel: ``layer_b_panel.build_snapshot_panel_and_billing`` panel.
        cutoff: cut-off day.
        horizons: months ahead.
        config: forecasting configuration.
        rpt_regress_fn: SAP-RPT-1 regression ``(context, query, features, target) -> PRED, LOW, HIGH``.

    Returns:
        DataFrame ``PREDICTION_COLUMNS``, one row per line and month ahead.
    """
    ts = pd.Timestamp(cutoff).normalize()
    now = panel[panel["ORIGIN"] == ts] if not panel.empty else panel
    if now.empty:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    answer_cols = ["HORIZON_K", "TARGET_MONTH", "BILLED_DC", "BILLED_EUR", "KNOWN_DATE_MAX", TARGET]
    query_lines = now[now["HORIZON_K"] == now["HORIZON_K"].min()].drop(columns=answer_cols).reset_index(drop=True)

    parts = []
    for k in (int(k) for k in horizons):
        ctx, query = build_layer_b_features(panel, query_lines, ts, k, config)
        pool_rate = pd.to_numeric(query["CCY_STATUS_RATE_PREV6"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
        part = query[["ORIGIN", "LINE", "WAERK", "STATUS", "OPEN_DC", "OPEN_EUR"]].copy()
        part["HORIZON_K"], part["ISSUE_MONTH"] = k, pd.Period(ts, "M") + k
        part["PRED_SHARE"], part["LOW_SHARE"], part["HIGH_SHARE"], part["SEED_STD"] = _predict_shares(
            ctx, query, pool_rate, config, rpt_regress_fn
        )
        part["POOL_RATE"] = pool_rate.to_numpy(dtype=float)
        parts.append(part)

    out = enforce_layer_b_bounds(pd.concat(parts, ignore_index=True))
    for unit in ("DC", "EUR"):
        out[f"PRED_{unit}"] = out[f"OPEN_{unit}"] * out["PRED_SHARE"]
        out[f"IND_SD_{unit}"] = line_sd_from_ci(out["LOW_SHARE"], out["HIGH_SHARE"], out[f"OPEN_{unit}"])
    return out[PREDICTION_COLUMNS]


def layer_b_to_invoice_cohorts(b_preds: pd.DataFrame, payer_weights: pd.DataFrame) -> pd.DataFrame:
    """Turn line predictions into invoices per payer, currency and issue month for model F.

    Args:
        b_preds: ``predict_layer_b_cycle`` output.
        payer_weights: share of each payer inside a line.

    Returns:
        DataFrame ``COHORT_COLUMNS``; the deviations of the statuses are combined in quadrature.
    """
    if b_preds.empty:
        return pd.DataFrame(columns=COHORT_COLUMNS)
    keys = ["ORIGIN", "LINE", "WAERK", "STATUS"]
    preds, weights = b_preds.copy(), payer_weights[[*keys, "PAYER", "WEIGHT_DC", "WEIGHT_EUR"]].copy()
    preds["ORIGIN"], weights["ORIGIN"] = pd.to_datetime(preds["ORIGIN"]), pd.to_datetime(weights["ORIGIN"])
    m = preds.merge(weights, on=keys, how="left")
    m["PAYER"] = m["PAYER"].fillna(m["LINE"]).astype(str)
    for unit in ("DC", "EUR"):
        weight = m[f"WEIGHT_{unit}"].fillna(1.0).astype(float)
        m[f"AMT_{unit}"] = m[f"PRED_{unit}"].astype(float) * weight
        m[f"SD_{unit}"] = m[f"IND_SD_{unit}"].astype(float) * weight
    out = m.groupby(["ORIGIN", "PAYER", "WAERK", "ISSUE_MONTH"], as_index=False).agg(
        AMOUNT_DC=("AMT_DC", "sum"), AMOUNT_EUR=("AMT_EUR", "sum"),
        IND_SD_DC=("SD_DC", quadrature), IND_SD_EUR=("SD_EUR", quadrature),
    ).rename(columns={"WAERK": "WAERS"})
    out["LAYER"] = "LAYER_B"
    return out[COHORT_COLUMNS].sort_values(["ORIGIN", "ISSUE_MONTH", "WAERS", "PAYER"]).reset_index(drop=True)
