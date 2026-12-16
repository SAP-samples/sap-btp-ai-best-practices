"""Layer B features: what SAP-RPT-1 sees of an open-order line, without its own answer.

A line is payer x currency x order status at one cut-off. Two of its features are past rates (which
part of earlier open orders was invoiced k months later). Every past line gets the rates that were
known on its own cut-off day, from earlier cut-offs only. The rate of a line never enters its own
features, so the model cannot read the answer it is asked for.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from .config import ForecastConfig

LINE_KEYS: List[str] = ["LINE", "WAERK", "STATUS"]
LAYER_B_FEATURES: List[str] = [
    "CUSTOMER_ID",
    "WAERK",
    "STATUS",
    "LOG_OPEN_EUR",
    "N_ITEMS",
    "LOG_AVG_ITEM_EUR",
    "DAYS_SINCE_ERDAT_W",
    "DAYS_TO_EDATU_W",
    "EDATU_DAY_W",
    "DELIVERED_SHARE",
    "CONFIRMED_SHARE",
    "AUART_MAIN",
    "VKORG_MAIN",
    "ZTERM_MAIN",
    "TARGET_MONTH",
    "TARGET_QUARTER_END",
    "LINE_RATE_PREV3",
    "CCY_STATUS_RATE_PREV6",
]
TARGET = "RATE"


def mature_panel_rows(panel: pd.DataFrame, horizon_k: int, asof: pd.Timestamp) -> pd.DataFrame:
    """Past lines whose invoicing k months later was fully known on the day ``asof``.

    Args:
        panel: ``layer_b_panel.build_snapshot_panel_and_billing`` panel.
        horizon_k: months after the cut-off month.
        asof: cut-off day.

    Returns:
        Rows of earlier cut-offs whose target month ended before the month of ``asof`` and whose
        invoices (and reversals) were all entered by that day.
    """
    ts = pd.Timestamp(asof)
    return panel[
        (panel["HORIZON_K"] == int(horizon_k))
        & (panel["TARGET_MONTH"] <= pd.Period(ts, "M") - 1)
        & (panel["ORIGIN"] < ts)
        & (panel["KNOWN_DATE_MAX"].isna() | (panel["KNOWN_DATE_MAX"] <= ts))
    ]


def pooled_status_rate(rows: pd.DataFrame, query: pd.DataFrame, min_ccy_status_eur: float) -> np.ndarray:
    """Past rate per currency and status; per status when that pool is too small.

    Args:
        rows: past lines.
        query: lines that need a rate.
        min_ccy_status_eur: open EUR a currency x status pool needs.

    Returns:
        Rate in [0, 1] per query row, NaN when neither pool exists.
    """
    cs = rows.groupby(["WAERK", "STATUS"], as_index=False)[["BILLED_DC", "OPEN_DC", "OPEN_EUR"]].sum()
    cs["_CCY_RATE"] = np.where(
        cs["OPEN_EUR"] >= float(min_ccy_status_eur),
        (cs["BILLED_DC"] / cs["OPEN_DC"].clip(lower=1e-9)).clip(0.0, 1.0),
        np.nan,
    )
    st = rows.groupby("STATUS", as_index=False)[["BILLED_EUR", "OPEN_EUR"]].sum()
    st["_ST_RATE"] = np.where(st["OPEN_EUR"] > 0, (st["BILLED_EUR"] / st["OPEN_EUR"]).clip(0.0, 1.0), np.nan)
    m = (
        query[["WAERK", "STATUS"]]
        .merge(cs[["WAERK", "STATUS", "_CCY_RATE"]], on=["WAERK", "STATUS"], how="left")
        .merge(st[["STATUS", "_ST_RATE"]], on="STATUS", how="left")
    )
    return m["_CCY_RATE"].fillna(m["_ST_RATE"]).to_numpy(dtype=float)


def attach_historical_rates(
    lines: pd.DataFrame, panel: pd.DataFrame, asof: pd.Timestamp, horizon_k: int, min_ccy_status_eur: float
) -> pd.DataFrame:
    """Add target month and past rates, with what was known on the day ``asof``.

    Args:
        lines: lines of the cut-off ``asof``.
        panel: all past lines.
        asof: cut-off day of ``lines``.
        horizon_k: months after the cut-off month.
        min_ccy_status_eur: see ``pooled_status_rate``.

    Returns:
        ``lines`` with TARGET_MONTH, TARGET_QUARTER_END, LINE_RATE_PREV3 (last 3 cut-offs of the same
        line) and CCY_STATUS_RATE_PREV6 (last 6 cut-offs).
    """
    out = lines.copy()
    target = pd.Period(asof, "M") + int(horizon_k)
    out["TARGET_MONTH"] = int(target.month)
    out["TARGET_QUARTER_END"] = int(target.month in (3, 6, 9, 12))
    hist = mature_panel_rows(panel, horizon_k, asof) if not panel.empty else panel
    if hist.empty:
        out["LINE_RATE_PREV3"] = np.nan
        out["CCY_STATUS_RATE_PREV6"] = np.nan
        return out

    last3 = hist.sort_values([*LINE_KEYS, "ORIGIN"]).groupby(LINE_KEYS, sort=False).tail(3)
    own = last3.groupby(LINE_KEYS, as_index=False)[["BILLED_DC", "OPEN_DC"]].sum()
    own["LINE_RATE_PREV3"] = np.where(own["OPEN_DC"] > 0, (own["BILLED_DC"] / own["OPEN_DC"]).clip(0.0, 1.0), np.nan)
    out = out.merge(own[[*LINE_KEYS, "LINE_RATE_PREV3"]], on=LINE_KEYS, how="left")

    recent = sorted(hist["ORIGIN"].unique())[-6:]
    out["CCY_STATUS_RATE_PREV6"] = pooled_status_rate(hist[hist["ORIGIN"].isin(recent)], out, min_ccy_status_eur)
    return out


def build_layer_b_features(
    panel: pd.DataFrame, query_lines: pd.DataFrame, cutoff: pd.Timestamp, horizon_k: int, config: ForecastConfig
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Context and query tables of SAP-RPT-1 for one cut-off and months ahead.

    Args:
        panel: all past lines with their rate.
        query_lines: lines open at ``cutoff``.
        cutoff: cut-off day.
        horizon_k: months after the cut-off month.
        config: forecasting configuration.

    Returns:
        (context, query). The context holds the last ``layer_b_ctx_months`` mature cut-offs, each with
        the rates known on its own day.
    """
    ts = pd.Timestamp(cutoff)
    min_eur = config.layer_b_min_ccy_status_eur
    query = attach_historical_rates(query_lines, panel, ts, horizon_k, min_eur)
    query["HORIZON_K"] = int(horizon_k)
    mature = mature_panel_rows(panel, horizon_k, ts)
    if mature.empty:
        return pd.DataFrame(columns=[*LAYER_B_FEATURES, TARGET, "OPEN_EUR", "OPEN_DC", "ORIGIN"]), query
    origins = sorted(mature["ORIGIN"].unique())[-int(config.layer_b_ctx_months) :]
    parts = [
        attach_historical_rates(mature[mature["ORIGIN"] == o], panel, pd.Timestamp(o), horizon_k, min_eur) for o in origins
    ]
    return pd.concat(parts, ignore_index=True), query
