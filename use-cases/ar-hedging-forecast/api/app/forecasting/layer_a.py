"""Layer A: open AR invoices at cut-off -> monthly bank cash receipts (h = 1..4) via SAP-RPT-1.6.

Pure, zero-leakage forecasting module operating on canonical ``ARCF_DP_INVOICE``,
``ARCF_DP_PAYMENT_EVENT``, and ``ARCF_DP_CREDIT_ALLOCATION`` DataFrames:
* Open population at cut-off ``t0``: ``BUDAT <= t0``, ``CPUDT <= t0``, not closed by a known
  terminal event (``FULL``, ``CENSOR``, ``REVERSED``) with ``KNOWN_DATE <= t0``.
* Net open amount subtracts known credits and partial payments (``KNOWN_DATE <= t0``).
* Labels count bank-dated receipts only (``FULL``/``PARTIAL`` with ``LABEL_SOURCE`` in
  ``DIRECT``, ``INDIRECT``, ``CHAIN``) so Layer A and Unlinked Cash ``U`` never double-count.
* Payers below ``min_cust_eur`` (100k EUR) are pooled into ``SMALL_CUSTOMER_LINE``.
* Runs 5-seed open-amount-weighted SAP-RPT-1.6 regression per horizon ``h = 1..4`` and
  emits both currency×horizon totals with independent SD and per-account ``h = 1`` rows for
  ``ARCF_DRILLDOWN_ITEMS``.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import ForecastConfig
from .labels import BUCKET_LABELS, BUCKET_LATER, BUCKET_OVERDUE_PREFIX, SMALL_CUSTOMER_LINE
from .uncertainty import line_sd_from_ci, quadrature

BANK_LABEL_SOURCES: Tuple[str, ...] = ("DIRECT", "INDIRECT", "CHAIN")
BANK_EVENT_TYPES: Tuple[str, ...] = ("FULL", "PARTIAL")
TERMINAL_EVENT_TYPES: Tuple[str, ...] = ("FULL", "CENSOR", "REVERSED")

KEY_COLS: List[str] = ["S", "LINE", "WAERS", "BUCKET"]
LAYER_A_FEATURES: List[str] = [
    "CUSTOMER_ID",
    "WAERS",
    "BUCKET",
    "LOG_OPEN",
    "N_INV",
    "LOG_AVG_INV",
    "DUE_DAY_W",
    "DAYS_TO_DUE_W",
    "ZTERM_MAIN",
    "TARGET_MONTH",
    "QUARTER_END",
    "LOG_CUST_OPEN",
    "CUST_SHARE_OVERDUE",
    "RATE_PREV",
    "POOL_RATE",
]


def bank_cash_events(events: pd.DataFrame) -> pd.DataFrame:
    """Filter ``events`` to bank-dated cash receipts (``DIRECT`` / ``INDIRECT`` / ``CHAIN``)."""
    if events.empty:
        return events.copy()
    et = events["EVENT_TYPE"].astype(str).str.upper()
    ls = events["LABEL_SOURCE"].fillna("").astype(str).str.upper()
    return events[et.isin(BANK_EVENT_TYPES) & ls.isin(BANK_LABEL_SOURCES)].copy()


def sample_open_weighted(ctx: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Draw up to ``n`` context rows without replacement, weighted by open EUR amount."""
    if len(ctx) <= n:
        return ctx.reset_index(drop=True)
    weights = np.power(10.0, pd.to_numeric(ctx["LOG_OPEN"], errors="coerce").fillna(0.0).to_numpy(dtype=float))
    weights = np.clip(weights, 1.0, None)
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(len(ctx), size=int(n), replace=False, p=weights / weights.sum())
    return ctx.iloc[np.sort(idx)].reset_index(drop=True)


def build_cut_snapshots(
    roots: pd.DataFrame,
    events: pd.DataFrame,
    credits: pd.DataFrame,
    cutoff_map: Dict[pd.Period, pd.Timestamp],
    *,
    horizons: Sequence[int] = (1, 2, 3, 4),
    min_cust_eur: float = 100_000.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build zero-leakage open-invoice snapshots at each cut-off and their realized bank cash."""
    if roots.empty or not cutoff_map:
        return pd.DataFrame(), pd.DataFrame()

    w = roots.copy()
    if "ITEM_ROLE" in w.columns:
        w = w[w["ITEM_ROLE"].astype(str).str.upper() == "ROOT"].copy()
    if "IN_WINDOW" in w.columns:
        w = w[w["IN_WINDOW"].astype(bool)].copy()
    for col in ("BUDAT", "CPUDT", "NET_DUE_DATE"):
        w[col] = pd.to_datetime(w[col], errors="coerce")
    w["NET_DUE_DATE"] = w["NET_DUE_DATE"].fillna(w["BUDAT"])
    w["ZTERM"] = w["ZTERM"].fillna("NONE").astype(str).str.strip().replace("", "NONE")
    w["WAERS"] = w["WAERS"].astype(str).str.strip().str.upper()
    w["KUNNR"] = w["KUNNR"].astype(str).str.strip()

    ev = events.copy().reset_index(drop=True) if not events.empty else pd.DataFrame(
        columns=["ROOT_INVOICE_KEY", "EVENT_TYPE", "LABEL_SOURCE", "EVENT_DATE", "KNOWN_DATE", "PAID_AMOUNT_LC", "PAID_AMOUNT_DC"]
    )
    if not ev.empty:
        ev["KNOWN_DATE"] = pd.to_datetime(ev["KNOWN_DATE"], errors="coerce")
        ev["EVENT_DATE"] = pd.to_datetime(ev["EVENT_DATE"], errors="coerce")
        if "PAID_AMOUNT_DC" not in ev.columns:
            ev["PAID_AMOUNT_DC"] = ev["PAID_AMOUNT_LC"]
        ev["IS_BANK_CASH"] = ev.index.isin(bank_cash_events(ev).index)
    else:
        ev["IS_BANK_CASH"] = pd.Series(dtype=bool)

    cr = credits.copy() if not credits.empty else pd.DataFrame(
        columns=["ROOT_INVOICE_KEY", "KNOWN_DATE", "CREDIT_AMOUNT_LC", "CREDIT_AMOUNT_DC"]
    )
    if not cr.empty:
        cr["KNOWN_DATE"] = pd.to_datetime(cr["KNOWN_DATE"], errors="coerce")
        if "CREDIT_AMOUNT_DC" not in cr.columns:
            cr["CREDIT_AMOUNT_DC"] = cr["CREDIT_AMOUNT_LC"]

    pop_parts: List[pd.DataFrame] = []
    cash_parts: List[pd.DataFrame] = []
    horizons_set = {int(h) for h in horizons}

    for s_p, cutoff in sorted(cutoff_map.items()):
        ts = pd.Timestamp(cutoff)
        known = (ev["KNOWN_DATE"] <= ts) if not ev.empty else pd.Series(dtype=bool)
        k_ev = ev[known] if not ev.empty else ev
        closed = set(k_ev.loc[k_ev["EVENT_TYPE"].isin(TERMINAL_EVENT_TYPES), "ROOT_INVOICE_KEY"]) if not k_ev.empty else set()

        mask_open = (w["CPUDT"] <= ts) & (w["BUDAT"] <= ts) & (~w["ROOT_INVOICE_KEY"].isin(closed))
        pop = w.loc[
            mask_open,
            ["ROOT_INVOICE_KEY", "KUNNR", "WAERS", "WRBTR", "DMBTR", "NET_DUE_DATE", "ZTERM"],
        ].copy()
        if pop.empty:
            continue

        if not cr.empty:
            cr_k = cr[cr["KNOWN_DATE"] <= ts].groupby("ROOT_INVOICE_KEY")[["CREDIT_AMOUNT_LC", "CREDIT_AMOUNT_DC"]].sum()
            cr_lc = pop["ROOT_INVOICE_KEY"].map(cr_k["CREDIT_AMOUNT_LC"]).fillna(0.0)
            cr_dc = pop["ROOT_INVOICE_KEY"].map(cr_k["CREDIT_AMOUNT_DC"]).fillna(0.0)
        else:
            cr_lc, cr_dc = 0.0, 0.0

        if not k_ev.empty:
            pt_k = k_ev[k_ev["EVENT_TYPE"] == "PARTIAL"].groupby("ROOT_INVOICE_KEY")[["PAID_AMOUNT_LC", "PAID_AMOUNT_DC"]].sum()
            pt_lc = pop["ROOT_INVOICE_KEY"].map(pt_k["PAID_AMOUNT_LC"]).fillna(0.0)
            pt_dc = pop["ROOT_INVOICE_KEY"].map(pt_k["PAID_AMOUNT_DC"]).fillna(0.0)
        else:
            pt_lc, pt_dc = 0.0, 0.0

        pop["OPEN"] = (pop["DMBTR"] - cr_lc - pt_lc).clip(lower=0.0)
        pop["OPEN_DC"] = (pop["WRBTR"] - cr_dc - pt_dc).clip(lower=0.0)
        pop["S"] = s_p
        pop["CUTOFF_DATE"] = ts
        pop_parts.append(pop)

        if not ev.empty:
            fut = ev[ev["ROOT_INVOICE_KEY"].isin(pop["ROOT_INVOICE_KEY"]) & (~known)]
            term = fut[fut["EVENT_TYPE"].isin(TERMINAL_EVENT_TYPES)].sort_values("KNOWN_DATE").drop_duplicates("ROOT_INVOICE_KEY")
            full = term[(term["EVENT_TYPE"] == "FULL") & term["IS_BANK_CASH"]][
                ["ROOT_INVOICE_KEY", "EVENT_DATE", "KNOWN_DATE", "PAID_AMOUNT_LC", "PAID_AMOUNT_DC"]
            ]
            part = fut[(fut["EVENT_TYPE"] == "PARTIAL") & fut["IS_BANK_CASH"] & (fut["EVENT_DATE"] > ts)][
                ["ROOT_INVOICE_KEY", "EVENT_DATE", "KNOWN_DATE", "PAID_AMOUNT_LC", "PAID_AMOUNT_DC"]
            ]
            cash = pd.concat([full, part], ignore_index=True)
            cash = cash[cash["EVENT_DATE"] > ts].copy()
            if not cash.empty:
                cash["H"] = (cash["EVENT_DATE"].dt.to_period("M").astype("int64") - int(s_p.ordinal)).astype(int)
                cash = cash[cash["H"].isin(horizons_set)].copy()
                cash["S"] = s_p
                cash_parts.append(
                    cash[["S", "ROOT_INVOICE_KEY", "H", "EVENT_DATE", "KNOWN_DATE", "PAID_AMOUNT_LC", "PAID_AMOUNT_DC"]]
                )

    if not pop_parts:
        return pd.DataFrame(), pd.DataFrame()

    pop_all = pd.concat(pop_parts, ignore_index=True)
    od = (pop_all["CUTOFF_DATE"] - pop_all["NET_DUE_DATE"]).dt.days.fillna(0).to_numpy(dtype=int)
    rel = (pop_all["NET_DUE_DATE"].dt.to_period("M").astype("int64") - pop_all["S"].astype("int64")).to_numpy(dtype=int)
    pop_all["BUCKET"] = np.select(
        [od > 90, od > 30, od > 0, rel == 0, rel == 1, rel == 2],
        list(BUCKET_LABELS),
        default=BUCKET_LATER,
    )
    cust_open = pop_all.groupby(["S", "KUNNR"])["OPEN"].transform("sum")
    pop_all["LINE"] = np.where(cust_open >= float(min_cust_eur), pop_all["KUNNR"].astype(str), SMALL_CUSTOMER_LINE)
    pop_all["DUE_DAY"] = pop_all["NET_DUE_DATE"].dt.day.fillna(15).astype(float)
    pop_all["DTD"] = (pop_all["NET_DUE_DATE"] - pop_all["CUTOFF_DATE"]).dt.days.fillna(0).astype(float)

    if cash_parts:
        cash_all = pd.concat(cash_parts, ignore_index=True).merge(
            pop_all[["S", "ROOT_INVOICE_KEY", "LINE", "WAERS", "BUCKET"]],
            on=["S", "ROOT_INVOICE_KEY"],
            how="inner",
        )
    else:
        cash_all = pd.DataFrame(
            columns=["S", "ROOT_INVOICE_KEY", "H", "EVENT_DATE", "KNOWN_DATE", "PAID_AMOUNT_LC", "PAID_AMOUNT_DC", "LINE", "WAERS", "BUCKET"]
        )
    return pop_all, cash_all


def build_feature_lines(pop: pd.DataFrame) -> pd.DataFrame:
    """Aggregate open invoice snapshots to ``S x LINE x WAERS x BUCKET`` feature lines."""
    if pop.empty:
        return pd.DataFrame()
    w = pop["OPEN"].clip(lower=1e-9)
    grouped = pop.assign(W=w, DDW=pop["DUE_DAY"] * w, DTW=pop["DTD"] * w).groupby(KEY_COLS)
    lines = grouped.agg(
        OPEN=("OPEN", "sum"),
        OPEN_DC=("OPEN_DC", "sum"),
        N_INV=("OPEN", "size"),
        W=("W", "sum"),
        DDW=("DDW", "sum"),
        DTW=("DTW", "sum"),
    ).reset_index()
    lines["DUE_DAY_W"] = lines["DDW"] / lines["W"]
    lines["DAYS_TO_DUE_W"] = lines["DTW"] / lines["W"]

    zterms = (
        pop.groupby(KEY_COLS + ["ZTERM"], as_index=False)["OPEN"]
        .sum()
        .sort_values("OPEN")
        .drop_duplicates(KEY_COLS, keep="last")
        .rename(columns={"ZTERM": "ZTERM_MAIN"})[KEY_COLS + ["ZTERM_MAIN"]]
    )
    lines = lines.merge(zterms, on=KEY_COLS, how="left")

    is_ov = pop["BUCKET"].str.startswith(BUCKET_OVERDUE_PREFIX)
    cust_tot = (
        pop.assign(OV_OPEN=np.where(is_ov, pop["OPEN"], 0.0))
        .groupby(["S", "LINE"], as_index=False)
        .agg(CO=("OPEN", "sum"), OV=("OV_OPEN", "sum"))
    )
    lines = lines.merge(cust_tot, on=["S", "LINE"])
    lines["LOG_CUST_OPEN"] = np.log10(lines["CO"].clip(lower=1.0))
    lines["CUST_SHARE_OVERDUE"] = lines["OV"] / lines["CO"].where(lines["CO"] > 0)
    lines["LOG_OPEN"] = np.log10(lines["OPEN"].clip(lower=1.0))
    lines["LOG_AVG_INV"] = np.log10((lines["OPEN"] / lines["N_INV"]).clip(lower=1.0))
    lines["CUSTOMER_ID"] = np.where(lines["LINE"] == SMALL_CUSTOMER_LINE, SMALL_CUSTOMER_LINE, "cust-" + lines["LINE"].astype(str))

    ccy = lines.groupby(["S", "WAERS"], as_index=False)[["OPEN_DC", "OPEN"]].sum()
    ccy["CCY_FX"] = ccy["OPEN_DC"] / ccy["OPEN"].where(ccy["OPEN"] > 0)
    lines = lines.merge(ccy[["S", "WAERS", "CCY_FX"]], on=["S", "WAERS"], how="left")
    line_fx = lines["OPEN_DC"] / lines["OPEN"].where(lines["OPEN"] > 0)
    lines["FX_DC_PER_LC"] = np.where(
        lines["WAERS"] == "EUR",
        1.0,
        line_fx.fillna(lines["CCY_FX"]).fillna(1.0),
    )
    return lines.drop(columns=["W", "DDW", "DTW", "CO", "OV", "CCY_FX"])


def build_ctx_and_query(
    lines_all: pd.DataFrame,
    line_cash: pd.DataFrame,
    cutoff_map: Dict[pd.Period, pd.Timestamp],
    asof: pd.Period,
    *,
    h: int = 1,
    n_ctx: int = 6,
    min_ctx_line: float = 50_000.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly ex-ante context and query DataFrames for origin ``asof`` and horizon ``h``."""
    s_all = sorted(lines_all["S"].unique())

    def eligible(m_asof: pd.Period, n: int) -> List[pd.Period]:
        return [m for m in s_all if m <= m_asof - (int(h) + 1)][-int(n) :]

    def labels(ss: List[pd.Period], known_by: pd.Timestamp) -> pd.DataFrame:
        sub = lines_all[lines_all["S"].isin(ss)].set_index(KEY_COLS)
        if sub.empty:
            return sub.reset_index().assign(CASH=pd.Series(dtype=float))
        if line_cash.empty:
            sub["CASH"] = 0.0
            return sub.reset_index()
        paid = (
            line_cash[
                (line_cash["S"].isin(ss))
                & (line_cash["H"] == int(h))
                & (line_cash["KNOWN_DATE"] <= known_by)
            ]
            .groupby(KEY_COLS)["PAID_AMOUNT_LC"]
            .sum()
        )
        sub["CASH"] = paid.reindex(sub.index).fillna(0.0).to_numpy()
        return sub.reset_index()

    def pool_rates(m_asof: pd.Period) -> Dict[str, Any]:
        ss = eligible(m_asof, n_ctx)
        if not ss:
            empty = pd.Series(dtype=float)
            return {"CCY_BUCKET": empty, "BUCKET": empty, "CCY": empty, "ALL": np.nan}
        labeled = labels(ss, cutoff_map[m_asof])
        a = labeled.groupby(["WAERS", "BUCKET"])[["CASH", "OPEN"]].sum()
        b = labeled.groupby("BUCKET")[["CASH", "OPEN"]].sum()
        c = labeled.groupby("WAERS")[["CASH", "OPEN"]].sum()
        open_all = float(labeled["OPEN"].sum())
        return {
            "CCY_BUCKET": (a["CASH"] / a["OPEN"].where(a["OPEN"] > 0)).where(a["OPEN"] >= 1e6),
            "BUCKET": b["CASH"] / b["OPEN"].where(b["OPEN"] > 0),
            "CCY": c["CASH"] / c["OPEN"].where(c["OPEN"] > 0),
            "ALL": float(labeled["CASH"].sum()) / open_all if open_all > 0 else np.nan,
        }

    def apply_pool(df: pd.DataFrame, rates: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        pool = pd.Series(list(zip(df["WAERS"], df["BUCKET"])), dtype=object).map(rates["CCY_BUCKET"])
        pool = pd.to_numeric(pool, errors="coerce").fillna(
            df["BUCKET"].map(rates["BUCKET"]).reset_index(drop=True)
        )
        fallback = pool.fillna(df["WAERS"].map(rates["CCY"]).reset_index(drop=True)).fillna(rates["ALL"])
        return pool.to_numpy(dtype=float), fallback.to_numpy(dtype=float)

    def own_prev(df: pd.DataFrame, m_asof: pd.Period) -> np.ndarray:
        ss = eligible(m_asof, 3)
        if not ss:
            return np.full(len(df), np.nan, dtype=float)
        labeled = labels(ss, cutoff_map[m_asof])
        g = labeled.groupby(["LINE", "WAERS", "BUCKET"])[["CASH", "OPEN"]].sum()
        rate = g["CASH"] / g["OPEN"].where(g["OPEN"] > 0)
        return pd.Series(list(zip(df["LINE"], df["WAERS"], df["BUCKET"]))).map(rate).to_numpy(dtype=float)

    def enrich(df: pd.DataFrame, m_asof: pd.Period) -> pd.DataFrame:
        out = df.copy()
        out["POOL_RATE"], out["FALLBACK_RATE"] = apply_pool(out, pool_rates(m_asof))
        out["RATE_PREV"] = own_prev(out, m_asof)
        tm = m_asof + int(h)
        out["TARGET_MONTH"] = int(tm.month)
        out["QUARTER_END"] = int(tm.month in (3, 6, 9, 12))
        return out

    ss = eligible(asof, n_ctx)
    query = enrich(lines_all[lines_all["S"] == asof], asof).reset_index(drop=True)
    if not ss or query.empty:
        return pd.DataFrame(), query

    ctx = pd.concat([enrich(lines_all[lines_all["S"] == m], m) for m in ss], ignore_index=True)
    lab = labels(ss, cutoff_map[asof])[KEY_COLS + ["CASH"]]
    ctx = ctx.merge(lab, on=KEY_COLS)
    ctx["RATE"] = (ctx["CASH"] / ctx["OPEN"].where(ctx["OPEN"] > 0)).clip(0.0, 1.2)
    ctx = ctx[ctx["OPEN"] >= float(min_ctx_line)].reset_index(drop=True)
    return ctx, query


def predict_layer_a_cycle(
    roots: pd.DataFrame,
    events: pd.DataFrame,
    credits: pd.DataFrame,
    cutoff_map: Dict[pd.Period, pd.Timestamp],
    origin_cycle: str,
    *,
    config: ForecastConfig,
    rpt_regress_fn: Callable[[pd.DataFrame, pd.DataFrame, Sequence[str], str], pd.DataFrame],
    horizons: Optional[Sequence[int]] = None,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Run multi-horizon Layer A for one ``origin_cycle`` and return monthly totals + drill-down rows.

    Returns:
        ``(monthly_df, drilldown_items)`` where ``monthly_df`` has columns
        ``[CYCLE, H, TARGET_MONTH, CCY, A_DC, A_EUR, A_IND_SD_DC, A_IND_SD_EUR]`` and
        ``drilldown_items`` holds top-10 open-invoice accounts per currency for ``h = 1``.
    """
    hs = tuple(int(h) for h in (horizons or config.cash_horizons))
    s_p = pd.Period(origin_cycle, "M")
    if s_p not in cutoff_map:
        raise ValueError(f"Origin cycle {origin_cycle!r} not found in cutoff_map.")

    pop, cash = build_cut_snapshots(
        roots,
        events,
        credits,
        cutoff_map,
        horizons=hs,
        min_cust_eur=config.layer_a_min_cust_eur,
    )
    if pop.empty:
        return (
            pd.DataFrame(columns=["CYCLE", "H", "TARGET_MONTH", "CCY", "A_DC", "A_EUR", "A_IND_SD_DC", "A_IND_SD_EUR"]),
            [],
        )

    lines_all = build_feature_lines(pop)
    line_cash = (
        cash.groupby(KEY_COLS + ["H", "KNOWN_DATE"], as_index=False)["PAID_AMOUNT_LC"].sum()
        if not cash.empty
        else pd.DataFrame(columns=KEY_COLS + ["H", "KNOWN_DATE", "PAID_AMOUNT_LC"])
    )

    out_rows: List[Dict[str, Any]] = []
    drilldown_items: List[Dict[str, Any]] = []

    for h in hs:
        ctx, query = build_ctx_and_query(
            lines_all,
            line_cash,
            cutoff_map,
            s_p,
            h=h,
            n_ctx=config.layer_a_n_ctx,
            min_ctx_line=config.layer_a_min_ctx_line_eur,
        )
        if query.empty:
            continue

        fallback = pd.to_numeric(query["FALLBACK_RATE"], errors="coerce").fillna(0.0).clip(0.0, 1.2)
        if ctx.empty:
            rate = fallback.to_numpy(dtype=float)
            lo_rate = np.clip(rate * 0.85, 0.0, 1.2)
            hi_rate = np.clip(rate * 1.15, 0.0, 1.2)
        else:
            preds, lows, highs = [], [], []
            for seed in config.seeds:
                sampled = sample_open_weighted(ctx, config.draw_rows, int(seed))
                res = rpt_regress_fn(sampled, query, LAYER_A_FEATURES, "RATE")
                p_arr = pd.to_numeric(res["PRED"], errors="coerce").fillna(fallback).clip(0.0, 1.2).to_numpy(dtype=float)
                lo_arr = (
                    pd.to_numeric(res["LOW"], errors="coerce").fillna(pd.Series(p_arr)).clip(0.0, 1.2).to_numpy(dtype=float)
                    if "LOW" in res.columns
                    else p_arr
                )
                hi_arr = (
                    pd.to_numeric(res["HIGH"], errors="coerce").fillna(pd.Series(p_arr)).clip(0.0, 1.2).to_numpy(dtype=float)
                    if "HIGH" in res.columns
                    else p_arr
                )
                preds.append(p_arr)
                lows.append(lo_arr)
                highs.append(hi_arr)
            rate = np.column_stack(preds).mean(axis=1)
            lo_rate = np.column_stack(lows).mean(axis=1)
            hi_rate = np.column_stack(highs).mean(axis=1)

        open_eur = query["OPEN"].to_numpy(dtype=float)
        fx_dc = query["FX_DC_PER_LC"].to_numpy(dtype=float)
        a_eur = rate * open_eur
        a_dc = a_eur * fx_dc
        sd_eur = line_sd_from_ci(lo_rate, hi_rate, open_eur)
        sd_dc = sd_eur * fx_dc

        scored = pd.DataFrame(
            {
                "LINE": query["LINE"].astype(str).to_numpy(),
                "WAERS": query["WAERS"].astype(str).to_numpy(),
                "N_INV": query["N_INV"].to_numpy(dtype=int),
                "OPEN_DC": query["OPEN_DC"].to_numpy(dtype=float),
                "OPEN_EUR": open_eur,
                "A_DC": a_dc,
                "A_EUR": a_eur,
                "A_IND_SD_DC": sd_dc,
                "A_IND_SD_EUR": sd_eur,
            }
        )

        target_month = str(s_p + int(h))
        for ccy, grp in scored.groupby("WAERS"):
            out_rows.append(
                {
                    "CYCLE": origin_cycle,
                    "H": int(h),
                    "TARGET_MONTH": target_month,
                    "CCY": str(ccy),
                    "A_DC": float(grp["A_DC"].sum()),
                    "A_EUR": float(grp["A_EUR"].sum()),
                    "A_IND_SD_DC": quadrature(grp["A_IND_SD_DC"]),
                    "A_IND_SD_EUR": quadrature(grp["A_IND_SD_EUR"]),
                }
            )

        if int(h) == 1:
            total_by_ccy = scored.groupby("WAERS")["OPEN_DC"].sum().to_dict()
            named = scored[scored["LINE"] != SMALL_CUSTOMER_LINE]
            by_acct = named.groupby(["LINE", "WAERS"], as_index=False).agg(
                N_INV=("N_INV", "sum"),
                OPEN_DC=("OPEN_DC", "sum"),
                OPEN_EUR=("OPEN_EUR", "sum"),
                PRED_H1_DC=("A_DC", "sum"),
            )
            for ccy, grp in by_acct.groupby("WAERS"):
                total_dc = float(total_by_ccy.get(ccy) or 0.0) or 1.0
                for r in grp.sort_values("OPEN_DC", ascending=False).head(10).itertuples(index=False):
                    drilldown_items.append(
                        {
                            "currency": str(ccy),
                            "layer": "OPEN_INVOICES",
                            "account_id": str(r.LINE),
                            "item_count": int(r.N_INV),
                            "open_amount_dc": round(float(r.OPEN_DC), 2),
                            "open_amount_eur": round(float(r.OPEN_EUR), 2),
                            "predicted_h1_dc": round(float(r.PRED_H1_DC), 2),
                            "avg_payment_delay_days": None,
                            "share_of_layer_pct": round(float(r.OPEN_DC) / total_dc * 100.0, 2),
                        }
                    )

    monthly_df = pd.DataFrame(
        out_rows,
        columns=["CYCLE", "H", "TARGET_MONTH", "CCY", "A_DC", "A_EUR", "A_IND_SD_DC", "A_IND_SD_EUR"],
    )
    return monthly_df, drilldown_items
