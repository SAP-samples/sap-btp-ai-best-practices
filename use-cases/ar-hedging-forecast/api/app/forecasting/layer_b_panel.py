"""Layer B inputs: open-order lines of every cut-off and what was invoiced from them afterwards.

From the order snapshots (``ARCF_DP_OPEN_ORDER_SNAPSHOT``), the invoices and the invoice-order links:
* the **panel**: one row per line (payer x currency x status), cut-off and month ahead, with its RATE =
  invoiced / open, in the currency of the order;
* the **cycle billing**: every later invoice of each cut-off, marked IN_B when it came from an order
  open that day. The part that did not is the history of layer C.

An invoice can be split over several orders. The shares may be below 0 or above 1 (credit lines inside
an invoice); they are kept as they are, with one more row for the rest, so that layer B and layer C
always add up to the invoice.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .cohort_rules import assign_cohort_month, layer_a_mask, original_invoices, pool_small_payers, reversal_dates_of
from .labels import SMALL_CUSTOMER_LINE
from .layer_b_features import TARGET
from .sales_org import normalize_sales_org

logger = logging.getLogger(__name__)

POOL_KEYS: List[str] = ["ORIGIN", "LINE", "WAERK", "STATUS"]
REALIZED_COLUMNS: List[str] = ["LINE", "WAERK", "STATUS", "HORIZON_K", "BILLED_DC", "BILLED_EUR", "KNOWN_DATE_MAX"]
CYCLE_ROW_COLUMNS: List[str] = [
    "ORIGIN", "CYCLE_MONTH", "HORIZON_K", "TARGET_MONTH", "SALES_ORG", "PAYER", "WAERS", "IN_B",
    "AMOUNT_DC", "AMOUNT_EUR", "KNOWN_DATE_MAX", "GROSS_DC", "GROSS_EUR", "REV_KNOWN_DATE", "LATE_ENTRY_DATE",
]
MIN_PAST_SNAPSHOTS = 3  # cycles the recent average of layer C needs


def item_features(open_items: pd.DataFrame) -> pd.DataFrame:
    """Per-item features of one order snapshot.

    Args:
        open_items: snapshot rows of one cut-off (ORIGIN, ERDAT, EDATU_T0, DELIVERED_SHARE,
            CONFIRMED_SHARE, ...).

    Returns:
        Copy with DAYS_SINCE_ERDAT (not below 0), DAYS_TO_EDATU (between -180 and 365) and EDATU_DAY.
        A missing delivery date stays missing.

    Raises:
        ValueError: when the snapshot has no delivered / confirmed shares.
    """
    out = open_items.copy()
    for col in ("DELIVERED_SHARE", "CONFIRMED_SHARE"):
        if col not in out.columns or out[col].isna().any():
            days = ", ".join(sorted({d.strftime("%Y-%m-%d") for d in pd.to_datetime(out["ORIGIN"])}))
            raise ValueError(
                f"Order snapshots without {col} at {days}. Reload the sales order step of the ETL (step 'sd') for those dates."
            )
        out[col] = out[col].astype(float)
    origin, delivery = pd.to_datetime(out["ORIGIN"]), pd.to_datetime(out["EDATU_T0"])
    out["DAYS_SINCE_ERDAT"] = (origin - pd.to_datetime(out["ERDAT"])).dt.days.astype(float).clip(lower=0.0)
    out["DAYS_TO_EDATU"] = (delivery - origin).dt.days.astype(float).clip(-180.0, 365.0)
    out["EDATU_DAY"] = delivery.dt.day.astype(float)
    return out


def pool_order_lines(open_items: pd.DataFrame, *, min_payer_eur: float = 100_000.0) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Pool the open items of one snapshot into lines (payer or small-customer line x currency x status).

    Args:
        open_items: snapshot rows of one cut-off.
        min_payer_eur: open EUR a payer needs to have its own line.

    Returns:
        (lines with features, share of each payer inside its line). Averages are weighted by open EUR.
    """
    if open_items.empty:
        return pd.DataFrame(), pd.DataFrame()
    df = item_features(open_items)
    df["LINE"] = pool_small_payers(df, min_payer_eur)
    w = df["OPEN_EUR"].clip(lower=1e-9).to_numpy(dtype=float)
    dated = df["DAYS_TO_EDATU"].notna().to_numpy(dtype=bool)
    df["_W"] = w
    df["_AGE_W"] = df["DAYS_SINCE_ERDAT"].fillna(0.0).to_numpy(dtype=float) * w
    df["_W_ED"] = np.where(dated, w, 0.0)
    df["_DTE_W"] = np.where(dated, df["DAYS_TO_EDATU"].fillna(0.0).to_numpy(dtype=float) * w, 0.0)
    df["_EDY_W"] = np.where(dated, df["EDATU_DAY"].fillna(0.0).to_numpy(dtype=float) * w, 0.0)
    df["_DEL_W"] = df["DELIVERED_SHARE"].to_numpy(dtype=float) * w
    df["_CNF_W"] = df["CONFIRMED_SHARE"].to_numpy(dtype=float) * w

    sums = {c: (c, "sum") for c in ("OPEN_DC", "OPEN_EUR", "_W", "_AGE_W", "_W_ED", "_DTE_W", "_EDY_W", "_DEL_W", "_CNF_W")}
    lines = df.groupby(POOL_KEYS, as_index=False).agg(N_ITEMS=("OPEN_DC", "size"), **sums)
    has_date = lines["_W_ED"] > 0.0
    lines["CUSTOMER_ID"] = np.where(lines["LINE"] == SMALL_CUSTOMER_LINE, SMALL_CUSTOMER_LINE, "cust-" + lines["LINE"].astype(str))
    lines["LOG_OPEN_EUR"] = np.log10(np.maximum(lines["OPEN_EUR"].to_numpy(dtype=float), 1.0))
    lines["LOG_AVG_ITEM_EUR"] = np.log10(
        np.maximum(lines["OPEN_EUR"].to_numpy(dtype=float) / np.maximum(lines["N_ITEMS"].to_numpy(dtype=float), 1.0), 1.0)
    )
    lines["DAYS_SINCE_ERDAT_W"] = lines["_AGE_W"] / lines["_W"]
    lines["DAYS_TO_EDATU_W"] = np.where(has_date, lines["_DTE_W"] / lines["_W_ED"].where(has_date), np.nan)
    lines["EDATU_DAY_W"] = np.where(has_date, lines["_EDY_W"] / lines["_W_ED"].where(has_date), np.nan)
    lines["DELIVERED_SHARE"] = (lines["_DEL_W"] / lines["_W"]).clip(0.0, 1.0)
    lines["CONFIRMED_SHARE"] = (lines["_CNF_W"] / lines["_W"]).clip(0.0, 1.0)

    # Main order type, organisation and payment terms of the line: the largest open value, then alphabetical.
    for src, out_col in (("AUART", "AUART_MAIN"), ("VKORG", "VKORG_MAIN"), ("ZTERM", "ZTERM_MAIN")):
        main = (
            df.groupby([*POOL_KEYS, src], as_index=False)["OPEN_EUR"].sum()
            .sort_values([*POOL_KEYS, "OPEN_EUR", src], ascending=[True, True, True, True, False, True])
            .drop_duplicates(POOL_KEYS, keep="first")[[*POOL_KEYS, src]]
            .rename(columns={src: out_col})
        )
        lines = lines.merge(main, on=POOL_KEYS, how="left")
    lines = lines.drop(columns=[c for c in lines.columns if c.startswith("_")]).sort_values(POOL_KEYS).reset_index(drop=True)

    weights = df.groupby(["ORIGIN", "LINE", "PAYER", "WAERK", "STATUS"], as_index=False)[["OPEN_DC", "OPEN_EUR"]].sum()
    for unit in ("DC", "EUR"):
        total = weights.groupby(POOL_KEYS)[f"OPEN_{unit}"].transform("sum")
        weights[f"WEIGHT_{unit}"] = np.where(total > 0, weights[f"OPEN_{unit}"] / total.where(total > 0, 1.0), 0.0)
    return lines, weights


def invoice_order_rows(
    invoices: pd.DataFrame, links: pd.DataFrame, events: pd.DataFrame, lag_days: int
) -> pd.DataFrame:
    """Every invoice split over the orders it came from, plus the part that came from none.

    Args:
        invoices: ``ARCF_DP_INVOICE`` rows.
        links: ``ARCF_DP_INVOICE_ORDER_LINK`` rows (share of the invoice per order item).
        events: payment events (reversals).
        lag_days: days after month end in which an entry still counts for that month.

    Returns:
        DataFrame [VBELN, POSNR, PAYER, WAERS, SALES_ORG, BUDAT, CPUDT, COHORT_M, AMOUNT_DC, AMOUNT_EUR,
        REVERSAL_KNOWN_DATE]; the part without an order has empty VBELN and POSNR.
    """
    inv = original_invoices(invoices)
    keys = inv["ROOT_INVOICE_KEY"].astype(str)
    base = pd.DataFrame(
        {
            "ROOT_INVOICE_KEY": keys.to_numpy(),
            "PAYER": inv["KUNNR"].astype(str).str.strip().to_numpy(),
            "WAERS": inv["WAERS"].astype(str).str.strip().str.upper().to_numpy(),
            "SALES_ORG": normalize_sales_org(inv["SALES_ORG"]).to_numpy(),
            "BUDAT": pd.to_datetime(inv["BUDAT"]).to_numpy(),
            "CPUDT": pd.to_datetime(inv["CPUDT"]).to_numpy(),
            "WRBTR": pd.to_numeric(inv["WRBTR"], errors="coerce").fillna(0.0).to_numpy(),
            "DMBTR": pd.to_numeric(inv["DMBTR"], errors="coerce").fillna(0.0).to_numpy(),
            "REVERSAL_KNOWN_DATE": reversal_dates_of(keys, events).to_numpy(),
        }
    )
    base["COHORT_M"] = assign_cohort_month(base["BUDAT"], base["CPUDT"], lag_days)
    if links.empty:
        split = pd.DataFrame(columns=["ROOT_INVOICE_KEY", "VBELN", "POSNR", "SHARE"])
    else:
        split = pd.DataFrame(
            {
                "ROOT_INVOICE_KEY": links["ROOT_INVOICE_KEY"].astype(str),
                "VBELN": links["VBELN"].astype(str).str.strip(),
                "POSNR": links["POSNR"].astype(str).str.strip(),
                "SHARE": pd.to_numeric(links["ALLOC_SHARE"], errors="coerce").fillna(0.0),
            }
        )
    linked = base.merge(split, on="ROOT_INVOICE_KEY", how="inner")
    rest_share = 1.0 - base["ROOT_INVOICE_KEY"].map(split.groupby("ROOT_INVOICE_KEY")["SHARE"].sum()).astype(float).fillna(0.0)
    rest = base.assign(VBELN="", POSNR="", SHARE=rest_share)[rest_share.abs() > 1e-9]
    out = pd.concat([linked, rest], ignore_index=True) if len(linked) else rest.reset_index(drop=True)
    out["AMOUNT_DC"] = out["WRBTR"] * out["SHARE"]
    out["AMOUNT_EUR"] = out["DMBTR"] * out["SHARE"]
    return out.drop(columns=["ROOT_INVOICE_KEY", "WRBTR", "DMBTR", "SHARE"])


def future_billing_by_horizon(rows: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Invoice rows that were not in the books at a cut-off, with the months ahead they fall in.

    Args:
        rows: ``invoice_order_rows`` output.
        cutoff: cut-off day.

    Returns:
        Copy with HORIZON_K (0 = rest of the cut-off month), GROSS_* (amount before a reversal),
        AMOUNT_* (0 for reversed invoices) and KNOWN_DATE (entry, or entry of the reversal when later).
    """
    ts = pd.Timestamp(cutoff)
    month = pd.Period(ts, "M")
    fut = rows[~layer_a_mask(rows["BUDAT"], rows["CPUDT"], ts)].copy()
    ahead = (fut["COHORT_M"].astype("int64") - int(month.ordinal)).astype(int)
    fut["HORIZON_K"] = np.where(fut["BUDAT"].dt.to_period("M") == month, 0, ahead)
    reversal = pd.to_datetime(fut["REVERSAL_KNOWN_DATE"])
    for unit in ("DC", "EUR"):
        fut[f"GROSS_{unit}"] = fut[f"AMOUNT_{unit}"]
        fut[f"AMOUNT_{unit}"] = fut[f"AMOUNT_{unit}"].where(reversal.isna(), 0.0)
    fut["KNOWN_DATE"] = fut["CPUDT"].where(~(reversal > fut["CPUDT"]).fillna(False), reversal)
    return fut


def realized_billing(fut: pd.DataFrame, line_of_item: pd.DataFrame) -> pd.DataFrame:
    """Invoiced amount per line and month ahead, from the orders open at the cut-off.

    Args:
        fut: ``future_billing_by_horizon`` output.
        line_of_item: [VBELN, POSNR, LINE, WAERK, STATUS] of the items open at the cut-off.

    Returns:
        DataFrame ``REALIZED_COLUMNS``.
    """
    b = fut.merge(line_of_item, on=["VBELN", "POSNR"], how="inner")
    if b.empty:
        return pd.DataFrame(columns=REALIZED_COLUMNS)
    return b.groupby(["LINE", "WAERK", "STATUS", "HORIZON_K"], as_index=False).agg(
        BILLED_DC=("AMOUNT_DC", "sum"), BILLED_EUR=("AMOUNT_EUR", "sum"), KNOWN_DATE_MAX=("KNOWN_DATE", "max")
    )


def panel_of_cut(lines: pd.DataFrame, realized: pd.DataFrame, month: pd.Period, horizons: Sequence[int]) -> pd.DataFrame:
    """Panel rows of one cut-off: every line and month ahead with its RATE (in the order currency).

    Args:
        lines: ``pool_order_lines`` output.
        realized: ``realized_billing`` output.
        month: cut-off month.
        horizons: months ahead.

    Returns:
        Lines with HORIZON_K, TARGET_MONTH, BILLED_DC, BILLED_EUR, KNOWN_DATE_MAX and RATE.
    """
    grid = lines.merge(pd.DataFrame({"HORIZON_K": [int(k) for k in horizons]}), how="cross")
    grid["TARGET_MONTH"] = pd.PeriodIndex.from_ordinals(grid["HORIZON_K"].to_numpy(dtype="int64") + month.ordinal, freq="M")
    if realized.empty:
        grid["BILLED_DC"], grid["BILLED_EUR"], grid["KNOWN_DATE_MAX"] = 0.0, 0.0, pd.NaT
    else:
        grid = grid.merge(realized, on=["LINE", "WAERK", "STATUS", "HORIZON_K"], how="left")
    for col in ("BILLED_DC", "BILLED_EUR"):
        grid[col] = grid[col].fillna(0.0).clip(lower=0.0)
    open_dc = grid["OPEN_DC"]
    grid[TARGET] = np.where(open_dc > 0, (grid["BILLED_DC"] / open_dc.where(open_dc > 0, 1.0)).clip(0.0, 1.0), 0.0)
    return grid


def cycle_billing_of_cut(
    fut: pd.DataFrame, line_of_item: pd.DataFrame, cutoff: pd.Timestamp, month: pd.Period
) -> pd.DataFrame:
    """Later invoices of one cut-off per organisation, payer and currency, marked IN_B.

    Rows keep the entry date of reversals and of late invoices, so a later cut-off can read them as SAP
    showed them that day (``layer_c_history.history_amounts_at_cut``).

    Args:
        fut: ``future_billing_by_horizon`` output limited to the wanted months.
        line_of_item: items open at the cut-off.
        cutoff: cut-off day.
        month: cut-off month.

    Returns:
        DataFrame ``CYCLE_ROW_COLUMNS``.
    """
    f = fut.merge(line_of_item[["VBELN", "POSNR"]].assign(IN_B=True), on=["VBELN", "POSNR"], how="left")
    f["IN_B"] = f["IN_B"].notna()
    target = pd.PeriodIndex.from_ordinals(f["HORIZON_K"].to_numpy(dtype="int64") + month.ordinal, freq="M")
    f["TARGET_MONTH"] = target.astype(str)
    f["LATE_ENTRY_DATE"] = f["CPUDT"].where(f["CPUDT"].to_numpy() > target.end_time.normalize().to_numpy(), pd.NaT)
    f["REV_KNOWN_DATE"] = pd.to_datetime(f["REVERSAL_KNOWN_DATE"])
    keys = ["HORIZON_K", "TARGET_MONTH", "SALES_ORG", "PAYER", "WAERS", "IN_B", "REV_KNOWN_DATE", "LATE_ENTRY_DATE"]
    out = f.groupby(keys, as_index=False, dropna=False).agg(
        AMOUNT_DC=("AMOUNT_DC", "sum"), AMOUNT_EUR=("AMOUNT_EUR", "sum"),
        GROSS_DC=("GROSS_DC", "sum"), GROSS_EUR=("GROSS_EUR", "sum"), KNOWN_DATE_MAX=("KNOWN_DATE", "max"),
    )
    out["ORIGIN"], out["CYCLE_MONTH"] = pd.Timestamp(cutoff), str(month)
    return out[CYCLE_ROW_COLUMNS]


def build_snapshot_panel_and_billing(
    open_snapshots: pd.DataFrame,
    invoices: pd.DataFrame,
    invoice_order_links: pd.DataFrame,
    events: pd.DataFrame,
    cutoff_map: Dict[pd.Period, pd.Timestamp],
    *,
    horizons: Sequence[int],
    min_payer_eur: float,
    as_of_lag_days: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the layer B panel, payer shares, open items and cycle billing of every cut-off.

    Args:
        open_snapshots: ``ARCF_DP_OPEN_ORDER_SNAPSHOT`` rows.
        invoices: ``ARCF_DP_INVOICE`` rows.
        invoice_order_links: ``ARCF_DP_INVOICE_ORDER_LINK`` rows.
        events: payment events.
        cutoff_map: cut-off per cycle, the current one last.
        horizons: months ahead.
        min_payer_eur: open EUR a payer needs to have its own line.
        as_of_lag_days: days after month end in which an entry still counts for that month.

    Returns:
        (panel, payer shares, open items, cycle billing).

    Raises:
        RuntimeError: no snapshot of the current cut-off day, or fewer than 3 past snapshots because
            some are missing.
    """
    snaps = open_snapshots.copy()
    if not snaps.empty:
        snaps["ORIGIN"] = pd.to_datetime(snaps["ORIGIN"]).dt.normalize()
        for col in ("VBELN", "POSNR", "PAYER", "STATUS"):
            snaps[col] = snaps[col].astype(str).str.strip()
        snaps["WAERK"] = snaps["WAERK"].astype(str).str.strip().str.upper()
        for col in ("AUART", "VKORG", "ZTERM"):
            snaps[col] = snaps[col].fillna("").astype(str).str.strip()
    cuts = [(m, pd.Timestamp(ts).normalize()) for m, ts in sorted(cutoff_map.items())]
    require_snapshots(cuts, set(snaps["ORIGIN"]) if not snaps.empty else set())

    rows = invoice_order_rows(invoices, invoice_order_links, events, as_of_lag_days)
    wanted = {int(k) for k in horizons}
    panel, weights, items, billing = [], [], [], []
    for month, ts in cuts:
        oi = snaps[snaps["ORIGIN"] == ts]
        if oi.empty:
            continue
        lines, payer_weights = pool_order_lines(oi, min_payer_eur=min_payer_eur)
        line_of_item = oi[["VBELN", "POSNR", "PAYER", "WAERK", "STATUS"]].merge(
            payer_weights[["PAYER", "WAERK", "STATUS", "LINE"]], on=["PAYER", "WAERK", "STATUS"], how="left"
        ).drop_duplicates(["VBELN", "POSNR"])[["VBELN", "POSNR", "LINE", "WAERK", "STATUS"]]
        fut = future_billing_by_horizon(rows, ts)
        fut = fut[fut["HORIZON_K"].isin(wanted)]
        panel.append(panel_of_cut(lines, realized_billing(fut, line_of_item), month, horizons))
        weights.append(payer_weights)
        items.append(oi)
        billing.append(cycle_billing_of_cut(fut, line_of_item, ts, month))
    billing_rows = [b for b in billing if not b.empty] or billing[:1]
    return tuple(pd.concat(parts, ignore_index=True) for parts in (panel, weights, items, billing_rows))


def require_snapshots(cuts: Sequence[Tuple[pd.Period, pd.Timestamp]], available: set) -> None:
    """Stop when the order snapshots needed by the cycle are not there.

    Args:
        cuts: (cycle month, cut-off day), the current one last.
        available: days that have a snapshot.

    Raises:
        RuntimeError: see ``build_snapshot_panel_and_billing``.
    """
    month, current = cuts[-1]
    if current not in available:
        raise RuntimeError(f"No open-order snapshot of the cut-off day {current.date()} of cycle {month}.")
    missing = [f"{m} ({ts.date()})" for m, ts in cuts[:-1] if ts not in available]
    if not missing:
        return
    logger.warning("Past cut-offs without an open-order snapshot are skipped: %s", ", ".join(missing))
    if len(cuts) - 1 - len(missing) < MIN_PAST_SNAPSHOTS:
        raise RuntimeError(
            f"Only {len(cuts) - 1 - len(missing)} past cut-offs have an open-order snapshot; at least "
            f"{MIN_PAST_SNAPSHOTS} are needed. Missing: {', '.join(missing)}"
        )
