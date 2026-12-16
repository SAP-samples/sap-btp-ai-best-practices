"""Cap bank-dated cash at bank statement line totals and split excess into ``CLEARING_REST`` / ``NONCASH``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bank_link import item_bank_line
from .controls import BANK_SOURCES, _clusters
from .payments import nonbank_payments_by_clearing

REST_CASH = "CLEARING_REST"
REST_NONCASH = "CLEARING_REST_NONCASH"
NONCASH_EVENT = "NONCASH"
REST_TOLERANCE = 0.01


def _pay_doc_of_item(links: pd.DataFrame) -> pd.DataFrame:
    cols = ["PAY_AUGBL", "PAY_AUGGJ", "PAY_AUGDT"]
    if not set(cols) <= set(links.columns):
        lk = links.assign(PAY_AUGBL=links["AUGBL"], PAY_AUGGJ=links["AUGGJ"], PAY_AUGDT=links["AUGDT"])
    else:
        lk = links
    return item_bank_line(lk)[cols]


def split_untraced_cash(
    events: pd.DataFrame,
    links: pd.DataFrame,
    invoices: pd.DataFrame,
    items: pd.DataFrame | None = None,
    headers: pd.DataFrame | None = None,
    auto_clearing_users: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, dict]:
    """Scale bank-dated cash to bank line totals and classify excess as cash rest or ``NONCASH``."""
    empty = dict(
        CLUSTERS_SCALED=0,
        EVENTS_SCALED=0,
        MOVED_DC=0.0,
        MOVED_LC=0.0,
        REST_CASH_LC=0.0,
        REST_NONCASH_LC=0.0,
    )
    out = events.reset_index(drop=True)
    if out.empty or links.empty or invoices.empty:
        return out, empty

    is_bank = out["EVENT_TYPE"].isin(["FULL", "PARTIAL"]) & out["LABEL_SOURCE"].isin(BANK_SOURCES)
    ev = out[is_bank].assign(EVENT_ID=lambda d: d.index)
    if ev.empty:
        return out, empty

    lk = links.assign(LINE_ID=links["KUKEY"].astype(str) + "|" + links["ESNUM"].astype(str))
    pairs = ev[["EVENT_ID", "ITEM_KEY"]].merge(lk[["ITEM_KEY", "LINE_ID"]], on="ITEM_KEY").drop_duplicates(
        ["EVENT_ID", "LINE_ID"]
    )
    if pairs.empty:
        return out, empty

    cluster = _clusters(pairs)
    pairs["CLUSTER"] = pairs["EVENT_ID"].map(cluster)
    by_item = invoices.drop_duplicates("ITEM_KEY").set_index("ITEM_KEY")
    ev = ev[ev["EVENT_ID"].isin(cluster.index)].assign(
        CLUSTER=lambda d: d["EVENT_ID"].map(cluster),
        WAERS=lambda d: d["ROOT_INVOICE_KEY"].map(by_item["WAERS"]),
    )
    lines = lk.drop_duplicates("LINE_ID").set_index("LINE_ID")[["KWBTR", "KWAER"]]
    ln = pairs.drop_duplicates("LINE_ID")[["LINE_ID", "CLUSTER"]].join(lines, on="LINE_ID")
    booked = ev.groupby("CLUSTER").agg(
        BOOKED=("PAID_AMOUNT_DC", "sum"),
        INV_CCY=("WAERS", lambda s: frozenset(s.dropna())),
    )
    bank = ln.groupby("CLUSTER").agg(
        BANK=("KWBTR", "sum"),
        LINE_CCY=("KWAER", lambda s: frozenset(s.dropna())),
    )
    cl = booked.join(bank)
    comparable = [len(a) == 1 and a == b for a, b in zip(cl["INV_CCY"], cl["LINE_CCY"])]
    over = cl[pd.Series(comparable, index=cl.index) & (cl["BOOKED"] > cl["BANK"]) & (cl["BOOKED"] > 0)]
    if over.empty:
        return out, empty

    factor = (over["BANK"].clip(lower=0) / over["BOOKED"]).rename("FACTOR")
    hit = ev[ev["CLUSTER"].isin(factor.index)].join(factor, on="CLUSTER")
    rest = hit.copy()
    rest["PAID_AMOUNT_DC"] = hit["PAID_AMOUNT_DC"] * (1 - hit["FACTOR"])
    rest["PAID_AMOUNT_LC"] = hit["PAID_AMOUNT_LC"] * (1 - hit["FACTOR"])
    out.loc[hit.index, "PAID_AMOUNT_DC"] = hit["PAID_AMOUNT_DC"] * hit["FACTOR"]
    out.loc[hit.index, "PAID_AMOUNT_LC"] = hit["PAID_AMOUNT_LC"] * hit["FACTOR"]
    rest = rest[rest["PAID_AMOUNT_DC"] > REST_TOLERANCE]
    if rest.empty:
        return out, empty

    pay = _pay_doc_of_item(links)
    rest = rest.join(pay, on="ITEM_KEY")
    doc = ["BUKRS_", "PAY_AUGBL", "PAY_AUGGJ"]
    rest["BUKRS_"] = rest["ITEM_KEY"].map(by_item["BUKRS"])
    evidence = (
        nonbank_payments_by_clearing(items)
        if items is not None and "IS_PAYMENT" in items
        else pd.DataFrame(columns=["PAYMENT_LC", "PAYMENT_BUDAT"])
    )
    if len(evidence):
        evidence.index = evidence.index.set_names(doc)
        rest = rest.join(evidence, on=doc)
    else:
        rest = rest.assign(PAYMENT_LC=np.nan, PAYMENT_BUDAT=pd.NaT)

    rest_total = rest.groupby(doc, dropna=False)["PAID_AMOUNT_LC"].transform("sum")
    share = (rest["PAYMENT_LC"].fillna(0).clip(lower=0) / rest_total.where(rest_total > 0)).clip(upper=1).fillna(0)
    user = (
        headers.drop_duplicates(["BUKRS", "BELNR", "GJAHR"]).set_index(["BUKRS", "BELNR", "GJAHR"])["USNAM"]
        if headers is not None and "USNAM" in headers and not headers.empty
        else pd.Series(dtype="object")
    )
    keys = list(zip(rest["BUKRS_"], rest["PAY_AUGBL"], rest["PAY_AUGGJ"]))
    is_auto = pd.Series([user.get(k) in set(auto_clearing_users) for k in keys], index=rest.index, dtype=bool)
    entry = pd.to_datetime(rest["ROOT_INVOICE_KEY"].map(by_item["CPUDT"]))
    clearing_date = pd.to_datetime(rest["PAY_AUGDT"])

    cash = rest.copy()
    cash["PAID_AMOUNT_DC"] = rest["PAID_AMOUNT_DC"] * share
    cash["PAID_AMOUNT_LC"] = rest["PAID_AMOUNT_LC"] * share
    cash["EVENT_TYPE"], cash["LABEL_SOURCE"] = "PARTIAL", REST_CASH
    cash["EVENT_DATE"] = clearing_date.where(is_auto, pd.to_datetime(rest["PAYMENT_BUDAT"]))

    non = rest.copy()
    non["PAID_AMOUNT_DC"] = rest["PAID_AMOUNT_DC"] * (1 - share)
    non["PAID_AMOUNT_LC"] = rest["PAID_AMOUNT_LC"] * (1 - share)
    non["EVENT_TYPE"], non["LABEL_SOURCE"] = NONCASH_EVENT, REST_NONCASH
    non["EVENT_DATE"] = clearing_date

    new = []
    for part in (cash, non):
        part["EVENT_DATE"] = part["EVENT_DATE"].fillna(pd.to_datetime(rest["EVENT_DATE"]))
        part["EVENT_DATE"] = part["EVENT_DATE"].where(part["EVENT_DATE"] >= entry, entry)
        new.append(part[part["PAID_AMOUNT_DC"] > REST_TOLERANCE][out.columns])

    summary = dict(
        CLUSTERS_SCALED=int(len(factor)),
        EVENTS_SCALED=int(len(hit)),
        MOVED_DC=float(rest["PAID_AMOUNT_DC"].sum()),
        MOVED_LC=float(rest["PAID_AMOUNT_LC"].sum()),
        REST_CASH_LC=float(new[0]["PAID_AMOUNT_LC"].sum()),
        REST_NONCASH_LC=float(new[1]["PAID_AMOUNT_LC"].sum()),
    )
    return pd.concat([out] + new, ignore_index=True), summary
