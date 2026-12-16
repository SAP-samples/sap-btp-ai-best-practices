"""Derive canonical payment events per root invoice (``FULL``, ``PARTIAL``, ``CENSOR``, ``REVERSED``)."""

from __future__ import annotations

import pandas as pd

from .bank_link import CHAIN_PENDING, item_bank_line, missing_header_known_date
from .payments import cash_clearing_docs
from .single_item_events import EVENT_COLUMNS, EventLookups, single_item_events, single_item_mask

PAYMENT_EXCLUDED_BLART = ["RV", "DG", "RX"]


def strongest_link_path(paths: pd.Series) -> str:
    """Select strongest link path: ``DIRECT`` > ``INDIRECT`` > ``CHAIN``."""
    for p in ("DIRECT", "INDIRECT"):
        if (paths == p).any():
            return p
    return "CHAIN"


def _payment_dates(items: pd.DataFrame) -> pd.Series:
    is_pay = (
        items["IS_PAYMENT"]
        if "IS_PAYMENT" in items
        else ((items["SHKZG"] == "H") & ~items["BLART"].isin(PAYMENT_EXCLUDED_BLART))
    )
    p = items[is_pay & items["AUGBL"].notna() & (items["BELNR"] != items["AUGBL"])]
    if p.empty:
        return pd.Series(dtype="datetime64[ns]")
    return p.groupby(["BUKRS", "AUGBL", "AUGGJ"])["BUDAT"].min()


def _link_dates_by_item(links: pd.DataFrame, headers: pd.DataFrame | None = None) -> pd.DataFrame:
    cols = ["VALUT", "LINK_KNOWN_DATE", "LINK_PATH"]
    if links.empty:
        return pd.DataFrame(columns=cols, index=pd.Index([], name="ITEM_KEY"))
    lk = links.copy()
    known = pd.to_datetime(lk["LINK_KNOWN_DATE"])
    for col in ("PAY_AUGDT", "AUGDT"):
        if col in lk:
            fb = pd.to_datetime(lk[col])
            known = known.fillna(missing_header_known_date(fb, headers) if headers is not None else fb)
    lk["LINK_KNOWN_DATE"] = known
    agg = lk.groupby("ITEM_KEY").agg(
        LINK_KNOWN_DATE=("LINK_KNOWN_DATE", "max"),
        LINK_PATH=("LINK_PATH", strongest_link_path),
    )
    agg["VALUT"] = item_bank_line(lk)["VALUT"]
    return agg[cols]


def _chain_events(invoices: pd.DataFrame, look: EventLookups, progress: bool) -> tuple[pd.DataFrame, list[float]]:
    """Events of invoices with residual items, followed item by item.

    Args:
        invoices: invoice items of these invoices, with their position in ``_POS``.
        look: tables that the rules read.
        progress: show a progress bar.

    Returns:
        (rows with ``EVENT_COLUMNS`` and ``_POS``, clipped amounts of the full payments).
    """
    headers, status, link_by_item = look.headers, look.status, look.link_by_item
    cash_docs = None if look.cash_docs is None else set(look.cash_docs)

    def auto_payment(doc: tuple) -> bool:
        return look.clr_user.get(doc) in look.auto_users and (cash_docs is None or doc in cash_docs)

    events, clipped = [], []
    grouped = invoices.groupby("ROOT_INVOICE_KEY", sort=False)
    if progress and len(invoices) > 5_000:
        from tqdm import tqdm

        grouped = tqdm(grouped, total=invoices["ROOT_INVOICE_KEY"].nunique(), desc="Payment events (residual chains)", unit="inv")
    for root_key, chain in grouped:
        chain = (
            chain.assign(_NOT_ROOT=(chain["ITEM_ROLE"] != "ROOT").astype(int))
            .sort_values(["CPUDT", "_NOT_ROOT", "ITEM_KEY"], kind="mergesort")
            .drop(columns="_NOT_ROOT")
        )
        root = chain[chain["ITEM_ROLE"] == "ROOT"]
        if root.empty:
            continue
        root = root.iloc[0]
        pos0 = root["_POS"]
        if root["IS_REVERSED"]:
            events.append(
                dict(
                    _POS=pos0,
                    ROOT_INVOICE_KEY=root_key,
                    ITEM_KEY=root["ITEM_KEY"],
                    EVENT_TYPE="REVERSED",
                    EVENT_DATE=root["REVERSAL_BUDAT"],
                    KNOWN_DATE=root["REVERSAL_CPUDT"],
                    PAID_AMOUNT_DC=0.0,
                    PAID_AMOUNT_LC=0.0,
                    LABEL_SOURCE="REVERSAL",
                    AUGBL=root["STBLG"],
                    AUGGJ=root["GJAHR"],
                )
            )
            continue

        net_dc = max(0.0, float(root["WRBTR"]) - float(look.credit_dc.get(root_key, 0.0)))
        net_lc = max(0.0, float(root["DMBTR"]) - float(look.credit_lc.get(root_key, 0.0)))
        paid_dc = paid_lc = 0.0
        rows = list(chain.itertuples(index=False))
        for pos, item in enumerate(rows):
            if item.ITEM_STATUS != "CLEARED":
                break
            is_last = pos == len(rows) - 1
            known = look.clr_cpudt.get((item.BUKRS, item.AUGBL, item.AUGGJ))
            if known is None or pd.isna(known):
                known = missing_header_known_date(item.AUGDT, headers)
            base = dict(_POS=pos0, ROOT_INVOICE_KEY=root_key, ITEM_KEY=item.ITEM_KEY, AUGBL=item.AUGBL, AUGGJ=item.AUGGJ)
            if item.ITEM_KEY in link_by_item.index:
                lk = link_by_item.loc[item.ITEM_KEY]
                if is_last:
                    dc, lc = max(0.0, net_dc - paid_dc), max(0.0, net_lc - paid_lc)
                    clipped.append(min(0.0, net_lc - paid_lc))
                    etype = "FULL"
                else:
                    nxt = rows[pos + 1]
                    dc = max(0.0, float(item.WRBTR) - float(nxt.WRBTR))
                    lc = max(0.0, float(item.DMBTR) - float(nxt.DMBTR))
                    etype = "PARTIAL"
                paid_dc, paid_lc = paid_dc + dc, paid_lc + lc
                events.append(
                    dict(
                        base,
                        EVENT_TYPE=etype,
                        EVENT_DATE=lk["VALUT"],
                        KNOWN_DATE=lk["LINK_KNOWN_DATE"],
                        PAID_AMOUNT_DC=dc,
                        PAID_AMOUNT_LC=lc,
                        LABEL_SOURCE=lk["LINK_PATH"],
                    )
                )
            elif is_last:
                st = status.loc[item.ITEM_KEY] if item.ITEM_KEY in status.index else None
                if st is not None and st["STATUS"] == CHAIN_PENDING:
                    break
                if st is not None:
                    end_doc = (item.BUKRS, st["END_AUGBL"], st["END_AUGGJ"])
                    end_date, end_known, source = st["END_AUGDT"], st["END_KNOWN_DATE"], "CHAIN_CLEARING"
                    if pd.isna(end_known):
                        end_known = missing_header_known_date(end_date, headers)
                    censor_date = end_date
                else:
                    end_doc = (item.BUKRS, item.AUGBL, item.AUGGJ)
                    end_date, end_known, source = item.AUGDT, known, "CLEARING"
                    pay = look.pay_dates.get(end_doc)
                    valid_dates = [d for d in (item.AUGDT, pay) if pd.notna(d)]
                    censor_date = min(valid_dates) if valid_dates else pd.NaT
                own_doc = (item.BUKRS, item.AUGBL, item.AUGGJ)
                if look.auto_users and st is None and auto_payment(own_doc):
                    auto_date, auto_known = item.AUGDT, known
                elif look.auto_users and st is not None and auto_payment(end_doc):
                    auto_date, auto_known = end_date, end_known
                else:
                    auto_date = None
                if auto_date is not None:
                    dc, lc = max(0.0, net_dc - paid_dc), max(0.0, net_lc - paid_lc)
                    clipped.append(min(0.0, net_lc - paid_lc))
                    events.append(
                        dict(
                            base,
                            EVENT_TYPE="FULL",
                            EVENT_DATE=auto_date,
                            KNOWN_DATE=auto_known,
                            PAID_AMOUNT_DC=dc,
                            PAID_AMOUNT_LC=lc,
                            LABEL_SOURCE="AUTO_CLEARING",
                        )
                    )
                else:
                    events.append(
                        dict(
                            base,
                            EVENT_TYPE="CENSOR",
                            EVENT_DATE=censor_date,
                            KNOWN_DATE=end_known,
                            PAID_AMOUNT_DC=None,
                            PAID_AMOUNT_LC=None,
                            LABEL_SOURCE=source,
                        )
                    )
    return pd.DataFrame(events, columns=[*EVENT_COLUMNS, "_POS"]), clipped


def build_payment_events(
    invoices: pd.DataFrame,
    links: pd.DataFrame,
    credits: pd.DataFrame,
    items: pd.DataFrame,
    headers: pd.DataFrame,
    chain_status: pd.DataFrame | None = None,
    auto_clearing_users: tuple[str, ...] = (),
    progress: bool = False,
) -> pd.DataFrame:
    """Derive payment/censor/reversal events for every root invoice.

    Invoices with one item are computed as tables; the ones with residual items are followed item by item.

    Args:
        invoices: invoice items of every root invoice.
        links: bank links of the cleared items.
        credits: credits per root invoice.
        items: all customer items.
        headers: document headers.
        chain_status: end of the clearing chain per item.
        auto_clearing_users: users of the automatic cash-application runs.
        progress: show a progress bar.

    Returns:
        One row per event, in the order of the invoices; the clipped full payments are in ``attrs``.
    """
    if invoices.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    hdr = headers.drop_duplicates(["BUKRS", "BELNR", "GJAHR"])
    by_doc = hdr.set_index(["BUKRS", "BELNR", "GJAHR"]) if not hdr.empty else None
    empty = pd.DataFrame(columns=["STATUS", "END_AUGBL", "END_AUGGJ", "END_AUGDT", "END_KNOWN_DATE"])
    look = EventLookups(
        credit_dc=credits.groupby("ROOT_INVOICE_KEY")["CREDIT_AMOUNT_DC"].sum() if not credits.empty else pd.Series(dtype=float),
        credit_lc=credits.groupby("ROOT_INVOICE_KEY")["CREDIT_AMOUNT_LC"].sum() if not credits.empty else pd.Series(dtype=float),
        link_by_item=_link_dates_by_item(links, headers),
        clr_cpudt=by_doc["CPUDT"] if by_doc is not None else pd.Series(dtype="datetime64[ns]"),
        clr_user=by_doc["USNAM"] if by_doc is not None and "USNAM" in hdr else pd.Series(dtype="object"),
        pay_dates=_payment_dates(items),
        status=chain_status if chain_status is not None else empty,
        headers=headers,
        auto_users=frozenset(auto_clearing_users),
        cash_docs=cash_clearing_docs(items) if auto_clearing_users and "IS_PAYMENT" in items else None,
    )
    work = invoices.reset_index(drop=True)
    work["_POS"] = range(len(work))
    work["_POS"] = work.groupby("ROOT_INVOICE_KEY", sort=False)["_POS"].transform("min")
    single = single_item_mask(work)
    simple = single_item_events(work[single], look)
    chained, clipped = _chain_events(work[~single], look, progress)
    parts = [p for p in (simple, chained) if not p.empty]
    if not parts:
        out = pd.DataFrame(columns=EVENT_COLUMNS)
        out.attrs.update(FULL_CLIPPED_N=0, FULL_CLIPPED_LC=0.0)
        return out
    for p in parts:
        for c in ("EVENT_DATE", "KNOWN_DATE"):
            p[c] = pd.to_datetime(p[c])
    out = pd.concat(parts, ignore_index=True).sort_values("_POS", kind="mergesort", ignore_index=True)[EVENT_COLUMNS]
    entry = invoices.set_index("ITEM_KEY")["CPUDT"]
    root_entry = out["ROOT_INVOICE_KEY"].map(entry)
    out["EVENT_DATE"] = out["EVENT_DATE"].where(out["EVENT_DATE"] >= root_entry, root_entry)
    dated = out["EVENT_TYPE"].isin(["FULL", "PARTIAL", "CENSOR"])
    out.loc[dated, "KNOWN_DATE"] = out.loc[dated, ["KNOWN_DATE", "EVENT_DATE"]].max(axis=1)
    neg = [c for c in clipped if c < 0]
    out.attrs.update(FULL_CLIPPED_N=len(neg), FULL_CLIPPED_LC=float(-sum(neg)))
    return out
