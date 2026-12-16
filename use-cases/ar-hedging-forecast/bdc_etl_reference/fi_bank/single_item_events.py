"""Payment events of invoices that have one item, computed as tables.

Only invoices with residual items need to be followed item by item (``outcomes.py``); they are less than 1 % of
the invoices. The rest follow these rules, the first that applies:

1. reversed                                    -> ``REVERSED``
2. open                                        -> no event
3. cleared, with a bank statement line         -> ``FULL`` on the value date
4. cleared into a chain that is still open     -> no event
5. cleared by an automatic cash-application run -> ``FULL`` on the clearing date
6. anything else                               -> ``CENSOR``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .bank_link import CHAIN_PENDING, missing_header_known_date

EVENT_COLUMNS = [
    "ROOT_INVOICE_KEY", "ITEM_KEY", "EVENT_TYPE", "EVENT_DATE", "KNOWN_DATE", "PAID_AMOUNT_DC", "PAID_AMOUNT_LC", "LABEL_SOURCE", "AUGBL", "AUGGJ",
]


@dataclass(frozen=True)
class EventLookups:
    """Tables that the event rules read.

    Attributes:
        credit_dc, credit_lc: credits per root invoice.
        link_by_item: value date, known date and link path per item.
        clr_cpudt, clr_user: entry date and user per document (company, document, year).
        pay_dates: first payment posting date per clearing document.
        status: end of the clearing chain per item.
        headers: document headers.
        auto_users: users of the automatic cash-application runs.
        cash_docs: clearing documents that brought cash; None when it is not known.
    """

    credit_dc: pd.Series
    credit_lc: pd.Series
    link_by_item: pd.DataFrame
    clr_cpudt: pd.Series
    clr_user: pd.Series
    pay_dates: pd.Series
    status: pd.DataFrame
    headers: pd.DataFrame
    auto_users: frozenset
    cash_docs: Optional[pd.MultiIndex]

    def is_auto(self, docs: pd.MultiIndex) -> np.ndarray:
        """Whether each clearing document is a cash application by an automatic user."""
        by_user = _look_up(self.clr_user, docs).isin(self.auto_users).to_numpy()
        return by_user if self.cash_docs is None else by_user & docs.isin(self.cash_docs)


def _look_up(values: pd.Series, docs: pd.MultiIndex) -> pd.Series:
    """Values of document keys, missing where the document is not in the table."""
    if values.empty:
        return pd.Series(np.nan, index=range(len(docs)), dtype=object)
    return values.reindex(docs).reset_index(drop=True)


def _dates(values: pd.Series) -> pd.Series:
    """Dates with a plain position index."""
    return pd.to_datetime(values.reset_index(drop=True))


def single_item_mask(invoices: pd.DataFrame) -> pd.Series:
    """Rows of root invoices that have one item.

    Args:
        invoices: invoice items with ROOT_INVOICE_KEY.

    Returns:
        Boolean mask.
    """
    return invoices.groupby("ROOT_INVOICE_KEY", sort=False)["ITEM_KEY"].transform("size").eq(1)


def single_item_events(rows: pd.DataFrame, look: EventLookups) -> pd.DataFrame:
    """Events of invoices with one item.

    Args:
        rows: one row per invoice, with its position in ``_POS``.
        look: tables that the rules read.

    Returns:
        Rows with ``EVENT_COLUMNS`` and ``_POS``.
    """
    r = rows[rows["ITEM_ROLE"] == "ROOT"].reset_index(drop=True)
    reversed_ = r["IS_REVERSED"].astype(bool).to_numpy()
    cleared = ~reversed_ & (r["ITEM_STATUS"] == "CLEARED").to_numpy()
    linked = cleared & r["ITEM_KEY"].isin(look.link_by_item.index).to_numpy()
    in_chain = cleared & ~linked & r["ITEM_KEY"].isin(look.status.index).to_numpy()
    st = look.status.reindex(r["ITEM_KEY"]).reset_index(drop=True)
    pending = in_chain & (st["STATUS"] == CHAIN_PENDING).to_numpy()
    rest = cleared & ~linked & ~pending

    own_docs = pd.MultiIndex.from_arrays([r["BUKRS"], r["AUGBL"], r["AUGGJ"]])
    end_docs = pd.MultiIndex.from_arrays([r["BUKRS"], st["END_AUGBL"], st["END_AUGGJ"]])
    clearing = _dates(r["AUGDT"])
    own_known = _dates(_look_up(look.clr_cpudt, own_docs))
    own_known = own_known.where(own_known.notna(), missing_header_known_date(clearing, look.headers))
    end_date = _dates(st["END_AUGDT"]).where(in_chain, clearing)
    chain_known = _dates(st["END_KNOWN_DATE"])
    chain_known = chain_known.where(chain_known.notna(), missing_header_known_date(end_date, look.headers))
    end_known = chain_known.where(in_chain, own_known)
    first_payment = _dates(_look_up(look.pay_dates, own_docs))
    censor_date = end_date.where(in_chain, pd.concat([clearing, first_payment], axis=1).min(axis=1))
    auto = np.zeros(len(r), dtype=bool)
    if look.auto_users:
        auto = rest & np.where(in_chain, look.is_auto(end_docs), look.is_auto(own_docs))

    links = look.link_by_item.reindex(r["ITEM_KEY"]).reset_index(drop=True)
    paid = linked | auto
    net_dc = r["WRBTR"].astype(float) - r["ROOT_INVOICE_KEY"].map(look.credit_dc).astype(float).fillna(0.0)
    net_lc = r["DMBTR"].astype(float) - r["ROOT_INVOICE_KEY"].map(look.credit_lc).astype(float).fillna(0.0)
    conditions = [reversed_, linked, auto]
    out = pd.DataFrame(
        {
            "ROOT_INVOICE_KEY": r["ROOT_INVOICE_KEY"],
            "ITEM_KEY": r["ITEM_KEY"],
            "EVENT_TYPE": np.select(conditions, ["REVERSED", "FULL", "FULL"], "CENSOR"),
            "EVENT_DATE": _dates(r["REVERSAL_BUDAT"])
            .where(reversed_, _dates(links["VALUT"]).where(linked, end_date.where(auto, censor_date))),
            "KNOWN_DATE": _dates(r["REVERSAL_CPUDT"]).where(reversed_, _dates(links["LINK_KNOWN_DATE"]).where(linked, end_known)),
            "PAID_AMOUNT_DC": net_dc.where(net_dc > 0, 0.0).where(paid, np.where(reversed_, 0.0, np.nan)),
            "PAID_AMOUNT_LC": net_lc.where(net_lc > 0, 0.0).where(paid, np.where(reversed_, 0.0, np.nan)),
            "LABEL_SOURCE": links["LINK_PATH"].astype(object).where(
                linked, np.select([reversed_, auto, in_chain], ["REVERSAL", "AUTO_CLEARING", "CHAIN_CLEARING"], "CLEARING")
            ),
            "AUGBL": r["STBLG"].where(reversed_, r["AUGBL"]),
            "AUGGJ": r["GJAHR"].where(reversed_, r["AUGGJ"]),
            "_POS": r["_POS"],
        }
    )
    return out[reversed_ | linked | rest].reset_index(drop=True)
