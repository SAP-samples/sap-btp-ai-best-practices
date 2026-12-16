"""Rules shared by the layers: when an invoice is already in the books at a cut-off, and its month.

One definition for layers A, B, C and model F, so that no invoice is counted twice or in no layer.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from .labels import SMALL_CUSTOMER_LINE


def assign_cohort_month(posting_date: pd.Series, entry_date: pd.Series, lag_days: int) -> pd.Series:
    """Month in which an invoice enters the books.

    An invoice enters the close of month m when it is posted by the end of m and entered by
    ``lag_days`` days later, so its month is the later of the posting month and the month of
    ``entry_date - lag_days``.

    Args:
        posting_date: posting dates.
        entry_date: SAP entry dates.
        lag_days: days after month end in which an entry still counts for that month.

    Returns:
        Monthly periods aligned with ``posting_date``.
    """
    posted = pd.to_datetime(posting_date).dt.to_period("M")
    entered = (pd.to_datetime(entry_date) - pd.Timedelta(days=int(lag_days))).dt.to_period("M")
    return posted.where(posted >= entered, entered)


def layer_a_mask(posting_date: pd.Series, entry_date: pd.Series, cutoff: pd.Timestamp, lag_days: int = 0) -> pd.Series:
    """Invoices already in layer A at a cut-off: posted by it and entered by ``lag_days`` days later.

    Args:
        posting_date: posting dates.
        entry_date: SAP entry dates.
        cutoff: cut-off date.
        lag_days: observation lag (0 at the cut-off before month end).

    Returns:
        Boolean series aligned with ``posting_date``.
    """
    ts = pd.Timestamp(cutoff)
    return (pd.to_datetime(posting_date) <= ts) & (
        pd.to_datetime(entry_date) <= ts + pd.Timedelta(days=int(lag_days))
    )


def reversal_known_dates(events: Optional[pd.DataFrame]) -> pd.Series:
    """Entry date of the reversal of each reversed invoice.

    Args:
        events: payment events, or None.

    Returns:
        Series ROOT_INVOICE_KEY (text) -> first KNOWN_DATE of its REVERSED event.
    """
    if events is None or events.empty or "EVENT_TYPE" not in events.columns:
        return pd.Series(dtype="datetime64[ns]", name="REVERSAL_KNOWN_DATE")
    rev = events[events["EVENT_TYPE"].astype(str).str.strip().str.upper() == "REVERSED"]
    out = pd.to_datetime(rev["KNOWN_DATE"]).groupby(rev["ROOT_INVOICE_KEY"].astype(str)).min()
    out.name = "REVERSAL_KNOWN_DATE"
    return out


def reversal_dates_of(invoice_keys: pd.Series, events: Optional[pd.DataFrame]) -> pd.Series:
    """Date on which the reversal of each invoice became known.

    Args:
        invoice_keys: ROOT_INVOICE_KEY of each row.
        events: payment events, or None.

    Returns:
        Dates aligned with ``invoice_keys``, missing for invoices without a reversal.
    """
    known = reversal_known_dates(events).to_dict()
    return pd.to_datetime(invoice_keys.astype(str).map(known))


def original_invoices(roots: pd.DataFrame) -> pd.DataFrame:
    """Original invoices inside the model period (no residual items, no items before the extract).

    Args:
        roots: ``ARCF_DP_INVOICE`` rows.

    Returns:
        Filtered rows (not a copy).
    """
    out = roots
    if "ITEM_ROLE" in out.columns:
        out = out[out["ITEM_ROLE"].astype(str).str.upper() == "ROOT"]
    if "IN_WINDOW" in out.columns:
        out = out[out["IN_WINDOW"].astype(bool)]
    return out


def pool_small_payers(
    frame: pd.DataFrame, min_payer_eur: float, payer_col: str = "PAYER", month_col: str = "ORIGIN", eur_col: str = "OPEN_EUR"
) -> pd.Series:
    """Line of each row: the payer, or ``SMALL_CUSTOMER_LINE`` when the payer's month total is below the threshold.

    Args:
        frame: rows with payer, month and EUR amount.
        min_payer_eur: monthly threshold in EUR, over all currencies.
        payer_col: payer column.
        month_col: month (or cut-off) column.
        eur_col: EUR amount column.

    Returns:
        Line per row, aligned with ``frame``. A payer already pooled stays pooled.
    """
    if frame.empty:
        return pd.Series(dtype="object")
    payer = frame[payer_col].astype(str)
    total = frame.groupby([month_col, payer_col], sort=False)[eur_col].transform("sum")
    return payer.where((payer != SMALL_CUSTOMER_LINE) & (total >= float(min_payer_eur)), SMALL_CUSTOMER_LINE).astype(object)
