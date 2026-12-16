"""Convert raw SAP text values into typed pandas columns."""

from __future__ import annotations

import pandas as pd


def to_date(values: pd.Series) -> pd.Series:
    """Parse SAP ``YYYYMMDD`` (or ISO ``YYYY-MM-DD``) dates; ``00000000``/empty -> ``NaT``."""
    s = values.astype("string").str.strip()
    s = s.where(~s.isin(["00000000", "", "None", "nan", "NaT"]), None)
    dt = pd.to_datetime(s, format="%Y%m%d", errors="coerce")
    rem = s.notna() & dt.isna()
    if rem.any():
        dt.loc[rem] = pd.to_datetime(s.loc[rem], errors="coerce")
    return dt


def to_number(values: pd.Series) -> pd.Series:
    """Parse SAP amounts and day counts (e.g. ``12601.68``, ``0E-18``, ``030``)."""
    return pd.to_numeric(values, errors="coerce")


def to_int(values: pd.Series) -> pd.Series:
    """Parse SAP integer fields (day counts such as ``ZBD1T``); missing -> 0."""
    return to_number(values).fillna(0).astype("int64")


def signed_amount(amount: pd.Series, debit_credit: pd.Series) -> pd.Series:
    """Apply SAP debit/credit indicator ``SHKZG`` (``S`` positive, ``H`` negative)."""
    return amount.where(debit_credit != "H", -amount)
