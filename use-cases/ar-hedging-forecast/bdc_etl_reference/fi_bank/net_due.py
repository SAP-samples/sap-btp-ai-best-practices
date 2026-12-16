"""Net due date of a customer FI item (``ZFBDT`` + ``ZBD3T``/``ZBD2T``/``ZBD1T``)."""

from __future__ import annotations

import pandas as pd

from .type_conversion import to_int


def net_due_from_item(
    zfbdt: pd.Series,
    zbd1t: pd.Series,
    zbd2t: pd.Series,
    zbd3t: pd.Series,
) -> pd.Series:
    """Net due date from SAP FI item fields (primary rule matching FBL5N)."""
    d1 = to_int(zbd1t.astype("string"))
    d2 = to_int(zbd2t.astype("string"))
    d3 = to_int(zbd3t.astype("string"))
    days = d3.where(d3 > 0, d2.where(d2 > 0, d1))
    return zfbdt + pd.to_timedelta(days, unit="D")


def _month_day(dates: pd.Series, day: pd.Series) -> pd.Series:
    """Move each date to ``day`` of its month (capped at month-end)."""
    dates = pd.to_datetime(dates)
    month_start = dates.dt.to_period("M").dt.to_timestamp()
    last = month_start + pd.offsets.MonthEnd(0)
    target = month_start + pd.to_timedelta(day - 1, unit="D")
    return target.where(target <= last, last)


def _add_months(dates: pd.Series, months: pd.Series) -> pd.Series:
    """Add calendar months to each date, clamping day to target month-end."""
    valid = dates.notna()
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    if not valid.any():
        return out
    d = dates[valid]
    total = d.dt.year * 12 + (d.dt.month - 1) + months[valid].astype("int64")
    year, month = total // 12, total % 12 + 1
    first = pd.to_datetime(pd.DataFrame({"year": year, "month": month, "day": 1}))
    last_day = (first + pd.offsets.MonthEnd(0)).dt.day
    day = d.dt.day.where(d.dt.day <= last_day, last_day)
    out[valid] = first + pd.to_timedelta(day - 1, unit="D")
    return out


def net_due_from_terms(items: pd.DataFrame, terms: pd.DataFrame) -> pd.Series:
    """Recompute net due date from ``T052`` (cross-check only)."""
    t = terms.drop_duplicates("ZTERM").set_index("ZTERM")
    merged = items[["ZTERM", "BLDAT", "BUDAT"]].join(t, on="ZTERM")
    base = merged["BUDAT"].where(merged["ZDART"] == "B", merged["BLDAT"])
    fixed_day = to_int(merged["ZFAEL"].astype("string"))
    extra_months = to_int(merged["ZMONA"].astype("string"))
    has_fixed = fixed_day > 0
    shifted = base.where(~has_fixed, _month_day(base, fixed_day.clip(lower=1)))
    shifted = _add_months(shifted, extra_months)
    days = to_int(merged["ZTAG1"].astype("string"))
    stg = to_int(merged["ZSTG1"].astype("string"))
    smn = to_int(merged["ZSMN1"].astype("string"))
    by_days = shifted + pd.to_timedelta(days, unit="D")
    month_shift = _add_months(shifted, smn)
    by_fixed = _month_day(month_shift, stg.clip(lower=1))
    result = by_days.where(stg == 0, by_fixed)
    return result.where(merged["ZDART"].notna())
