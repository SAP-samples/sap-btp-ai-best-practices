"""Nominal due date of an invoice from its SAP payment terms (master table ``ARCF_DP_PAYMENT_TERMS``).

Rules of a payment term, in the order they apply:
1. Day limit: a term may have several rows, each valid up to a day of the month (0 = any day).
2. Baseline date: a fixed day of the month (FIXED_DAY) and additional months (ADD_MONTHS).
3. Due date: baseline date plus the net days, or a fixed day of a later month
   (FIXED_DAY_1 after ADD_MONTHS_1 months), which wins when it is set.

Example: an invoice of 20 March whose term says "day 31 of the next month" is due on 30 April, 41 days
later. Reading only the net days gives 0.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

RULE_COLUMNS: List[str] = ["ZTERM", "DAY_LIMIT", "BASE_DAY", "BASE_MONTHS", "NET_DAYS", "DUE_DAY", "DUE_MONTHS"]
MAX_DUE_LAG = 6.0


def _to_int(values: pd.Series) -> pd.Series:
    """Integers from SAP day counts such as ``030``; missing values are 0."""
    return pd.to_numeric(values.astype("string").str.strip(), errors="coerce").fillna(0).astype("int64")


def prepare_payment_terms(terms: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Payment terms with numeric rules, one row per term and day limit.

    Args:
        terms: ``ARCF_DP_PAYMENT_TERMS`` rows with SAP column names (ZTERM, ZTAGG, ZFAEL, ZMONA, ZTAG1..3,
            ZSTG1, ZSMN1), an already prepared table, or None.

    Returns:
        DataFrame ``RULE_COLUMNS`` sorted by term and day limit.
    """
    if terms is None or terms.empty:
        return pd.DataFrame(columns=RULE_COLUMNS)
    if set(RULE_COLUMNS) <= set(terms.columns):
        return terms[RULE_COLUMNS].reset_index(drop=True)
    t = terms.rename(columns=lambda c: str(c).upper())
    number = {c: _to_int(t[c]) if c in t.columns else pd.Series(0, index=t.index, dtype="int64")
              for c in ("ZTAGG", "ZFAEL", "ZMONA", "ZTAG1", "ZTAG2", "ZTAG3", "ZSTG1", "ZSMN1")}
    rules = pd.DataFrame(
        {
            "ZTERM": t["ZTERM"].astype(str).str.strip(),
            "DAY_LIMIT": number["ZTAGG"].where(number["ZTAGG"] > 0, 31),
            "BASE_DAY": number["ZFAEL"],
            "BASE_MONTHS": number["ZMONA"],
            "NET_DAYS": number["ZTAG3"].where(number["ZTAG3"] > 0, number["ZTAG2"].where(number["ZTAG2"] > 0, number["ZTAG1"])),
            "DUE_DAY": number["ZSTG1"],
            "DUE_MONTHS": number["ZSMN1"],
        }
    )
    rules = rules.sort_values(["ZTERM", "DAY_LIMIT"]).drop_duplicates(["ZTERM", "DAY_LIMIT"], keep="first")
    return rules[RULE_COLUMNS].reset_index(drop=True)


def _month_day(dates: pd.Series, day: pd.Series) -> pd.Series:
    """Move each date to a day of its month (capped at the last day)."""
    month_start = pd.to_datetime(dates).dt.to_period("M").dt.to_timestamp()
    last = month_start + pd.offsets.MonthEnd(0)
    target = month_start + pd.to_timedelta(day - 1, unit="D")
    return target.where(target <= last, last)


def _add_months(dates: pd.Series, months: pd.Series) -> pd.Series:
    """Add calendar months, keeping the day when the target month has it."""
    valid = dates.notna()
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    if not valid.any():
        return out
    d = dates[valid]
    total = d.dt.year * 12 + (d.dt.month - 1) + months[valid].astype("int64")
    first = pd.to_datetime(pd.DataFrame({"year": total // 12, "month": total % 12 + 1, "day": 1}))
    last_day = (first + pd.offsets.MonthEnd(0)).dt.day
    day = d.dt.day.where(d.dt.day <= last_day, last_day)
    out[valid] = first + pd.to_timedelta(day - 1, unit="D")
    return out


def net_due_dates(issue_dates: pd.Series, term_codes: pd.Series, rules: pd.DataFrame) -> pd.Series:
    """Nominal net due date of invoices.

    Args:
        issue_dates: invoice dates.
        term_codes: payment term of each invoice.
        rules: ``prepare_payment_terms`` output.

    Returns:
        Due dates aligned with ``issue_dates``; missing when the term is not in the master table.
    """
    dates = pd.to_datetime(issue_dates)
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    if dates.empty or rules.empty:
        return out
    by_term: Dict[str, List[Tuple[int, ...]]] = {}
    for r in rules.itertuples(index=False):
        by_term.setdefault(r.ZTERM, []).append((int(r.DAY_LIMIT), int(r.BASE_DAY), int(r.BASE_MONTHS), int(r.NET_DAYS), int(r.DUE_DAY), int(r.DUE_MONTHS)))

    codes = term_codes.fillna("").astype(str).str.strip().to_numpy()
    days = dates.dt.day.fillna(15).astype(int).to_numpy()
    chosen = np.zeros((len(dates), 5), dtype=int)
    matched = np.zeros(len(dates), dtype=bool)
    for i, (code, day) in enumerate(zip(codes, days)):
        bands = by_term.get(code)
        if bands:
            chosen[i] = next((b for b in bands if day <= b[0]), bands[-1])[1:]
            matched[i] = True
    valid = matched & dates.notna().to_numpy()
    if not valid.any():
        return out
    idx = dates.index[valid]
    base_day, base_months, net_days, due_day, due_months = (pd.Series(chosen[valid, j], index=idx) for j in range(5))
    base = dates.loc[idx]
    shifted = _add_months(base.where(base_day <= 0, _month_day(base, base_day.clip(lower=1))), base_months)
    by_days = shifted + pd.to_timedelta(net_days, unit="D")
    by_fixed_day = _month_day(_add_months(shifted, due_months), due_day.clip(lower=1))
    out.loc[idx] = by_days.where(due_day <= 0, by_fixed_day)
    return out


def term_bucket(term_days: pd.Series) -> pd.Series:
    """Group term days into coarse buckets: 0-15, 16-40, 41-70, 71 and more, unknown.

    Args:
        term_days: nominal days from invoice to due date.

    Returns:
        Bucket text per row.
    """
    td = pd.to_numeric(term_days, errors="coerce")
    labels = np.select([td.isna(), td <= 15, td <= 40, td <= 70], ["UNK", "D_0_15", "D_16_40", "D_41_70"], default="D_71P")
    return pd.Series(labels, index=term_days.index, dtype="object")


def term_days_and_lag(
    issue_months: pd.Series, issue_days: pd.Series, term_codes: pd.Series, rules: pd.DataFrame
) -> Tuple[pd.Series, pd.Series]:
    """Nominal days to the due date and months from issue month to due month.

    Args:
        issue_months: monthly periods.
        issue_days: estimated day of the month of the invoices.
        term_codes: payment terms.
        rules: ``prepare_payment_terms`` output.

    Returns:
        (term days, due lag in months between 0 and 6); both missing when the term is unknown.
    """
    m_start = issue_months.dt.to_timestamp()
    last_day = (m_start + pd.offsets.MonthEnd(0)).dt.day
    day = pd.to_numeric(issue_days, errors="coerce").fillna(15.0).round().clip(lower=1).astype(int)
    dates = m_start + pd.to_timedelta(day.where(day <= last_day, last_day) - 1, unit="D")
    due = net_due_dates(dates, term_codes, rules)
    lag = pd.Series(np.nan, index=issue_months.index, dtype=float)
    ok = due.notna()
    if ok.any():
        months = due[ok].dt.to_period("M").astype("int64") - issue_months[ok].astype("int64")
        lag.loc[ok] = months.astype(float).clip(lower=0.0, upper=MAX_DUE_LAG)
    return (due - dates).dt.days.astype(float), lag
