"""Nominal due date from SAP payment terms: fixed days, day limits, additional months and unknown terms.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_payment_terms.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.forecasting.payment_terms import net_due_dates, prepare_payment_terms, term_bucket, term_days_and_lag


def _rules(*rows) -> pd.DataFrame:
    """Payment terms from partial rows; the missing SAP fields are 0."""
    base = dict(ZTAGG="00", ZDART="B", ZFAEL="00", ZMONA="00", ZTAG1="000", ZTAG2="000", ZTAG3="000", ZSTG1="00", ZSMN1="00")
    return prepare_payment_terms(pd.DataFrame([{**base, **r} for r in rows]))


def _due(issue: str, term: str, rules: pd.DataFrame) -> pd.Timestamp:
    """Due date of one invoice."""
    return net_due_dates(pd.Series([pd.Timestamp(issue)]), pd.Series([term]), rules).iloc[0]


@pytest.mark.parametrize(
    ("issue", "fields", "due"),
    [
        ("2026-03-20", dict(ZSTG1="31", ZSMN1="01"), "2026-04-30"),              # day 31 of the next month: 41 days
        ("2026-01-15", dict(ZSTG1="31", ZSMN1="01"), "2026-02-28"),              # February has no day 31
        ("2026-03-20", dict(ZTAG1="030"), "2026-04-19"),                         # net days
        ("2026-03-20", dict(ZTAG1="010", ZTAG2="014", ZTAG3="030"), "2026-04-19"),  # the last net days win
        ("2026-03-20", dict(ZFAEL="31", ZTAG1="030"), "2026-04-30"),             # baseline moved to month end
        ("2026-03-20", dict(ZFAEL="31", ZMONA="01", ZTAG1="010"), "2026-05-10"),  # and one more month
    ],
)
def test_due_date_rules(issue, fields, due):
    """One rule at a time."""
    assert _due(issue, "T", _rules(dict(ZTERM="T", **fields))) == pd.Timestamp(due)


def test_day_limit_bands():
    """Invoices up to day 15 use the first band, later ones the second."""
    rules = _rules(dict(ZTERM="T", ZTAGG="15", ZTAG1="010"), dict(ZTERM="T", ZTAGG="31", ZTAG1="020"))
    assert _due("2026-03-15", "T", rules) == pd.Timestamp("2026-03-25")
    assert _due("2026-03-16", "T", rules) == pd.Timestamp("2026-04-05")


def test_unknown_term_stays_missing():
    """A term that is not in the master table is not replaced by 30 days."""
    assert pd.isna(_due("2026-03-20", "X", _rules(dict(ZTERM="T", ZTAG1="030"))))
    days, lag = term_days_and_lag(pd.Series([pd.Period("2026-03", "M")]), pd.Series([20.0]), pd.Series(["X"]), _rules(dict(ZTERM="T")))
    assert np.isnan(days[0]) and np.isnan(lag[0])


def test_term_days_and_due_lag():
    """Day 20 of March, due on 30 April: 41 days and one month of lag."""
    days, lag = term_days_and_lag(
        pd.Series([pd.Period("2026-03", "M")]), pd.Series([20.0]), pd.Series(["T"]), _rules(dict(ZTERM="T", ZSTG1="31", ZSMN1="01"))
    )
    assert (days[0], lag[0]) == (41.0, 1.0)


def test_buckets():
    """Limits at 15, 40 and 70 days."""
    values = pd.Series([15, 16, 40, 41, 70, 71, np.nan])
    assert term_bucket(values).tolist() == ["D_0_15", "D_16_40", "D_16_40", "D_41_70", "D_41_70", "D_71P", "UNK"]
