"""Unit tests of the reporting-currency rate (api/app/fx/reporting.py).

Run:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_reporting_currency.py -q

The rate book is built in memory from synthetic monthly rows, so no database is needed.
"""

from __future__ import annotations

import pandas as pd
import pytest

from app.fx.reporting import ReportingRates, reporting_currency
from app.fx.store import FxRateBook


def _book(rows):
    """Rate book with local currency EUR from (CCY, MONTH, LOCAL_PER_UNIT) tuples."""
    frame = pd.DataFrame(
        [{"CCY": c, "MONTH": m, "SOURCE": "SAP_RATE_TABLE", "LOCAL_PER_UNIT": v} for c, m, v in rows]
    )
    return FxRateBook(frame, local_ccy="EUR")


def test_reporting_currency_reads_env(monkeypatch):
    """The environment variable is upper-cased; empty falls back to EUR; junk is refused."""
    monkeypatch.setenv("REPORTING_CURRENCY", "usd")
    assert reporting_currency() == "USD"
    monkeypatch.setenv("REPORTING_CURRENCY", "")
    assert reporting_currency() == "EUR"
    monkeypatch.setenv("REPORTING_CURRENCY", "EURO")
    with pytest.raises(ValueError):
        reporting_currency()


def test_same_currency_is_one():
    """A line already in the reporting currency converts at 1.0, even without a stored rate."""
    rates = ReportingRates("CC01", reporting="EUR", local_currency="EUR")
    assert rates.rate("EUR", "2026-10", None) == 1.0


def test_local_reporting_currency_uses_line_rate():
    """Reporting = local currency: the rate stored on the forecast line is used as is."""
    rates = ReportingRates("CC01", reporting="EUR", local_currency="EUR")
    assert rates.rate("CHF", "2026-10", 1.0712) == pytest.approx(1.0712)


def test_missing_line_rate_gives_none():
    """No stored rate -> None (the screen disables the switch), never 1.0."""
    rates = ReportingRates("CC01", reporting="EUR", local_currency="EUR")
    assert rates.rate("CHF", "2026-10", None) is None
    assert rates.rate("CHF", "2026-10", 0.0) is None


def test_cross_rate_through_local_currency():
    """Reporting currency other than the local one: line rate / local-per-reporting of the cycle month."""
    book = _book([("USD", "2026-10", 0.80)])
    rates = ReportingRates("CC01", reporting="USD", local_currency="EUR", book=book)
    # 1 CHF = 1.08 EUR; 1 USD = 0.80 EUR -> 1 CHF = 1.35 USD
    assert rates.rate("CHF", "2026-10", 1.08) == pytest.approx(1.35)
    # A local-currency line: 1 EUR = 1 / 0.80 USD
    assert rates.rate("EUR", "2026-10", 1.0) == pytest.approx(1.25)


def test_cross_rate_missing_gives_none():
    """No rate of the reporting currency for the month (nor the 3 before) -> None."""
    book = _book([("USD", "2025-01", 0.90)])
    rates = ReportingRates("CC01", reporting="USD", local_currency="EUR", book=book)
    assert rates.rate("CHF", "2026-10", 1.08) is None
