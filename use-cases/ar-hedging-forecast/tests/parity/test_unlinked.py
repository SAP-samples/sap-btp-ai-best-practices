"""Unlinked bank receipts: same mean and deviation as the research code for every past cycle."""

from __future__ import annotations

from functools import lru_cache

import pandas as pd
import pytest

from app.forecasting.unlinked import estimate_unlinked_cash, estimate_unlinked_eur_sd
from tests.parity import research_cache as rc

CURRENCIES = ("EUR", "CHF", "DKK", "GBP", "NOK", "SEK", "USD")


@lru_cache(maxsize=1)
def _bank() -> pd.DataFrame:
    """Monthly bank receipts as the application table holds them: no row for a currency without lines."""
    b = pd.read_csv(rc.BENCH / "sap_monthly_febep_all.csv")
    b = b[b["ACTUAL_FEBEP_DC"] != 0.0]
    return pd.DataFrame(dict(value_month=b["MONTH"], currency=b["CCY"], actual_febep_dc=b["ACTUAL_FEBEP_DC"]))


@lru_cache(maxsize=1)
def _expected() -> pd.DataFrame:
    """Stored research estimates."""
    return pd.read_csv(rc.BENCH / "unlinked_bank_cash.csv", dtype={"ORIGIN_MONTH": str})


def _cycles() -> list:
    """Cycles with a stored estimate."""
    return sorted(set(_expected()["ORIGIN_MONTH"])) if rc.available() else []


@pytest.mark.parametrize("cycle", _cycles())
def test_unlinked_matches_research(cycle):
    """Mean and deviation per currency, months without receipts counted as 0."""
    expected = _expected().query("ORIGIN_MONTH == @cycle").set_index("CCY")
    got = estimate_unlinked_cash(
        _bank(), rc.events(), rc.roots(), origin_cycle=cycle, cutoff=rc.cutoff_map()[pd.Period(cycle, "M")], currencies=CURRENCIES
    )
    for ccy in CURRENCIES:
        assert got[ccy][0] == pytest.approx(expected.loc[ccy, "U_HAT_DC"], abs=0.01), ccy
        assert got[ccy][1] == pytest.approx(expected.loc[ccy, "U_SD_DC"], abs=0.01), ccy


@pytest.mark.parametrize("cycle", _cycles())
def test_unlinked_total_deviation_matches_research(cycle):
    """Deviation of the totals in EUR, with the exchange rates of the research code."""
    panel = pd.read_csv(rc.MULTI / "cash_panel.csv", dtype={"CYCLE": str})
    rates = panel[panel["CYCLE"] == cycle].groupby("CCY")["RATE"].first()
    if rates.empty:
        pytest.skip("cycle without stored exchange rates")
    expected = pd.read_csv(rc.BENCH / "unlinked_bank_cash_eur_sd.csv", dtype={"ORIGIN_MONTH": str})
    expected = expected[expected["ORIGIN_MONTH"] == cycle].set_index("SEGMENT")["U_SD_EUR"]
    for segment, ccys in (("TOTAL_FX_EUR", CURRENCIES[1:]), ("ALL_INCL_EUR", CURRENCIES)):
        got = estimate_unlinked_eur_sd(
            _bank(), rc.events(), rc.roots(), origin_cycle=cycle, cutoff=rc.cutoff_map()[pd.Period(cycle, "M")],
            fx_eur_per_dc=rates.to_dict(), currencies=ccys,
        )
        assert got == pytest.approx(expected[segment], rel=1e-9), segment
