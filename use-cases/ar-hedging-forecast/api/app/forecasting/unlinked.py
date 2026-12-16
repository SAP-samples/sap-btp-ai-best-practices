"""Bank receipts that are not linked to any invoice (U), estimated with what was known at the cut-off.

For each of the last 12 complete months: receipts of the bank minus the payments linked to an invoice. The
forecast of every later month is their mean. A month in which the company has bank lines and a currency has
none counts 0 for that currency: leaving it out would keep only the good months and forecast too much.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .layer_a import bank_cash_events


def closed_bank_matrix(bank_actuals: pd.DataFrame, months: Sequence[str], currencies: Sequence[str]) -> pd.DataFrame:
    """Bank receipts per month and currency, 0 where a month with data has no line of the currency.

    Args:
        bank_actuals: rows with value_month, currency, actual_febep_dc.
        months: wanted months ``YYYY-MM``.
        currencies: wanted currencies.

    Returns:
        DataFrame indexed by month (only months in which the company has bank lines).
    """
    if bank_actuals.empty:
        return pd.DataFrame(columns=list(currencies), dtype=float)
    frame = pd.DataFrame(
        {
            "MONTH": bank_actuals["value_month"].astype(str).str[:7],
            "CCY": bank_actuals["currency"].astype(str).str.strip().str.upper(),
            "AMOUNT": pd.to_numeric(bank_actuals["actual_febep_dc"], errors="coerce").fillna(0.0),
        }
    )
    matrix = frame[frame["MONTH"].isin(list(months))].pivot_table(index="MONTH", columns="CCY", values="AMOUNT", aggfunc="sum")
    return matrix.reindex(columns=list(currencies)).fillna(0.0).sort_index()


def unlinked_by_month(
    bank_actuals: pd.DataFrame,
    events: pd.DataFrame,
    roots: pd.DataFrame,
    *,
    origin_cycle: str,
    cutoff: pd.Timestamp,
    currencies: Sequence[str],
    window_months: int = 12,
) -> pd.DataFrame:
    """Bank receipts minus linked payments of the complete months before the cycle.

    Args:
        bank_actuals: monthly bank receipts.
        events: payment events.
        roots: invoices (currency of each payment).
        origin_cycle: cycle month s.
        cutoff: cut-off day; payments known later are not linked yet.
        currencies: wanted currencies.
        window_months: number of months.

    Returns:
        DataFrame month x currency in document currency.
    """
    s_p = pd.Period(origin_cycle, "M")
    months = [str(s_p - k) for k in range(int(window_months), 0, -1)]
    ccys = [str(c).strip().upper() for c in currencies]
    bank = closed_bank_matrix(bank_actuals, months, ccys)
    if bank.empty or events.empty or roots.empty:
        return bank
    cash = bank_cash_events(events)
    cash = cash[pd.to_datetime(cash["KNOWN_DATE"]) <= pd.Timestamp(cutoff)]
    ccy_of = roots[["ROOT_INVOICE_KEY", "WAERS"]].drop_duplicates("ROOT_INVOICE_KEY")
    cash = cash.merge(ccy_of, on="ROOT_INVOICE_KEY", how="inner")
    cash = cash.assign(
        MONTH=pd.to_datetime(cash["EVENT_DATE"]).dt.strftime("%Y-%m"), CCY=cash["WAERS"].astype(str).str.strip().str.upper()
    )
    cash = cash[cash["MONTH"].isin(bank.index) & cash["CCY"].isin(ccys)]
    if cash.empty:
        return bank
    linked = cash.pivot_table(index="MONTH", columns="CCY", values="PAID_AMOUNT_DC", aggfunc="sum")
    return bank - linked.reindex(index=bank.index, columns=bank.columns).fillna(0.0)


def _mean_and_sd(values: np.ndarray) -> Tuple[float, float]:
    """Mean and standard deviation of one more month; deviation 0 with fewer than two months."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    sd = float(np.std(values, ddof=1)) * float(np.sqrt(1.0 + 1.0 / n)) if n >= 2 else 0.0
    return float(np.mean(values)), sd


def estimate_unlinked_cash(
    bank_actuals: pd.DataFrame,
    events: pd.DataFrame,
    roots: pd.DataFrame,
    *,
    origin_cycle: str,
    cutoff: pd.Timestamp,
    currencies: Sequence[str],
    window_months: int = 12,
) -> Dict[str, Tuple[float, float]]:
    """Monthly unlinked receipts per currency.

    Args:
        bank_actuals: monthly bank receipts.
        events: payment events.
        roots: invoices.
        origin_cycle: cycle month.
        cutoff: cut-off day.
        currencies: wanted currencies.
        window_months: number of past months.

    Returns:
        {currency: (mean, standard deviation)} in document currency.
    """
    matrix = unlinked_by_month(
        bank_actuals, events, roots, origin_cycle=origin_cycle, cutoff=cutoff, currencies=currencies, window_months=window_months
    )
    result: Dict[str, Tuple[float, float]] = {}
    for c in (str(c).strip().upper() for c in currencies):
        mean, sd = _mean_and_sd(matrix[c].to_numpy(dtype=float))
        result[c] = (round(mean, 2), round(sd, 2))
    return result


def estimate_unlinked_eur_sd(
    bank_actuals: pd.DataFrame,
    events: pd.DataFrame,
    roots: pd.DataFrame,
    *,
    origin_cycle: str,
    cutoff: pd.Timestamp,
    fx_eur_per_dc: Dict[str, float],
    currencies: Sequence[str],
    window_months: int = 12,
) -> float:
    """Standard deviation in EUR of the unlinked receipts of several currencies together.

    The months of the currencies are added up before measuring the spread, so months in which one
    currency is high and another low compensate each other.

    Args:
        bank_actuals: monthly bank receipts.
        events: payment events.
        roots: invoices.
        origin_cycle: cycle month.
        cutoff: cut-off day.
        fx_eur_per_dc: EUR per unit of each currency.
        currencies: currencies of the total.
        window_months: number of past months.

    Returns:
        Standard deviation in EUR.
    """
    matrix = unlinked_by_month(
        bank_actuals, events, roots, origin_cycle=origin_cycle, cutoff=cutoff, currencies=currencies, window_months=window_months
    )
    rates: List[float] = [float(fx_eur_per_dc[c]) for c in matrix.columns]
    return _mean_and_sd((matrix.to_numpy(dtype=float) * np.asarray(rates)).sum(axis=1))[1] if len(matrix) else 0.0
