"""Exchange rates of the forecast: one rate per currency and month, read from ``ARCF_FX_RATE_MONTHLY``.

The data load writes that table (``bdc_etl_reference/fx_loader.py``). The forecast asks for a rate with
``FxRateBook.rate('GBP', '2026-07')``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import pandas as pd
from sqlalchemy import text

from ..db.connection import get_engine, row_to_dict

logger = logging.getLogger(__name__)

MONTHLY_TABLE = "ARCF_FX_RATE_MONTHLY"
SOURCE_RATE_TABLE = "SAP_RATE_TABLE"
SOURCE_DOCUMENT_RATE = "DOCUMENT_RATE"
# Preferred first: the rate tables are SAP's master data; the document rate is the cross-check.
SOURCE_PREFERENCE = (SOURCE_RATE_TABLE, SOURCE_DOCUMENT_RATE)


class FxRateMissing(LookupError):
    """Raised when no rate exists for a currency and month (and no recent earlier month)."""


@dataclass(frozen=True)
class FxRate:
    """A rate served by :class:`FxRateBook`.

    Attributes:
        value: local-currency units per 1 unit of the currency.
        source: SAP_RATE_TABLE, DOCUMENT_RATE or LOCAL (the currency is the local one).
        month_used: month of the rate row actually used.
        exact: False when an earlier month was carried forward.
    """

    value: float
    source: str
    month_used: str
    exact: bool


class FxRateBook:
    """In-memory view of ``ARCF_FX_RATE_MONTHLY`` for one company code.

    A month without its own rate carries forward the latest earlier month, at most
    ``max_carry_months`` back, and logs a warning. Beyond that :class:`FxRateMissing` is raised:
    a silent default rate would turn currency amounts into wrong EUR amounts.
    """

    def __init__(self, rows: pd.DataFrame, local_ccy: str = "EUR", max_carry_months: int = 3):
        """Build the book from monthly rows (columns CCY, MONTH, SOURCE, LOCAL_PER_UNIT)."""
        self.local_ccy = local_ccy
        self.max_carry_months = max_carry_months
        self._rates: Dict[Tuple[str, str], Tuple[float, str]] = {}
        for source in reversed(SOURCE_PREFERENCE):  # preferred source written last, so it wins
            part = rows[rows["SOURCE"] == source] if not rows.empty else rows
            for r in part.to_dict("records"):
                self._rates[(str(r["CCY"]), str(r["MONTH"]))] = (float(r["LOCAL_PER_UNIT"]), source)

    @classmethod
    def from_db(cls, company_code: str, conn=None, max_carry_months: int = 3) -> "FxRateBook":
        """Load the book for ``company_code`` from HANA (opens a connection when none is given)."""
        def _load(c) -> pd.DataFrame:
            rows = c.execute(
                text(f'SELECT "CCY", "LOCAL_CCY", "MONTH", "SOURCE", "LOCAL_PER_UNIT" FROM "{MONTHLY_TABLE}" '
                     'WHERE "COMPANY_CODE" = :co'),
                {"co": company_code},
            ).mappings().all()
            return pd.DataFrame([{k.upper(): v for k, v in row_to_dict(r).items()} for r in rows])

        if conn is not None:
            frame = _load(conn)
        else:
            with get_engine().connect() as c:
                frame = _load(c)
        local = str(frame["LOCAL_CCY"].mode().iloc[0]) if not frame.empty else "EUR"
        return cls(frame, local_ccy=local, max_carry_months=max_carry_months)

    @property
    def empty(self) -> bool:
        """True when the book holds no rates at all."""
        return not self._rates

    def rate(self, ccy: str, month: str) -> FxRate:
        """Return the rate of ``ccy`` for ``month`` ('YYYY-MM').

        Raises:
            FxRateMissing: when neither the month nor one of the ``max_carry_months`` before has a rate.
        """
        if ccy == self.local_ccy:
            return FxRate(1.0, "LOCAL", month, True)
        period = pd.Period(month, "M")
        for back in range(0, self.max_carry_months + 1):
            key = (ccy, str(period - back))
            if key in self._rates:
                value, source = self._rates[key]
                if back:
                    logger.warning("FX rate %s %s missing; using %s (%s)", ccy, month, key[1], source)
                return FxRate(value, source, key[1], back == 0)
        raise FxRateMissing(
            f"No exchange rate for {ccy} in {month} or the {self.max_carry_months} months before. "
            "Populate ARCF_FX_RATE_MONTHLY (e.g. via bdc_etl_reference/fx_loader.py or api/scripts/seed_hana.py)."
        )
