"""Reporting currency: the currency the screens can switch to (``REPORTING_CURRENCY``, default EUR).

The forecast is stored in document currency (CHF, DKK, GBP, ...). Each forecast line also stores
``FX_RATE_TO_EUR``: units of the company's local currency per unit of document currency, at the rate of
the cycle month (``ARCF_FX_RATE_MONTHLY``, resolved from SAP TCURR/TCURF/TCURV, see docs/fx-rates.md).

The screens offer a switch that shows the amounts in the reporting currency. This module gives the
rate for that switch, one per forecast line:

* document currency = reporting currency  -> 1.0
* reporting currency = local currency     -> the rate stored on the line. The switch then shows
  exactly the EUR figures the app already stores (grid totals, "6 Hedged FX Total").
* otherwise                               -> cross rate through the local currency, for the same
  cycle month: rate(X -> R) = local-per-X / local-per-R.

When a rate is missing the function returns ``None`` and the screen disables the switch. There is no
default rate of 1.0: a silent 1.0 would show CHF amounts labelled as EUR.

Example:
    >>> rates = ReportingRates("CC01", reporting="EUR", local_currency="EUR")
    >>> rates.rate("CHF", "2026-10", line_rate_to_local=1.0712)
    1.0712
"""

from __future__ import annotations

import logging
import os
import re
from typing import Optional

from .store import FxRateBook, FxRateMissing

logger = logging.getLogger(__name__)

DEFAULT_REPORTING_CURRENCY = "EUR"
_CCY_PATTERN = re.compile(r"^[A-Z]{3}$")


def reporting_currency() -> str:
    """Read the reporting currency from the environment variable ``REPORTING_CURRENCY``.

    Returns:
        The 3-letter ISO code in upper case. Empty or missing -> ``EUR``.

    Raises:
        ValueError: the variable is set to something that is not a 3-letter code.
    """
    raw = (os.getenv("REPORTING_CURRENCY") or "").strip().upper()
    if not raw:
        return DEFAULT_REPORTING_CURRENCY
    if not _CCY_PATTERN.match(raw):
        raise ValueError(f"REPORTING_CURRENCY must be a 3-letter currency code, got {raw!r}")
    return raw


class ReportingRates:
    """Rates from document currency to the reporting currency for one company code.

    Create one per request: the local currency and the rate book are read lazily and only when
    needed (the rate book only when the reporting currency differs from the local currency).

    Args:
        company_code: SAP company code of the forecast.
        reporting: reporting currency; default :func:`reporting_currency`.
        local_currency: local currency of the company code; default read from ``ARCF_COMPANY_CONFIG``
            (falls back to the local currency of the rate book).
        book: rate book; default loaded from ``ARCF_FX_RATE_MONTHLY`` when first needed.
    """

    def __init__(
        self,
        company_code: str,
        reporting: Optional[str] = None,
        local_currency: Optional[str] = None,
        book: Optional[FxRateBook] = None,
    ):
        self.company_code = company_code
        self.reporting = (reporting or reporting_currency()).upper()
        self._local = local_currency.upper() if local_currency else None
        self._book = book

    def _get_book(self) -> FxRateBook:
        """Rate book of the company code (loaded on first use)."""
        if self._book is None:
            self._book = FxRateBook.from_db(self.company_code)
        return self._book

    @property
    def local_currency(self) -> str:
        """Local currency of the company code (the currency ``FX_RATE_TO_EUR`` converts into)."""
        if self._local is None:
            # Imported here: the company config module reads the database at call time only.
            from ..db.company_config import get_company_config

            try:
                self._local = get_company_config(self.company_code).local_currency
            except Exception as exc:  # noqa: BLE001 - no row or no table -> use the rate book
                logger.info("No company config for %s (%s); local currency taken from the rate book", self.company_code, exc)
                self._local = self._get_book().local_ccy
        return self._local

    def rate(self, ccy: str, cycle: str, line_rate_to_local: Optional[float]) -> Optional[float]:
        """Units of reporting currency per unit of ``ccy`` for a forecast line of ``cycle``.

        Args:
            ccy: document currency of the line.
            cycle: origin cycle of the line ('YYYY-MM'); its month's rate is used for the cross rate.
            line_rate_to_local: ``FX_RATE_TO_EUR`` stored on the line (local currency per unit of ``ccy``).

        Returns:
            The rate, or ``None`` when it cannot be determined.
        """
        ccy = (ccy or "").upper()
        if ccy == self.reporting:
            return 1.0
        if line_rate_to_local is None or float(line_rate_to_local) <= 0:
            return None
        if self.reporting == self.local_currency:
            return float(line_rate_to_local)
        try:
            local_per_reporting = self._get_book().rate(self.reporting, cycle).value
        except FxRateMissing as exc:
            logger.warning("No %s rate for %s: %s", self.reporting, cycle, exc)
            return None
        if local_per_reporting <= 0:
            return None
        return float(line_rate_to_local) / float(local_per_reporting)
