"""Parameters of each company code (``ARCF_COMPANY_CONFIG``): business group, local and hedged currencies.

They describe a customer, so they live in the database and not in the code. A company code without a row is
an error: guessing a business group or the hedged currencies would put the forecast in the wrong place.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from sqlalchemy import text

from .connection import get_engine, row_to_dict
from .schema import ensure_hana_ready


class CompanyConfigError(RuntimeError):
    """Raised when a company code has no usable row in ``ARCF_COMPANY_CONFIG``."""


@dataclass(frozen=True)
class CompanyConfig:
    """Parameters of one company code.

    Attributes:
        company_code: SAP company code.
        business_group: business group of its forecasts.
        local_currency: currency of its books.
        hedged_currencies: currencies that Treasury hedges, sorted.
    """

    company_code: str
    business_group: str
    local_currency: str
    hedged_currencies: Tuple[str, ...]

    @property
    def currencies(self) -> Tuple[str, ...]:
        """Currencies of the forecast: the hedged ones and the local one, sorted."""
        return tuple(sorted({*self.hedged_currencies, self.local_currency}))


def get_company_config(company_code: str) -> CompanyConfig:
    """Read the parameters of a company code.

    Args:
        company_code: SAP company code.

    Returns:
        The parameters.

    Raises:
        CompanyConfigError: no row, or a row with an empty value.
    """
    ensure_hana_ready()
    code = company_code.strip().upper()
    with get_engine().connect() as conn:
        row = conn.execute(text('SELECT * FROM "ARCF_COMPANY_CONFIG" WHERE "COMPANY_CODE" = :co'), {"co": code}).mappings().first()
    if row is None:
        raise CompanyConfigError(f"Company code {code} has no row in ARCF_COMPANY_CONFIG (see api/scripts/configure_company.py).")
    values = row_to_dict(row)
    hedged = tuple(sorted({c.strip().upper() for c in str(values["hedged_currencies"] or "").split(",") if c.strip()}))
    group, local = str(values["business_group"] or "").strip(), str(values["local_currency"] or "").strip().upper()
    if not group or not local or not hedged:
        raise CompanyConfigError(f"The ARCF_COMPANY_CONFIG row of company code {code} has empty values.")
    return CompanyConfig(code, group, local, hedged)
