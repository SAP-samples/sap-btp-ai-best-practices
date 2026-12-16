"""Sales organisation codes, read the same way in the plan, the invoices and the orders."""

from __future__ import annotations

import pandas as pd

NO_SALES_ORG = "NONE"


def normalize_sales_org(codes: pd.Series) -> pd.Series:
    """Upper-case sales organisation codes without spaces; empty codes become ``NONE``.

    Args:
        codes: raw codes of the plan, the invoices or the order items.

    Returns:
        Normalised codes with the same index.
    """
    return codes.fillna("").astype(str).str.strip().str.upper().replace("", NO_SALES_ORG)
