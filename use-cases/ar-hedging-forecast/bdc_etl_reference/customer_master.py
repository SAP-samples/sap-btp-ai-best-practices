"""Customer names for display: ``KNA1.NAME1`` -> ``ARCF_DP_CUSTOMER_MASTER``.

The screens show the customer account (``KUNNR``) of the largest open-invoice accounts and the AI guidance
names those accounts. This table lets the screens put the customer name next to the number.

Rules:
* Only customers that ``KNB1`` lists for the company code are kept (the customers the company code can
  invoice). Without KNB1 rows every KNA1 customer is kept.
* ``KUNNR`` is normalised to 10 digits with leading zeros, like every other customer key of the load.
* The name is ``NAME1`` with surrounding spaces removed; an empty name is stored as NULL.

The names are for display only. They are never a model input and never sent to the language model.

Example (Python):
    >>> import pandas as pd
    >>> kna1 = pd.DataFrame({"KUNNR": ["123"], "NAME1": [" Example Customer "]})
    >>> build_customer_master(kna1, pd.DataFrame(columns=["KUNNR"]), "CC01")["CUSTOMER_NAME"].tolist()
    ['Example Customer']
"""

from __future__ import annotations

import pandas as pd

from .csv_io import norm_id

COLUMNS = ["COMPANY_CODE", "CUSTOMER_ID", "CUSTOMER_NAME"]


def build_customer_master(kna1: pd.DataFrame, knb1: pd.DataFrame, company_code: str) -> pd.DataFrame:
    """Build the rows of ``ARCF_DP_CUSTOMER_MASTER``.

    Args:
        kna1: KNA1 rows with ``KUNNR`` and ``NAME1`` (other columns are ignored; a missing NAME1 gives NULL names).
        knb1: KNB1 rows of the company code with ``KUNNR`` (may be empty).
        company_code: SAP company code written on every row.

    Returns:
        One row per customer with ``COMPANY_CODE``, ``CUSTOMER_ID`` (10 digits) and ``CUSTOMER_NAME``.
    """
    if kna1 is None or kna1.empty or "KUNNR" not in kna1.columns:
        return pd.DataFrame(columns=COLUMNS)
    frame = kna1.dropna(subset=["KUNNR"]).copy()
    frame["KUNNR"] = norm_id(frame["KUNNR"].astype(str).str.strip(), 10)
    raw = frame["NAME1"].tolist() if "NAME1" in frame.columns else [None] * len(frame)
    # Plain Python None (not NaN) for missing or blank names, so the database gets NULL.
    # (pandas 3 stores a list of texts as a string column, which turns None into NaN: keep it an object column.)
    cleaned = [(str(v).strip() or None) if v is not None and not pd.isna(v) else None for v in raw]
    frame["NAME1"] = pd.Series(cleaned, index=frame.index, dtype=object)

    if knb1 is not None and not knb1.empty and "KUNNR" in knb1.columns:
        scope = set(norm_id(knb1["KUNNR"].dropna().astype(str).str.strip(), 10))
        frame = frame[frame["KUNNR"].isin(scope)]

    frame = frame.drop_duplicates("KUNNR")
    out = pd.DataFrame({"COMPANY_CODE": company_code, "CUSTOMER_ID": frame["KUNNR"].tolist()}, columns=COLUMNS[:2])
    out["CUSTOMER_NAME"] = pd.Series(frame["NAME1"].tolist(), dtype=object)
    return out
