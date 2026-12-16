"""Raw SAP exchange-rate tables (TCURR, TCURF, TCURV) and writing of ``ARCF_FX_RATE_MONTHLY``."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd
from sqlalchemy import text

MONTHLY_TABLE = "ARCF_FX_RATE_MONTHLY"
SOURCE_RATE_TABLE = "SAP_RATE_TABLE"
SOURCE_DOCUMENT_RATE = "DOCUMENT_RATE"

# SAP columns kept per raw table (anything else in the extract is ignored).
RAW_COLUMNS: Dict[str, List[str]] = {
    "TCURR": ["MANDT", "KURST", "FCURR", "TCURR", "GDATU", "UKURS", "FFACT", "TFACT"],
    "TCURF": ["MANDT", "KURST", "FCURR", "TCURR", "GDATU", "FFACT", "TFACT", "ABWCT", "ABWGA"],
    "TCURV": ["MANDT", "KURST", "XINVR", "BWAER", "XBWRL", "GKUZU", "BKUZU", "XFIXD", "XEURO"],
}
DERIVED_COLUMNS = ["EFFECTIVE_DATE"]  # only for TCURR and TCURF
LOAD_COLUMNS = ["LOAD_BATCH_ID", "LOADED_AT"]


def raw_table_columns(sap_table: str) -> List[str]:
    """Columns of a prepared extract, in order."""
    derived = DERIVED_COLUMNS if sap_table in ("TCURR", "TCURF") else []
    return RAW_COLUMNS[sap_table] + derived + LOAD_COLUMNS


def new_batch_id() -> str:
    """Return a new load batch id."""
    return str(uuid.uuid4())


def inverted_to_iso(gdatu: str) -> Optional[str]:
    """Turn an SAP inverted date (99999999 - yyyyMMdd) into 'YYYY-MM-DD'; None when invalid."""
    try:
        plain = str(99999999 - int(str(gdatu).strip())).zfill(8)
        return f"{plain[:4]}-{plain[4:6]}-{plain[6:]}"
    except (TypeError, ValueError):
        return None


def prepare_raw_frame(sap_table: str, frame: pd.DataFrame, batch_id: str) -> pd.DataFrame:
    """Keep the contract columns of an extract, derive EFFECTIVE_DATE and add load metadata.

    Column names are matched case-insensitively; missing SAP columns become empty values.

    Args:
        sap_table: 'TCURR', 'TCURF' or 'TCURV'.
        frame: the extract as read from CSV (all values as text).
        batch_id: load batch id written to every row.

    Returns:
        Frame with exactly :func:`raw_table_columns` columns, as text or None.
    """
    upper = frame.rename(columns={c: str(c).strip().upper() for c in frame.columns})
    out = pd.DataFrame(index=upper.index)
    for col in raw_table_columns(sap_table):
        if col == "EFFECTIVE_DATE":
            out[col] = upper["GDATU"].map(inverted_to_iso)
        elif col == "LOAD_BATCH_ID":
            out[col] = batch_id
        elif col == "LOADED_AT":
            out[col] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        elif col in upper.columns:
            out[col] = upper[col].astype("string").str.strip()
        else:
            out[col] = None
    return out.astype(object).where(out.notna(), None)


def write_monthly_rates(conn, company_code: str, source: str, frame: pd.DataFrame, batch_id: str) -> int:
    """Replace the rows of one source and company code in ``ARCF_FX_RATE_MONTHLY``.

    Args:
        conn: open connection inside a transaction.
        company_code: company code the rates belong to.
        source: SAP_RATE_TABLE or DOCUMENT_RATE.
        frame: CCY, LOCAL_CCY, MONTH, LOCAL_PER_UNIT and optionally BASE_RATE_TYPE,
            EFFECTIVE_RATE_TYPE, VALID_FROM, METHOD, N_OBS. Rows without a rate are skipped.
        batch_id: load batch id.

    Returns:
        Number of rows written.
    """
    conn.execute(
        text(f'DELETE FROM "{MONTHLY_TABLE}" WHERE "COMPANY_CODE" = :co AND "SOURCE" = :src'),
        {"co": company_code, "src": source},
    )
    valid = frame[frame["LOCAL_PER_UNIT"].notna()]
    rows = []
    for r in valid.to_dict("records"):
        valid_from = r.get("VALID_FROM")
        rows.append(
            {
                "co": company_code,
                "ccy": r["CCY"],
                "local_ccy": r["LOCAL_CCY"],
                "month": r["MONTH"],
                "src": source,
                "base": r.get("BASE_RATE_TYPE"),
                "eff": r.get("EFFECTIVE_RATE_TYPE"),
                "rate": float(r["LOCAL_PER_UNIT"]),
                "valid_from": None if valid_from is None or pd.isna(valid_from) else pd.Timestamp(valid_from).strftime("%Y-%m-%d"),
                "method": r.get("METHOD") or source,
                "n_obs": int(r.get("N_OBS") or 0),
                "batch": batch_id,
            }
        )
    if rows:
        conn.execute(
            text(
                f"""
                INSERT INTO "{MONTHLY_TABLE}" ("COMPANY_CODE", "CCY", "LOCAL_CCY", "MONTH", "SOURCE",
                    "BASE_RATE_TYPE", "EFFECTIVE_RATE_TYPE", "LOCAL_PER_UNIT", "VALID_FROM", "METHOD",
                    "N_OBS", "LOAD_BATCH_ID")
                VALUES (:co, :ccy, :local_ccy, :month, :src, :base, :eff, :rate, :valid_from, :method,
                    :n_obs, :batch)
                """
            ),
            rows,
        )
    return len(rows)
