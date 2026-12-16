"""Write a table into SAP HANA (or SQLite in tests) in blocks of rows."""

from __future__ import annotations

import time
from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd
from sqlalchemy import text

from .contract import boolean_columns, columns_of
from .csv_io import log_step
from .database import is_sqlite

TRUE_TEXTS = ("true", "1", "yes", "t", "x")


def _plain(value: Any) -> Any:
    """Plain Python value of a cell; None when it is missing."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _as_bool(value: Any, sqlite: bool) -> Any:
    """Yes / no value of a cell in the form the database expects."""
    plain = _plain(value)
    if plain is None:
        return None
    flag = plain.strip().lower() in TRUE_TEXTS if isinstance(plain, str) else bool(plain)
    return int(flag) if sqlite else flag


def column_values(values: pd.Series, is_boolean: bool, sqlite: bool) -> List[Any]:
    """Values of a column as the database driver expects them.

    Args:
        values: column.
        is_boolean: whether the database column holds yes / no values.
        sqlite: whether the database is SQLite.

    Returns:
        Python values; missing ones are None and dates are ``YYYY-MM-DD``.
    """
    if is_boolean:
        return [_as_bool(v, sqlite) for v in values]
    if pd.api.types.is_datetime64_any_dtype(values):
        return values.dt.strftime("%Y-%m-%d").astype(object).where(values.notna(), None).tolist()
    if pd.api.types.is_numeric_dtype(values):
        return values.astype(object).where(values.notna(), None).tolist()
    return [_plain(v) for v in values]


def bulk_write_table(
    conn,
    table: str,
    df: pd.DataFrame,
    *,
    company_code: Optional[str] = None,
    replace: bool = False,
    chunk_rows: int = 5000,
    desc: Optional[str] = None,
    progress: bool = True,
) -> int:
    """Write a table in blocks of rows with the driver's bulk insert.

    Args:
        conn: connection inside a transaction.
        table: contract table.
        df: rows; columns that are not in the contract are left out.
        company_code: company code whose rows are replaced.
        replace: delete the rows of the company code first.
        chunk_rows: rows per block.
        desc: name on the progress bar.
        progress: show progress.

    Returns:
        Rows written.

    Raises:
        ValueError: ``replace`` without a company code, which would delete every company.
    """
    started = time.monotonic()
    tbl = table.upper()
    if replace:
        if not company_code:
            raise ValueError(f"{tbl}: a company code is needed to replace rows")
        conn.execute(text(f'DELETE FROM "{tbl}" WHERE "COMPANY_CODE" = :co'), {"co": company_code.upper()})
    if df.empty:
        return 0
    columns: Sequence[str] = [c for c in columns_of(tbl) if c in df.columns]
    booleans, sqlite = boolean_columns(tbl), is_sqlite(conn)
    statement = f'INSERT INTO "{tbl}" ({", ".join(chr(34) + c + chr(34) for c in columns)}) VALUES ({", ".join("?" for _ in columns)})'
    starts = range(0, len(df), max(1, int(chunk_rows)))
    if progress and len(df) > chunk_rows:
        from tqdm import tqdm

        starts = tqdm(starts, desc=desc or tbl, unit="block")
    for start in starts:
        block = df.iloc[start : start + chunk_rows]
        rows = list(zip(*(column_values(block[c], c in booleans, sqlite) for c in columns)))
        conn.exec_driver_sql(statement, rows)
    if progress:
        log_step(f"  wrote {tbl}: {len(df):,} rows ({time.monotonic() - started:.1f}s)")
    return len(df)
