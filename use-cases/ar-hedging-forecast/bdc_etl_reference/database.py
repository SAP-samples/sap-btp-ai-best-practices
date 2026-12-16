"""Database side of the ETL: connection, creation of the ``ARCF_DP_*`` tables and the few tables it reads back.

The ETL is independent of the application: it only shares the contract file and the HANA credentials
(``HANA_ADDRESS``, ``HANA_PORT``, ``HANA_USER``, ``HANA_PASSWORD``, ``HANA_ENCRYPT``, optional ``HANA_SCHEMA``).
With ``TEST_DATABASE_URL`` it uses that database instead (tests); a test run can never reach SAP HANA.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy import URL, Engine, create_engine, text

from .contract import ColumnSpec, table_specs

_engines: Dict[str, Engine] = {}


def env_file() -> Path:
    """File with the HANA credentials: ``ETL_ENV_FILE``, ``.env`` next to this package, or the one of the application."""
    here = Path(__file__).resolve().parent
    candidates = [here / ".env", here.parent / "api" / ".env"]
    return Path(os.environ["ETL_ENV_FILE"]) if os.getenv("ETL_ENV_FILE") else next((c for c in candidates if c.exists()), candidates[0])


def get_engine() -> Engine:
    """Engine of the target database, one per address.

    Returns:
        SQLAlchemy engine.

    Raises:
        RuntimeError: missing credentials, or an attempt to reach SAP HANA from a test run.
    """
    test_url = (os.getenv("TEST_DATABASE_URL") or "").strip()
    if test_url:
        if test_url not in _engines:
            _engines[test_url] = create_engine(test_url, future=True)
        return _engines[test_url]
    if os.getenv("PYTEST_VERSION") or os.getenv("PYTEST_CURRENT_TEST"):
        raise RuntimeError("Refusing to connect to SAP HANA from pytest. Set TEST_DATABASE_URL to an isolated SQLite database.")
    address, port, user, password = (os.getenv(n) for n in ("HANA_ADDRESS", "HANA_PORT", "HANA_USER", "HANA_PASSWORD"))
    if not all([address, port, user, password]):
        raise RuntimeError("SAP HANA credentials are missing (HANA_ADDRESS, HANA_PORT, HANA_USER, HANA_PASSWORD)")
    import sqlalchemy_hana  # noqa: F401 - registers the 'hana' SQLAlchemy dialect

    schema = (os.getenv("HANA_SCHEMA") or "").strip()
    key = f"{user}@{address}:{port}/{schema}"
    if key not in _engines:
        encrypt = os.getenv("HANA_ENCRYPT", "True").lower() == "true"
        url = URL.create("hana", username=user, password=password, host=address, port=int(str(port)), query={"encrypt": "true" if encrypt else "false"})
        _engines[key] = create_engine(url, connect_args={"currentSchema": schema} if schema else {}, pool_pre_ping=True)
    return _engines[key]


def is_sqlite(conn) -> bool:
    """Whether a connection is SQLite (tests)."""
    return conn.engine.dialect.name.lower() == "sqlite"


def existing_columns(conn, table: str) -> List[str]:
    """Columns of a table in the database; empty when the table does not exist."""
    if is_sqlite(conn):
        return [str(r[1]).upper() for r in conn.execute(text(f'PRAGMA table_info("{table}")')).fetchall()]
    rows = conn.execute(
        text("SELECT COLUMN_NAME FROM SYS.TABLE_COLUMNS WHERE SCHEMA_NAME = CURRENT_SCHEMA AND TABLE_NAME = :t"), {"t": table.upper()}
    ).fetchall()
    return [str(r[0]).upper() for r in rows]


def _create_table(conn, table: str, specs: List[ColumnSpec]) -> None:
    """Create one table from its contract."""
    sqlite = is_sqlite(conn)
    columns = ", ".join(f'"{name}" {sqlite_type if sqlite else hana_type}' for name, hana_type, sqlite_type, _ in specs)
    conn.execute(text(f'CREATE {"" if sqlite else "COLUMN "}TABLE "{table}" ({columns})'))


def ensure_tables(conn) -> None:
    """Create the contract tables that are missing and add their new optional columns.

    Args:
        conn: connection inside a transaction.

    Raises:
        RuntimeError: an existing table lacks a required column.
    """
    for table, specs in table_specs().items():
        present = set(existing_columns(conn, table))
        if not present:
            _create_table(conn, table, specs)
            continue
        for name, hana_type, sqlite_type, optional in specs:
            if name.upper() in present:
                continue
            if not optional:
                raise RuntimeError(f"Table {table} exists but has no column {name}, which is required.")
            statement = f'ALTER TABLE "{table}" ADD COLUMN "{name}" {sqlite_type}' if is_sqlite(conn) else f'ALTER TABLE "{table}" ADD ("{name}" {hana_type})'
            conn.execute(text(statement))


def read_table(table: str, company_code: str, order_by: str, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Rows of one company code.

    Args:
        table: contract table.
        company_code: company code.
        order_by: column of the row order.
        columns: columns to read (default: all of the contract).

    Returns:
        Table with the contract column names; empty (with the columns) when the table has no rows or does not exist.
    """
    names = columns or [c for c, *_ in table_specs()[table]]
    with get_engine().connect() as conn:
        if not existing_columns(conn, table):
            return pd.DataFrame(columns=names)
        cols = ", ".join(f'"{c}"' for c in names)
        rows: List[Any] = conn.execute(
            text(f'SELECT {cols} FROM "{table}" WHERE "COMPANY_CODE" = :co ORDER BY "{order_by}" ASC'), {"co": company_code.upper()}
        ).fetchall()
    return pd.DataFrame([tuple(r) for r in rows], columns=names)
