"""SAP HANA utilities used by the API.

Credentials come from the Cloud Foundry service binding tagged ``hana``
(``VCAP_SERVICES``, or the gitignored ``vcap-local.json`` on a laptop), read
through :func:`app.integrations.service_bindings.get_hana_credentials`. Every
connection uses TLS with server certificate validation; a binding that tries
to disable either is rejected. See docs/service-bindings.md.
"""

from __future__ import annotations

import logging
import threading
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

import pandas as pd

from ..integrations.service_bindings import HANACredentials, get_hana_credentials


logger = logging.getLogger(__name__)


def _quote_identifier(identifier: str) -> str:
    return f'"{str(identifier).replace(chr(34), chr(34) * 2)}"'


def _qualified_table(table: str, schema: str | None = None) -> str:
    if schema:
        return f"{_quote_identifier(schema)}.{_quote_identifier(table)}"
    return _quote_identifier(table)


def _normalize_scalar(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return int(value)
    return value


def _hana_type_for_series(column: str, series: pd.Series) -> str:
    if column in {"source_row_id", "prepared__row_id"}:
        return "BIGINT"
    if pd.api.types.is_bool_dtype(series):
        return "SMALLINT"
    if pd.api.types.is_integer_dtype(series):
        return "BIGINT"
    if pd.api.types.is_float_dtype(series):
        return "DOUBLE"

    max_len = int(
        series.fillna("")
        .astype(str)
        .map(len)
        .max()
        or 0
    )
    if column == "normalized_product_code":
        return "NVARCHAR(255)"
    width = min(max(128, max_len + 32), 5000)
    return f"NVARCHAR({width})"


class HANAConnection:
    """Handle SAP HANA connections and DataFrame operations.

    Each thread that uses this instance gets its own underlying hdbcli
    connection, stored in a ``threading.local()`` object.  This makes it safe
    for multiple threads (e.g. the classification-job worker, batch
    ``ThreadPoolExecutor`` threads, and FastAPI request-handler threads) to
    share a single ``HANAConnection`` instance without risking interleaved
    cursor operations on the same hdbcli connection.
    """

    def __init__(self, credentials: HANACredentials | None = None) -> None:
        """Prepare a lazily connecting HANA handle.

        Args:
            credentials: Optional explicit credentials (tests). When omitted,
                the ``hana`` service binding is read on the first connect, so
                constructing stores never fails when HANA is not bound.
        """
        self._credentials = credentials
        self._local = threading.local()
        self._dbapi = None

    @property
    def connection(self) -> Any:
        """Return the current thread's hdbcli connection, or ``None``."""
        return getattr(self._local, "connection", None)

    @connection.setter
    def connection(self, value: Any) -> None:
        self._local.connection = value

    def _require_dbapi(self):
        if self._dbapi is None:
            try:
                from hdbcli import dbapi  # type: ignore
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "hdbcli is not installed. Add it to the API runtime to enable HANA-backed metal composition."
                ) from exc
            self._dbapi = dbapi
        return self._dbapi

    def connect_kwargs(self) -> Dict[str, Any]:
        """Build hdbcli ``connect`` arguments from the HANA binding.

        Returns:
            Keyword arguments with TLS and certificate validation enforced,
            ``currentSchema`` when the binding sets ``schema`` and
            ``sslTrustStore`` when it carries a certificate.

        Raises:
            BindingConfigurationError: HANA is not bound or the binding is invalid.
        """
        credentials = self._credentials or get_hana_credentials()
        kwargs: Dict[str, Any] = {
            "address": credentials.host,
            "port": credentials.port,
            "user": credentials.user,
            "password": credentials.password,
            "encrypt": True,
            "sslValidateCertificate": True,
        }
        if credentials.schema:
            kwargs["currentSchema"] = credentials.schema
        if credentials.certificate:
            kwargs["sslTrustStore"] = credentials.certificate
        return kwargs

    def connect(self):
        """Return the current thread's connection, opening it on first use."""
        if self.connection is not None:
            return self.connection

        kwargs = self.connect_kwargs()
        dbapi = self._require_dbapi()
        logger.info("Connecting to HANA at %s:%s", kwargs["address"], kwargs["port"])
        connection = dbapi.connect(**kwargs)
        set_autocommit = getattr(connection, "setautocommit", None)
        if callable(set_autocommit):
            # Job submission and ownership updates rely on multi-statement
            # transactions. hdbcli defaults to autocommit, which can expose a
            # queued job before its item rows and ownership rows are complete.
            set_autocommit(False)
        self.connection = connection
        return self.connection

    def disconnect(self) -> None:
        if self.connection is not None:
            try:
                self.connection.close()
            finally:
                self.connection = None

    @contextmanager
    def cursor(self) -> Iterator[Any]:
        connection = self.connect()
        cursor = connection.cursor()
        try:
            yield cursor
            if self._transaction_depth == 0:
                connection.commit()
        except Exception:
            if self._transaction_depth > 0:
                self._rollback_only = True
            else:
                connection.rollback()
            raise
        finally:
            cursor.close()

    @property
    def _transaction_depth(self) -> int:
        return int(getattr(self._local, "transaction_depth", 0) or 0)

    @_transaction_depth.setter
    def _transaction_depth(self, value: int) -> None:
        self._local.transaction_depth = int(value)

    @property
    def _rollback_only(self) -> bool:
        return bool(getattr(self._local, "rollback_only", False))

    @_rollback_only.setter
    def _rollback_only(self, value: bool) -> None:
        self._local.rollback_only = bool(value)

    @contextmanager
    def transaction(self) -> Iterator["HANAConnection"]:
        connection = self.connect()
        is_outermost = self._transaction_depth == 0
        if is_outermost:
            self._rollback_only = False
        self._transaction_depth += 1
        try:
            yield self
        except Exception:
            if self._transaction_depth > 0:
                self._rollback_only = True
            if is_outermost:
                connection.rollback()
                self._rollback_only = False
            raise
        else:
            if is_outermost:
                if self._rollback_only:
                    connection.rollback()
                else:
                    connection.commit()
                self._rollback_only = False
        finally:
            self._transaction_depth = max(0, self._transaction_depth - 1)

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> None:
        with self.cursor() as cursor:
            cursor.execute(sql, params or [])

    def executemany(self, sql: str, rows: Iterable[Sequence[Any]]) -> None:
        with self.cursor() as cursor:
            cursor.executemany(sql, list(rows))

    def fetch_dataframe(
        self,
        table: str,
        *,
        schema: Optional[str] = None,
        where_clause: Optional[str] = None,
    ) -> pd.DataFrame:
        sql = f"SELECT * FROM {_qualified_table(table, schema)}"
        if where_clause:
            sql = f"{sql} WHERE {where_clause}"
        with self.cursor() as cursor:
            cursor.execute(sql)
            rows = cursor.fetchall()
            columns = [description[0] for description in cursor.description]
        return pd.DataFrame(rows, columns=columns)

    def table_exists(self, table: str, *, schema: Optional[str] = None) -> bool:
        try:
            with self.cursor() as cursor:
                cursor.execute(f"SELECT 1 FROM {_qualified_table(table, schema)} WHERE 1 = 0")
            return True
        except Exception:
            return False

    def current_schema(self) -> str:
        """Return the schema that unqualified table names resolve to.

        That is the binding's ``schema`` (set as ``currentSchema``) or, when
        the binding has none, the login user's own schema. CLI scripts print
        it so the operator sees where data will be written. Errors propagate.
        """
        with self.cursor() as cursor:
            cursor.execute("SELECT CURRENT_SCHEMA FROM DUMMY")
            row = cursor.fetchone()
        return str(row[0]) if row else ""

    def catalog_has_table(self, table: str, *, schema: Optional[str] = None) -> bool:
        """Return whether ``table`` exists, according to the HANA catalog.

        Unlike :meth:`table_exists`, which answers ``False`` for any error,
        this looks the table up in ``SYS.TABLES`` and lets connection, login
        and permission errors propagate. Callers can therefore tell "the
        table is not there yet" (an empty workspace) from "HANA cannot be
        used" (wrong credentials, missing binding, network).

        Inputs: the table name and an optional schema; without a schema the
        connection's current schema (the binding's ``schema``, or the login
        user's own schema) is used. Returns ``True`` or ``False``.
        """
        with self.cursor() as cursor:
            if schema:
                cursor.execute(
                    "SELECT COUNT(*) FROM SYS.TABLES WHERE SCHEMA_NAME = ? AND TABLE_NAME = ?",
                    [schema, table],
                )
            else:
                cursor.execute(
                    "SELECT COUNT(*) FROM SYS.TABLES WHERE SCHEMA_NAME = CURRENT_SCHEMA AND TABLE_NAME = ?",
                    [table],
                )
            row = cursor.fetchone()
        return bool(row and int(row[0]) > 0)

    def table_columns(self, table: str, *, schema: Optional[str] = None) -> List[str]:
        with self.cursor() as cursor:
            cursor.execute(f"SELECT * FROM {_qualified_table(table, schema)} WHERE 1 = 0")
            return [str(description[0]) for description in (cursor.description or [])]

    def column_exists(self, table: str, column: str, *, schema: Optional[str] = None) -> bool:
        try:
            return column in self.table_columns(table, schema=schema)
        except Exception:
            return False

    def test_connection(self) -> Dict[str, Any]:
        try:
            with self.cursor() as cursor:
                cursor.execute("SELECT 1 FROM DUMMY")
                test_value = cursor.fetchone()[0]

            if test_value == 1:
                return {
                    "success": True,
                    "message": "Successfully connected to SAP HANA and executed 'SELECT 1 FROM DUMMY'",
                }
            return {
                "success": False,
                "message": "Test query did not return expected value",
            }
        except Exception as exc:  # noqa: BLE001 - surfaced to caller
            logger.error("HANA connection test failed: %s", exc)
            return {"success": False, "message": str(exc)}
        finally:
            self.disconnect()

    def _create_column_table(
        self,
        table: str,
        *,
        schema: Optional[str],
        frame: pd.DataFrame,
        primary_key: Optional[str],
    ) -> None:
        columns_sql: List[str] = []
        for column in frame.columns:
            column_sql = f"{_quote_identifier(column)} {_hana_type_for_series(column, frame[column])}"
            if primary_key and column == primary_key:
                column_sql = f"{column_sql} NOT NULL"
            columns_sql.append(column_sql)
        if primary_key:
            columns_sql.append(f"PRIMARY KEY ({_quote_identifier(primary_key)})")

        ddl = (
            f"CREATE COLUMN TABLE {_qualified_table(table, schema)} "
            f"({', '.join(columns_sql)})"
        )
        self.execute(ddl)

    def _drop_table_if_exists(self, table: str, *, schema: Optional[str]) -> None:
        if not self.table_exists(table, schema=schema):
            return
        try:
            self.execute(f"DROP TABLE {_qualified_table(table, schema)}")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to drop HANA table %s: %s", _qualified_table(table, schema), exc)

    def _insert_dataframe(
        self,
        table: str,
        *,
        schema: Optional[str],
        frame: pd.DataFrame,
        batch_size: int = 500,
    ) -> None:
        if frame.empty:
            return

        columns_sql = ", ".join(_quote_identifier(column) for column in frame.columns)
        placeholders = ", ".join("?" for _ in frame.columns)
        sql = (
            f"INSERT INTO {_qualified_table(table, schema)} "
            f"({columns_sql}) VALUES ({placeholders})"
        )
        rows = [
            tuple(_normalize_scalar(value) for value in row)
            for row in frame.itertuples(index=False, name=None)
        ]
        for idx in range(0, len(rows), batch_size):
            self.executemany(sql, rows[idx : idx + batch_size])

    def _ensure_index(
        self,
        table: str,
        *,
        schema: Optional[str],
        columns: Sequence[str],
    ) -> None:
        if not columns:
            return
        index_name = f"IDX_{table}_{'_'.join(columns)}"
        quoted_columns = ", ".join(_quote_identifier(column) for column in columns)
        try:
            self.execute(
                f"CREATE INDEX {_quote_identifier(index_name)} "
                f"ON {_qualified_table(table, schema)} ({quoted_columns})"
            )
        except Exception as exc:  # noqa: BLE001
            logger.info("Skipping HANA index creation for %s: %s", index_name, exc)

    def _count_rows(self, table: str, *, schema: Optional[str]) -> int:
        """Return ``SELECT COUNT(*)`` of ``table`` without loading its rows."""
        with self.cursor() as cursor:
            cursor.execute(f"SELECT COUNT(*) FROM {_qualified_table(table, schema)}")
            return int(cursor.fetchone()[0])

    def _add_missing_columns(
        self,
        table: str,
        *,
        schema: Optional[str],
        frame: pd.DataFrame,
    ) -> List[str]:
        """Add the frame's columns that ``table`` does not have yet.

        New columns are nullable, so existing rows stay valid. Columns that
        exist only in the table are kept and receive NULL on refresh. Returns
        the names of the added columns. Runs DDL, so it must be called
        outside a transaction (HANA commits DDL immediately).
        """
        existing = {column.upper() for column in self.table_columns(table, schema=schema)}
        added: List[str] = []
        for column in frame.columns:
            if str(column).upper() in existing:
                continue
            self.execute(
                f"ALTER TABLE {_qualified_table(table, schema)} "
                f"ADD ({_quote_identifier(column)} {_hana_type_for_series(column, frame[column])})"
            )
            added.append(str(column))
        return added

    def refresh_serving_table(
        self,
        *,
        frame: pd.DataFrame,
        table: str,
        schema: Optional[str],
        primary_key: str,
        index_columns: Sequence[str],
        allow_empty: bool = False,
    ) -> Dict[str, Any]:
        """Replace all rows of ``table`` with ``frame`` in one transaction.

        Steps:
        1. Load the frame into a staging table with a unique name, so two
           refreshes never share or drop each other's staging data, and check
           its row count.
        2. Create the target table if it is missing, or add new columns to it
           (DDL, committed on its own; it never removes data).
        3. ``DELETE`` plus ``INSERT ... SELECT`` from staging in a single
           transaction. If anything fails, the transaction is rolled back and
           readers keep the previous rows; the table is never dropped.

        Inputs: the rows, target table and schema, the primary key column and
        the columns to index. With ``allow_empty=True`` an empty frame clears
        the table (when it exists) instead of being rejected, so removing all
        rows from a source also removes them from HANA.

        Returns ``{"table", "schema", "row_count"}``. Raises ``ValueError`` for
        an empty frame without ``allow_empty`` and re-raises database errors.
        """
        if frame.empty:
            if not allow_empty:
                raise ValueError("Cannot refresh HANA serving table with an empty frame")
            if self.table_exists(table, schema=schema):
                with self.transaction():
                    self.execute(f"DELETE FROM {_qualified_table(table, schema)}")
            return {"table": table, "schema": schema, "row_count": 0}

        stage_table = f"{table}__STG_{uuid.uuid4().hex[:12].upper()}"
        try:
            self._create_column_table(stage_table, schema=schema, frame=frame, primary_key=primary_key)
            self._insert_dataframe(stage_table, schema=schema, frame=frame)

            stage_count = self._count_rows(stage_table, schema=schema)
            if stage_count != len(frame):
                raise RuntimeError(
                    f"Staging load validation failed for HANA table {stage_table}: "
                    f"expected {len(frame)} rows, got {stage_count}"
                )

            if not self.table_exists(table, schema=schema):
                self._create_column_table(table, schema=schema, frame=frame, primary_key=primary_key)
            else:
                added = self._add_missing_columns(table, schema=schema, frame=frame)
                if added:
                    logger.info("Added %d new column(s) to HANA table %s", len(added), table)

            columns_sql = ", ".join(_quote_identifier(column) for column in frame.columns)
            with self.transaction():
                self.execute(f"DELETE FROM {_qualified_table(table, schema)}")
                self.execute(
                    f"INSERT INTO {_qualified_table(table, schema)} ({columns_sql}) "
                    f"SELECT {columns_sql} FROM {_qualified_table(stage_table, schema)}"
                )
        finally:
            self._drop_table_if_exists(stage_table, schema=schema)

        self._ensure_index(table, schema=schema, columns=index_columns)
        return {
            "table": table,
            "schema": schema,
            "row_count": int(len(frame)),
        }
