"""Thin wrapper around the SAP HANA Python driver (hdbcli) for the setup steps."""

from typing import List, Optional, Sequence, Tuple

from hdbcli import dbapi

from .config import HanaSettings


class HanaClient:
    """Open one connection to SAP HANA Cloud and run setup statements on it.

    Use it as a context manager so the connection is always closed:

        with HanaClient(settings) as client:
            client.execute("CREATE PSE RPT_PSE")

    Statements run with autocommit, the hdbcli default, so each step is
    committed as soon as it succeeds.
    """

    def __init__(self, settings: HanaSettings):
        """Store the connection settings. The connection opens in __enter__.

        Args:
            settings: Address, port, user and password of the database.
        """
        self._settings = settings
        self._connection = None

    def open(self) -> "HanaClient":
        """Open an encrypted connection to SAP HANA Cloud and return the client.

        Use open() and close() in notebooks, where the connection stays open
        across cells; use the with statement in scripts.
        """
        if self._connection is None:
            self._connection = dbapi.connect(
                address=self._settings.address,
                port=self._settings.port,
                user=self._settings.user,
                password=self._settings.password,
                encrypt=True,
                sslValidateCertificate=True,
            )
        return self

    def close(self) -> None:
        """Close the connection if it is open."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> "HanaClient":
        """Open the connection at the start of a with block."""
        return self.open()

    def __exit__(self, exc_type, exc, traceback) -> None:
        """Close the connection, also when a step failed."""
        self.close()

    def execute_many(self, sql: str, rows: Sequence[Sequence]) -> None:
        """Run one statement with ? placeholders for many rows (batch insert).

        Args:
            sql: Statement with one ? per value, for example INSERT INTO T VALUES (?, ?).
            rows: One sequence of values per row. None becomes NULL.
        """
        with self._connection.cursor() as cursor:
            cursor.executemany(sql, rows)

    def current_schema(self) -> str:
        """Return the default schema of the connected user."""
        _, rows = self.query("SELECT CURRENT_SCHEMA FROM DUMMY")
        return rows[0][0]

    def table_exists(self, schema: str, table: str) -> bool:
        """Return True when the table exists in the schema (SYS.TABLES)."""
        _, rows = self.query(
            "SELECT COUNT(*) FROM SYS.TABLES WHERE SCHEMA_NAME = ? AND TABLE_NAME = ?",
            (schema, table),
        )
        return rows[0][0] > 0

    def execute(self, sql: str) -> None:
        """Run one statement that returns no rows (DDL, GRANT, CALL without result).

        Args:
            sql: The statement to run.

        Raises:
            hdbcli.dbapi.Error: When SAP HANA rejects the statement.
        """
        with self._connection.cursor() as cursor:
            cursor.execute(sql)

    def query(self, sql: str, params: Sequence = ()) -> Tuple[List[str], List[tuple]]:
        """Run a statement that returns rows and fetch all of them.

        Args:
            sql: The query, or an anonymous block that ends with a SELECT.
            params: Values for the ? placeholders of the query.

        Returns:
            The column names and the list of rows. Both are empty when the
            statement returned no result set.
        """
        with self._connection.cursor() as cursor:
            if params:
                cursor.execute(sql, params)
            else:
                cursor.execute(sql)
            if cursor.description is None:
                return [], []
            columns = [column[0] for column in cursor.description]
            return columns, cursor.fetchall()

    def remote_source_exists(self, name: str) -> bool:
        """Return True when a remote source with this name exists (SYS.REMOTE_SOURCES)."""
        _, rows = self.query(
            "SELECT COUNT(*) FROM SYS.REMOTE_SOURCES WHERE REMOTE_SOURCE_NAME = ?", (name,)
        )
        return rows[0][0] > 0

    def pse_exists(self, name: str) -> Optional[bool]:
        """Return whether a PSE with this name exists, or None if it cannot be determined.

        The lookup uses the system view SYS.PSES. If the view or column is not
        readable for the current user, None is returned and the caller falls
        back to trying CREATE PSE.
        """
        try:
            _, rows = self.query("SELECT COUNT(*) FROM SYS.PSES WHERE NAME = ?", (name,))
        except dbapi.Error:
            return None
        return rows[0][0] > 0
