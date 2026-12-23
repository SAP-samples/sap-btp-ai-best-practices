"""Tests for the automatic HANA table check (api/app/document_requests/schema.py).

A fake connection answers the catalog queries (sys.tables, sys.table_columns,
CURRENT_SCHEMA) from an in-memory set and records every DDL statement, so no
HANA database is needed.

Run:
    .venv/bin/python -m pytest tests/test_hana_schema.py -v
"""

from __future__ import annotations

import re
import unittest
from typing import Any

from fastapi.testclient import TestClient

from api.app.document_requests import schema


class FakeResult:
    """Minimal SQLAlchemy result for catalog lookups."""

    def __init__(self, row: dict[str, Any] | None = None, scalar: Any = None) -> None:
        """Store the single row and scalar the query returns."""
        self.row = row
        self.value = scalar

    def mappings(self) -> "FakeResult":
        """Return self (rows are already mappings)."""
        return self

    def first(self) -> dict[str, Any] | None:
        """Return the stored row."""
        return self.row

    def scalar(self) -> Any:
        """Return the stored scalar."""
        return self.value


class FakeCatalogConnection:
    """Connection fake holding existing tables and columns of one schema."""

    def __init__(self, tables: set[str], columns: set[tuple[str, str]] | None = None) -> None:
        """Start with the given upper-case tables and (table, column) pairs."""
        self.tables = set(tables)
        self.columns = set(columns or set())
        self.ddl: list[str] = []

    def execute(self, statement: Any, params: dict[str, Any] | None = None) -> FakeResult:
        """Answer catalog queries and record CREATE / ALTER / DROP statements."""
        sql = " ".join(str(statement).split())
        params = params or {}
        if sql.startswith("SELECT CURRENT_SCHEMA"):
            return FakeResult(scalar="AICOE")
        if "FROM sys.tables" in sql:
            return FakeResult({"table_name": params["table_name"]} if params["table_name"] in self.tables else None)
        if "FROM sys.table_columns" in sql:
            key = (params["table_name"], params["column_name"])
            return FakeResult({"column_name": key[1]} if key in self.columns else None)
        self.ddl.append(sql)
        created = re.match(r"CREATE COLUMN TABLE (\w+) \((.*)\)$", sql)
        if created:
            table = created.group(1).upper()
            self.tables.add(table)
            for definition in created.group(2).split(","):
                words = definition.split()
                if words and words[0].upper() not in {"PRIMARY", "UNIQUE", "CONSTRAINT"}:
                    self.columns.add((table, words[0].upper()))
        return FakeResult()


ALL_TABLES = {name.upper() for name, _statement in schema.DDL_STATEMENTS}
ALL_UPGRADE_COLUMNS = {(table.upper(), column.upper()) for table, column, _type in schema.COLUMN_UPGRADES}


class CreateTablesTests(unittest.TestCase):
    """create_tables only adds what is missing and never removes anything."""

    def test_empty_schema_gets_every_table(self) -> None:
        """All tables are created, and the log names the schema."""
        connection = FakeCatalogConnection(tables=set())
        with self.assertLogs("api.app.document_requests.schema", level="INFO") as logs:
            created = schema.create_tables(connection)
        self.assertEqual(sorted(created), sorted(name for name, _ in schema.DDL_STATEMENTS))
        self.assertTrue(all(sql.startswith("CREATE COLUMN TABLE") for sql in connection.ddl))
        self.assertIn("in schema AICOE", "\n".join(logs.output))

    def test_existing_tables_only_get_missing_columns(self) -> None:
        """Older tables receive the upgrade columns through ALTER TABLE ... ADD."""
        connection = FakeCatalogConnection(tables=ALL_TABLES)
        created = schema.create_tables(connection)
        self.assertEqual(created, [])
        self.assertEqual(
            connection.ddl,
            [f"ALTER TABLE {table} ADD ({column} {kind})" for table, column, kind in schema.COLUMN_UPGRADES],
        )

    def test_complete_schema_is_left_untouched(self) -> None:
        """Nothing is executed when every table and column exists."""
        connection = FakeCatalogConnection(tables=ALL_TABLES, columns=ALL_UPGRADE_COLUMNS)
        self.assertEqual(schema.create_tables(connection), [])
        self.assertEqual(connection.ddl, [])

    def test_no_statement_ever_drops_or_deletes(self) -> None:
        """The automatic check contains no destructive statement."""
        for _name, statement in schema.DDL_STATEMENTS:
            self.assertNotRegex(statement.upper(), r"\b(DROP|DELETE|TRUNCATE)\b")


class EnsureSchemaTests(unittest.TestCase):
    """ensure_schema runs once per process."""

    def setUp(self) -> None:
        """Start every test with an unchecked process."""
        schema.reset_schema_check()
        self.addCleanup(schema.reset_schema_check)

    def test_runs_once(self) -> None:
        """A second call does not query the catalog again."""
        first = FakeCatalogConnection(tables=set())
        schema.ensure_schema(first)
        second = FakeCatalogConnection(tables=set())
        schema.ensure_schema(second)
        self.assertTrue(first.ddl)
        self.assertEqual(second.ddl, [])
        self.assertTrue(schema.schema_checked())


class StartupTests(unittest.TestCase):
    """The API starts even when HANA is not bound or not reachable."""

    def setUp(self) -> None:
        """Reset the process-wide check flag."""
        schema.reset_schema_check()
        self.addCleanup(schema.reset_schema_check)

    def test_startup_without_hana_binding_keeps_health_check_working(self) -> None:
        """With VCAP_SERVICES empty (conftest) the check is skipped and logged."""
        from api.app.main import app, check_hana_tables

        with self.assertLogs("api.app.main", level="WARNING") as logs:
            self.assertFalse(check_hana_tables())
        self.assertIn("HANA table check skipped", "\n".join(logs.output))
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/health").status_code, 200)
        self.assertFalse(schema.schema_checked())


if __name__ == "__main__":
    unittest.main()
