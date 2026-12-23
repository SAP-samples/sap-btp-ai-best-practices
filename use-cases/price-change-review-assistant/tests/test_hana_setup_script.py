from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from api.app.price_changes.schema import EMAIL_ATTACHMENTS_DDL, PROCESSING_EVENTS_DDL, PROCESSING_RUNS_DDL


ROOT = Path(__file__).resolve().parents[1]
API_ROOT = ROOT / "api"


class FakeResult:
    def __init__(self, rows: list[dict[str, object]] | None = None) -> None:
        self.rows = rows or []

    def mappings(self) -> "FakeResult":
        return self

    def first(self) -> dict[str, object] | None:
        return self.rows[0] if self.rows else None


class FakeConnection:
    def __init__(self, existing_tables: set[str] | None = None) -> None:
        self.existing_tables = existing_tables or set()
        self.calls: list[tuple[str, dict[str, object]]] = []

    def execute(self, statement: object, params: dict[str, object] | None = None) -> FakeResult:
        sql = str(statement)
        bound_params = params or {}
        self.calls.append((sql, bound_params))
        if "FROM sys.tables" in sql:
            table_name = str(bound_params["table_name"])
            rows: list[dict[str, Any]] = [{"table_name": table_name}] if table_name in self.existing_tables else []
            return FakeResult(rows)
        return FakeResult()


def import_setup_script() -> object:
    if str(API_ROOT) not in sys.path:
        sys.path.insert(0, str(API_ROOT))
    from scripts import setup_hana_demo_data

    return setup_hana_demo_data


def test_setup_script_direct_help_runs_from_api_directory() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/setup_hana_demo_data.py", "--help"],
        cwd=API_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Create HANA tables and load demo supplier/material data." in result.stdout


def test_create_tables_checks_catalog_and_omits_unsupported_if_not_exists() -> None:
    setup_script = import_setup_script()
    connection = FakeConnection(existing_tables={"SUPPLIERS"})

    setup_script.create_tables(connection)

    catalog_checks = [call for call in connection.calls if "FROM sys.tables" in call[0]]
    create_calls = [call for call in connection.calls if "CREATE COLUMN TABLE" in call[0]]
    create_sql = "\n".join(sql for sql, _params in create_calls)

    assert catalog_checks
    assert catalog_checks[0][1] == {"table_name": "SUPPLIERS"}
    assert "CREATE COLUMN TABLE suppliers" not in create_sql
    assert "CREATE COLUMN TABLE materials" in create_sql
    assert "IF NOT EXISTS" not in create_sql


def test_create_tables_includes_email_attachments_contract() -> None:
    setup_script = import_setup_script()
    connection = FakeConnection()

    setup_script.create_tables(connection)

    create_sql = "\n".join(sql for sql, _params in connection.calls if "CREATE COLUMN TABLE" in sql)
    assert "CREATE COLUMN TABLE email_attachments" in create_sql
    assert "content_base64 NCLOB" in create_sql
    assert "filename NVARCHAR(1000)" in create_sql
    assert EMAIL_ATTACHMENTS_DDL in create_sql


def test_create_tables_includes_processing_progress_contract() -> None:
    setup_script = import_setup_script()
    connection = FakeConnection()

    setup_script.create_tables(connection)

    create_sql = "\n".join(sql for sql, _params in connection.calls if "CREATE COLUMN TABLE" in sql)
    assert "CREATE COLUMN TABLE price_change_processing_runs" in create_sql
    assert "CREATE COLUMN TABLE price_change_processing_events" in create_sql
    assert PROCESSING_RUNS_DDL in create_sql
    assert PROCESSING_EVENTS_DDL in create_sql


def test_drop_tables_checks_catalog_before_dropping() -> None:
    setup_script = import_setup_script()
    connection = FakeConnection(
        existing_tables={
            "PRICE_CHANGE_PROCESSING_EVENTS",
            "PRICE_CHANGE_PROCESSING_RUNS",
            "PRICE_CHANGE_DRAFTS",
            "GMAIL_EMAILS",
        }
    )

    setup_script.drop_tables(connection)

    drop_sql = [sql for sql, _params in connection.calls if sql.startswith("DROP TABLE")]

    assert drop_sql == [
        "DROP TABLE price_change_processing_events",
        "DROP TABLE price_change_processing_runs",
        "DROP TABLE price_change_drafts",
        "DROP TABLE gmail_emails",
    ]
