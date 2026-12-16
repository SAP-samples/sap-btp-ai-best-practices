"""The reference ETL is independent of the application and shares only the table contract.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_etl_standalone.py -q
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from sqlalchemy import text

from app.db.schema import CONTRACT_FILE as APP_CONTRACT
from app.db.schema import TABLE_SPECS
from bdc_etl_reference import database
from bdc_etl_reference.contract import CONTRACT_FILE as ETL_CONTRACT
from bdc_etl_reference.contract import table_specs

ETL_DIR = Path(__file__).resolve().parents[2] / "bdc_etl_reference"


def test_no_import_of_the_application():
    """No module of the ETL imports ``app``."""
    for path in sorted(ETL_DIR.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not any(n == "app" or n.startswith("app.") for n in names), f"{path} imports the application"


def test_both_sides_have_the_same_contract():
    """The two copies of the contract are equal, and the application uses it."""
    assert APP_CONTRACT.read_bytes() == ETL_CONTRACT.read_bytes()
    assert all(TABLE_SPECS[name] == specs for name, specs in table_specs().items())


def test_tables_are_created_and_extended():
    """Missing tables are created, new optional columns are added and a missing required column is an error."""
    with database.get_engine().begin() as conn:
        conn.execute(text('CREATE TABLE "ARCF_DP_PAYMENT_TERMS" ("PAYMENT_TERMS" TEXT NOT NULL)'))
        database.ensure_tables(conn)
        assert "COMPANY_CODE" in database.existing_columns(conn, "ARCF_DP_PAYMENT_TERMS")
        assert all(database.existing_columns(conn, t) for t in table_specs())
        conn.execute(text('DROP TABLE "ARCF_DP_CYCLE_CALENDAR"'))
        conn.execute(text('CREATE TABLE "ARCF_DP_CYCLE_CALENDAR" ("COMPANY_CODE" TEXT)'))
        with pytest.raises(RuntimeError, match="ORIGIN_CYCLE, which is required"):
            database.ensure_tables(conn)


def test_a_test_run_never_reaches_hana(monkeypatch):
    """Without a test database the ETL refuses to connect from pytest."""
    monkeypatch.delenv("TEST_DATABASE_URL")
    with pytest.raises(RuntimeError, match="Refusing to connect to SAP HANA"):
        database.get_engine()
