"""Regression checks for imports into HANA tables created by earlier extractors."""

import os
from pathlib import Path

import pytest

from app.workspace.repository import CATALOG, HanaRepository, MemoryRepository, _sql_value
from app.workspace.schema_migrations import SUBGROUP_TEXT_COLUMNS, migrate_subgroup_columns
from app.workspace.service import WorkspaceService
from production_wheel.extraction.datasets import extract_workbooks


class SchemaConnection:
    """Record schema commands and supply existing column metadata without HANA."""

    def __init__(self, columns):
        """Accept catalog rows (list or per-table dict) and initialize an SQL command log."""
        self.columns = columns
        self.commands = []
        self._last_table = None
        self.rolled_back = False
        self.committed = False

    def cursor(self):
        """Return this fixture as its own cursor."""
        return self

    def execute(self, sql, parameters=None):
        """Record commands and optional bound parameters."""
        self.commands.append((sql, parameters))
        if isinstance(self.columns, dict) and parameters:
            self._last_table = parameters[0]

    def fetchall(self):
        """Return the configured existing schema."""
        if isinstance(self.columns, dict):
            return self.columns.get(self._last_table, [])
        return self.columns

    def commit(self):
        """Complete a simulated schema transaction."""
        self.committed = True

    def rollback(self):
        """Record a simulated rollback."""
        self.rolled_back = True

    def close(self):
        """Close a simulated cursor or connection."""


@pytest.mark.parametrize("sqltype,length", [("DOUBLE", 8), ("INTEGER", 4), ("NVARCHAR", 5000), ("NCLOB", 0)])
def test_existing_extension_types_survive_import_and_restart(sqltype, length):
    """Uncatalogued columns retain physical types without destructive ALTER statements."""
    connection = SchemaConnection([
        ("OWNER_ID", "NVARCHAR", 64), ("ROW_ID", "INTEGER", 4),
        ("TOTAL_VOLUME_PER_WEEK", sqltype, length),
    ])
    for _ in range(2):
        repo = HanaRepository(lambda: connection)
        spec = repo._row_spec("legacy_changeover_estimation", [{"total_volume_per_week": 12}])
        expected = f"NVARCHAR({length})" if sqltype == "NVARCHAR" else sqltype
        assert spec["total_volume_per_week"] == expected
        assert _sql_value(12, expected) == (12 if sqltype in ("DOUBLE", "INTEGER") else "12")
        before = len(connection.commands)
        assert repo._row_spec("legacy_changeover_estimation", [{"total_volume_per_week": None}]) == spec
        assert len(connection.commands) == before
    assert all(sql.startswith("SELECT") for sql, _ in connection.commands)


def test_new_extensions_remain_stable_text_and_catalog_mismatches_fail():
    """New unknown evidence stays NCLOB; declared field contracts are not relaxed."""
    connection = SchemaConnection([])
    repo = HanaRepository(lambda: connection)
    assert repo._row_spec("legacy_changeover_estimation", [{"new_evidence": None}])["new_evidence"] == "NCLOB"
    connection = SchemaConnection([("OWNER_ID", "NCLOB", 0)])
    with pytest.raises(RuntimeError, match="incompatible HANA column"):
        HanaRepository(lambda: connection)._row_spec("legacy_changeover_estimation", [])


@pytest.mark.parametrize("warm_cache", [False, True])
def test_excel_errors_widen_numeric_extensions_without_losing_source_text(warm_cache):
    """Mixed source evidence widens safely even after an earlier numeric import."""
    connection = SchemaConnection([
        ("OWNER_ID", "NVARCHAR", 64), ("ROW_ID", "INTEGER", 4),
        ("SEFIS", "DOUBLE", 15),
    ])
    repo = HanaRepository(lambda: connection)
    if warm_cache:
        repo._row_spec("legacy_sales_forecast_summary", [{"sefis": 12}])
    spec = repo._row_spec("legacy_sales_forecast_summary", [{"sefis": 12}, {"sefis": "#REF!"}])
    assert spec["sefis"] == "NVARCHAR(5000)"
    assert _sql_value("#REF!", spec["sefis"]) == "#REF!"
    assert _sql_value(12, spec["sefis"]) == "12"
    assert any('ALTER ("SEFIS" NVARCHAR(5000))' in sql for sql, _ in connection.commands)


def test_migrate_subgroup_columns_widens_numeric_and_is_idempotent():
    """Widens DOUBLE/INTEGER subgroup columns, strips trailing '.0', and skips NVARCHAR/missing tables."""
    schema = {
        "PRODUCTION_WHEEL_DATA_FINI_MASTER": [("BASELINE_SUBGROUP", "DOUBLE")],
        "PRODUCTION_WHEEL_DATA_BASELINE_ASSIGNMENTS": [("BASELINE_SUBGROUP", "INTEGER")],
        "PRODUCTION_WHEEL_DATA_MEMBERS": [("BASELINE_SUBGROUP", "NVARCHAR")],
        "PRODUCTION_WHEEL_DATA_OPTION_MEMBERS": [("OTHER_COL", "NVARCHAR")],
    }
    connection = SchemaConnection(schema)
    report = migrate_subgroup_columns(lambda: connection)
    assert report == {
        "migrated": [
            "PRODUCTION_WHEEL_DATA_BASELINE_ASSIGNMENTS.BASELINE_SUBGROUP",
            "PRODUCTION_WHEEL_DATA_FINI_MASTER.BASELINE_SUBGROUP",
        ]
    }
    assert connection.committed
    sqls = [sql for sql, _ in connection.commands]
    assert 'ALTER TABLE "PRODUCTION_WHEEL_DATA_FINI_MASTER" ALTER ("BASELINE_SUBGROUP" NVARCHAR(5000))' in sqls
    assert 'ALTER TABLE "PRODUCTION_WHEEL_DATA_BASELINE_ASSIGNMENTS" ALTER ("BASELINE_SUBGROUP" NVARCHAR(5000))' in sqls
    assert any(
        'UPDATE "PRODUCTION_WHEEL_DATA_FINI_MASTER" SET "BASELINE_SUBGROUP" = SUBSTRING("BASELINE_SUBGROUP", 1, LENGTH("BASELINE_SUBGROUP") - 2)' in sql
        for sql in sqls
    )
    assert not any("PRODUCTION_WHEEL_DATA_MEMBERS" in sql and "ALTER" in sql for sql in sqls)
    assert not any("PRODUCTION_WHEEL_DATA_MEMBERS" in sql and "UPDATE" in sql for sql in sqls)

    bad_conn = SchemaConnection({"PRODUCTION_WHEEL_DATA_FINI_MASTER": [("BASELINE_SUBGROUP", "NCLOB")]})
    with pytest.raises(RuntimeError, match="Incompatible subgroup column"):
        migrate_subgroup_columns(lambda: bad_conn)
    assert bad_conn.rolled_back
    assert len(SUBGROUP_TEXT_COLUMNS) == 7


def test_baseline_subgroup_accepts_alphanumeric_and_widens_existing_double():
    """Alphanumeric baseline_subgroup values convert cleanly and widen existing DOUBLE columns."""
    for view in ("fini_master", "baseline_assignments"):
        table = f"PRODUCTION_WHEEL_DATA_{view.upper()}"
        connection = SchemaConnection({
            table: [
                ("OWNER_ID", "NVARCHAR", 64),
                ("ROW_ID", "INTEGER", 4),
                ("BASELINE_SUBGROUP", "DOUBLE", 15),
            ]
        })
        repo = HanaRepository(lambda c=connection: c)
        rows = [{"baseline_subgroup": "A"}, {"baseline_subgroup": "9"}, {"baseline_subgroup": None}]
        spec = repo._row_spec(view, rows)
        assert spec["baseline_subgroup"] == "NVARCHAR(5000)"
        assert [_sql_value(r["baseline_subgroup"], spec["baseline_subgroup"]) for r in rows] == ["A", "9", None]
        assert any('ALTER ("BASELINE_SUBGROUP" NVARCHAR(5000))' in sql for sql, _ in connection.commands)


def test_27q1_workbook_extracts_and_registers_without_type_errors():
    """27Q1 workbook with letter subgroup codes validates against CATALOG and registers cleanly."""
    # Path to a private quarterly product-groups workbook with letter subgroup codes;
    # the test is skipped when the variable is unset or the file is missing.
    workbook_path = os.environ.get("QUARTERLY_GROUPS_WORKBOOK", "")
    workbook = Path(workbook_path) if workbook_path else None
    if workbook is None or not workbook.is_file():
        pytest.skip("QUARTERLY_GROUPS_WORKBOOK not set or file not present")
    extracted = extract_workbooks(workbook)
    for table_name, rows in extracted["tables"].items():
        spec = CATALOG.get(table_name, {})
        for row in rows:
            for col, sqltype in spec.items():
                if col in row:
                    _sql_value(row[col], sqltype)
    service = WorkspaceService(MemoryRepository())
    dataset = service.register_dataset(
        "Quarterly 27Q1",
        extracted,
        [(workbook.name, workbook.read_bytes())],
    )
    assert dataset["status"] == "review"
    assert any(
        r["baseline_subgroup"] == "A"
        for r in service.repo.rows(dataset["dataset_id"], "fini_master")
    )
