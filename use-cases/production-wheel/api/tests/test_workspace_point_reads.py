"""Verify bounded repository reads use owner and point predicates before transfer."""

from contextlib import contextmanager

import pytest

from app.workspace.repository import HanaRepository, MemoryRepository


def test_memory_reads_filter_original_point_indices_before_returning_rows():
    """The memory contract matches typed HANA indices and historical CSV strings."""
    repo = MemoryRepository()
    repo.replace_tables(
        "run",
        {
            "members": [
                {"point_index": 1, "material": "A"},
                {"point_index": "2", "material": "B"},
                {"point_index": 2.0, "material": "C"},
            ]
        },
    )
    assert [
        row["material"] for row in repo.rows("run", "members", {"point_index": 2})
    ] == ["B", "C"]
    assert len(repo.rows("run", "members")) == 3
    with pytest.raises(ValueError):
        repo.rows("run", "members", {"owner_id": "other"})
    with pytest.raises(ValueError):
        repo.rows("run", "members", {"point_index": "1 OR 1=1"})
    with pytest.raises(ValueError):
        repo.rows("dataset", "fini_master", {"point_index": 1})


def test_hana_point_read_is_parameterized_and_owner_scoped(monkeypatch):
    """Only one point is selected in SQL, with caller values bound as parameters."""
    statements = []

    class Cursor:
        """Record executed SQL and return the database's filtered fixture rows."""

        def execute(self, sql, parameters):
            """Capture the parameterized command without connecting to HANA."""
            statements.append((sql, parameters))

        def fetchall(self):
            """Return table columns or the single row matching the SQL predicate."""
            if "SYS.TABLE_COLUMNS" in statements[-1][0]:
                return [("OWNER_ID",), ("ROW_ID",), ("POINT_INDEX",), ("MATERIAL",)]
            return [("run", 1, 7, "F7")]

    @contextmanager
    def cursor():
        """Provide an isolated fake cursor for the repository read path."""
        yield Cursor()

    repo = HanaRepository()
    monkeypatch.setattr(repo, "cursor", cursor)
    assert repo.rows("run", "members", {"point_index": 7}) == [
        {"point_index": 7, "material": "F7"}
    ]
    sql, parameters = statements[-1]
    assert '"OWNER_ID"=? AND "POINT_INDEX"=?' in sql
    assert parameters == ("run", 7)
    assert "7" not in sql


def test_sum_by_point_aggregates_in_memory_and_sql_without_select_star(monkeypatch):
    """Decision-scenario batch totals aggregate only the numeric column per point_index."""
    repo = MemoryRepository()
    assert repo.sum_by_point("missing", "groups", "frequency_per_week") == {}
    repo.replace_tables(
        "run",
        {
            "groups": [
                {"point_index": 3, "frequency_per_week": 1.5},
                {"point_index": 3, "frequency_per_week": 2.0},
                {"point_index": 4, "frequency_per_week": None},
                {"point_index": None, "frequency_per_week": 0.5},
            ]
        },
    )
    assert repo.sum_by_point("run", "groups", "frequency_per_week") == {3: 3.5, 4: 0.0, 0: 0.5}
    with pytest.raises(ValueError):
        repo.sum_by_point("run", "groups", "nonexistent_column")
    with pytest.raises(ValueError):
        repo.sum_by_point("run", "fini_master", "avg_daily_demand")

    statements = []

    class Cursor:
        def execute(self, sql, parameters):
            statements.append((sql, parameters))

        def fetchone(self):
            return (1,)

        def fetchall(self):
            return [(3, 3.5), (None, 0.5)]

    @contextmanager
    def cursor():
        yield Cursor()

    hana = HanaRepository()
    monkeypatch.setattr(hana, "cursor", cursor)
    assert hana.sum_by_point("run", "groups", "frequency_per_week") == {3: 3.5, 0: 0.5}
    # Second call skips SYS.TABLES once the table is confirmed present.
    assert hana.sum_by_point("run", "groups", "frequency_per_week") == {3: 3.5, 0: 0.5}
    table_checks = [sql for sql, _ in statements if "SYS.TABLES" in sql]
    agg_queries = [(sql, params) for sql, params in statements if "SUM(" in sql]
    assert len(table_checks) == 1
    assert len(agg_queries) == 2
    assert 'SELECT "POINT_INDEX", SUM("FREQUENCY_PER_WEEK")' in agg_queries[0][0]
    assert 'GROUP BY "POINT_INDEX"' in agg_queries[0][0]
    assert "SELECT *" not in agg_queries[0][0]
    assert agg_queries[0][1] == ("run",)
