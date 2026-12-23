"""Tests for the transactional HANA serving-table refresh.

Covers findings #48 (a failed refresh dropped and recreated the live table,
and a fixed staging name let two refreshes clobber each other) and #61 (an
empty HTS code map left the previous mappings in place).

A fake DB-API connection records every SQL statement and whether it ran
before a commit or a rollback, so the tests can check what HANA would keep.

Run:
    pytest tests/test_hana_refresh.py -v
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import List, Optional

import pandas as pd
import pytest

from app.integrations.service_bindings import HANACredentials
from app.utils import hana as hana_module
from app.utils.hana import HANAConnection


class _FakeCursor:
    """Cursor that records statements and answers the few reads used."""

    def __init__(self, db: "_FakeDatabase") -> None:
        self.db = db
        self.description: Optional[list] = None
        self._row = None

    def execute(self, sql: str, params=None) -> None:
        """Record ``sql``; raise if it matches the configured failure."""
        self.db.pending.append(sql)
        if self.db.fail_on and self.db.fail_on in sql:
            raise RuntimeError("simulated HANA failure")
        if sql.startswith("SELECT COUNT(*)"):
            self._row = (self.db.stage_rows,)
        elif sql.startswith("SELECT 1 FROM") or sql.startswith("SELECT * FROM"):
            if not self.db.target_exists and self.db.target in sql and "__STG_" not in sql:
                raise RuntimeError("table not found")
            self.description = [(name,) for name in self.db.target_columns]

    def executemany(self, sql: str, rows) -> None:
        """Record a batch insert and count its rows as staged."""
        self.db.pending.append(sql)
        self.db.stage_rows += len(list(rows))

    def fetchone(self):
        """Return the row of the last ``COUNT(*)``."""
        return self._row

    def close(self) -> None:
        """Nothing to release."""


class _FakeDatabase:
    """DB-API connection stand-in with commit/rollback bookkeeping."""

    def __init__(self, *, target_exists: bool = True, target_columns=("code", "label")) -> None:
        self.target = "CATALOG"
        self.target_exists = target_exists
        self.target_columns = list(target_columns)
        self.stage_rows = 0
        self.fail_on: Optional[str] = None
        self.pending: List[str] = []
        self.committed: List[str] = []
        self.rolled_back: List[str] = []

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def setautocommit(self, value: bool) -> None:
        """Accept the autocommit switch made by ``HANAConnection.connect``."""

    def commit(self) -> None:
        self.committed.extend(self.pending)
        self.pending = []

    def rollback(self) -> None:
        self.rolled_back.extend(self.pending)
        self.pending = []

    def close(self) -> None:
        """Nothing to release."""


def _connection(monkeypatch, db: _FakeDatabase) -> HANAConnection:
    """Return a ``HANAConnection`` whose driver is the fake database."""
    monkeypatch.setattr(
        hana_module.HANAConnection,
        "_require_dbapi",
        lambda self: SimpleNamespace(connect=lambda **kwargs: db),
    )
    return HANAConnection(HANACredentials(host="hana.example.invalid", port=30015, user="u", password="p"))


def _frame() -> pd.DataFrame:
    return pd.DataFrame([{"code": "7308", "label": "Structures"}, {"code": "7326", "label": "Other"}])


def _refresh(connection: HANAConnection, frame: pd.DataFrame, **kwargs):
    return connection.refresh_serving_table(
        frame=frame, table="CATALOG", schema="S", primary_key="code", index_columns=(), **kwargs
    )


def test_refresh_swaps_rows_in_one_transaction(monkeypatch):
    db = _FakeDatabase()
    result = _refresh(_connection(monkeypatch, db), _frame())

    assert result["row_count"] == 2
    delete = next(sql for sql in db.committed if sql.startswith('DELETE FROM "S"."CATALOG"'))
    insert = next(sql for sql in db.committed if sql.startswith('INSERT INTO "S"."CATALOG" ('))
    assert db.committed.index(insert) == db.committed.index(delete) + 1
    assert not any(sql.startswith('DROP TABLE "S"."CATALOG"') for sql in db.committed)
    # The staging table is removed at the end.
    assert db.committed[-1].startswith('DROP TABLE "S"."CATALOG__STG_')


def test_failed_insert_rolls_back_and_never_drops_the_live_table(monkeypatch):
    db = _FakeDatabase()
    db.fail_on = "SELECT \"code\", \"label\" FROM"
    with pytest.raises(RuntimeError):
        _refresh(_connection(monkeypatch, db), _frame())

    # The DELETE ran only inside the rolled-back transaction.
    assert any(sql.startswith('DELETE FROM "S"."CATALOG"') for sql in db.rolled_back)
    assert not any(sql.startswith('DELETE FROM "S"."CATALOG"') for sql in db.committed)
    assert not any(sql.startswith('DROP TABLE "S"."CATALOG"') for sql in db.committed)
    assert not any(sql.startswith('CREATE COLUMN TABLE "S"."CATALOG"') for sql in db.committed)
    assert db.committed[-1].startswith('DROP TABLE "S"."CATALOG__STG_')


def test_each_refresh_uses_its_own_staging_table(monkeypatch):
    db = _FakeDatabase()
    connection = _connection(monkeypatch, db)
    _refresh(connection, _frame())
    db.stage_rows = 0
    _refresh(connection, _frame())

    stages = {
        sql.split('"')[3]
        for sql in db.committed
        if sql.startswith('CREATE COLUMN TABLE "S"."CATALOG__STG_')
    }
    assert len(stages) == 2


def test_new_source_columns_are_added_not_recreated(monkeypatch):
    db = _FakeDatabase(target_columns=("code",))
    _refresh(_connection(monkeypatch, db), _frame())

    assert any(sql.startswith('ALTER TABLE "S"."CATALOG" ADD ("label"') for sql in db.committed)
    assert not any(sql.startswith('DROP TABLE "S"."CATALOG"') for sql in db.committed)


def test_empty_frame_requires_allow_empty(monkeypatch):
    with pytest.raises(ValueError):
        _refresh(_connection(monkeypatch, _FakeDatabase()), _frame().iloc[0:0])


def test_empty_frame_with_allow_empty_clears_the_table(monkeypatch):
    db = _FakeDatabase()
    result = _refresh(_connection(monkeypatch, db), _frame().iloc[0:0], allow_empty=True)

    assert result["row_count"] == 0
    assert 'DELETE FROM "S"."CATALOG"' in db.committed


def test_empty_frame_with_missing_table_is_a_no_op(monkeypatch):
    db = _FakeDatabase(target_exists=False)
    _refresh(_connection(monkeypatch, db), _frame().iloc[0:0], allow_empty=True)

    assert not any(sql.startswith("DELETE") for sql in db.committed)
