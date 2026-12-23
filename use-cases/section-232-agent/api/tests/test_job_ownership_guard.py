"""Tests for ownership-guarded classification snapshot writes (finding #60).

A background job must not store a snapshot for an item once a newer job has
taken the item over, and the ownership check and the write must be one step.

Run:
    pytest tests/test_job_ownership_guard.py -v
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from test_section_232_ruleset_follow_up import _SQLiteHANAConnection

from app.models.metal_composition import MetalCompositionResponse
from app.services.metal_composition.classification_jobs import (
    ClassificationJobItemSeed,
    InMemoryClassificationJobStore,
)
from app.services.metal_composition.config import MetalCompositionSettings
from app.services.metal_composition.job_ownership import JobOwnershipGuard
from app.services.metal_composition.ui_state import (
    InMemoryMetalCompositionUIStateStore,
    MetalCompositionUIStateStore,
)

ITEM = ("mm:1", "mm")
RESULT = MetalCompositionResponse(status="failed", product_code="PC-1", error="synthetic")


def _submit(store: InMemoryClassificationJobStore) -> str:
    """Submit a one-item job for ``ITEM`` and return its id."""
    job = store.submit_job(
        job_type="batch",
        items=[ClassificationJobItemSeed(item_id=ITEM[0], dataset_scope=ITEM[1], position=0)],
    )
    return job.job_id


def test_in_memory_superseded_job_cannot_store_snapshot():
    jobs = InMemoryClassificationJobStore()
    ui_state = InMemoryMetalCompositionUIStateStore()
    old_job = _submit(jobs)
    jobs.supersede_active_items([ITEM])
    new_job = _submit(jobs)

    stale = ui_state.save_classification_snapshot(
        ITEM[0], dataset_scope=ITEM[1], result=RESULT, owner_guard=jobs.ownership_guard(old_job)
    )
    fresh = ui_state.save_classification_snapshot(
        ITEM[0], dataset_scope=ITEM[1], result=RESULT, owner_guard=jobs.ownership_guard(new_job)
    )

    assert stale is None
    assert fresh is not None
    assert ui_state.get_classification_snapshot(ITEM[0], dataset_scope=ITEM[1]) is not None


def test_in_memory_guard_holds_the_job_store_lock_during_the_write():
    jobs = InMemoryClassificationJobStore()
    job_id = _submit(jobs)
    observed = {}

    def is_owned(item_id, dataset_scope):
        """Record whether supersede could run now (it needs the same lock)."""
        observed["lock_free"] = jobs._lock.acquire(blocking=False)
        if observed["lock_free"]:
            jobs._lock.release()
        return True

    guard = JobOwnershipGuard(job_id=job_id, is_owned=is_owned, lock=jobs._lock)
    InMemoryMetalCompositionUIStateStore().save_classification_snapshot(
        ITEM[0], dataset_scope=ITEM[1], result=RESULT, owner_guard=guard
    )

    assert observed["lock_free"] is False


class _RecordingSQLiteConnection(_SQLiteHANAConnection):
    """SQLite stand-in that accepts and records HANA ``FOR UPDATE`` reads."""

    def __init__(self) -> None:
        super().__init__()
        self.locked_reads: list[int] = []

    @contextmanager
    def cursor(self):
        """Yield a cursor that strips ``FOR UPDATE`` (unknown to SQLite)."""
        outer = self

        with super().cursor() as raw:

            class _Cursor:
                def execute(self, sql, params=None):
                    if "FOR UPDATE" in sql:
                        outer.locked_reads.append(outer._transaction_depth)
                        sql = sql.replace("FOR UPDATE", "")
                    return raw.execute(sql, params or [])

                def __getattr__(self, name):
                    return getattr(raw, name)

            yield _Cursor()


def _hana_stores():
    """Return (connection, UI-state store) with an ownership table owned by job-new."""
    connection = _RecordingSQLiteConnection()
    settings = MetalCompositionSettings(workbook_path=Path("/tmp/unused.xlsb"), api_env_path=Path("/tmp/api.env"))
    store = MetalCompositionUIStateStore(settings, connection=connection)
    connection._connection.execute(
        'CREATE TABLE "OWNERSHIP" ("ITEM_ID" TEXT, "DATASET_SCOPE" TEXT, "JOB_ID" TEXT)'
    )
    connection._connection.execute(
        'INSERT INTO "OWNERSHIP" VALUES (?, ?, ?)', [ITEM[0], ITEM[1], "job-new"]
    )
    connection._connection.commit()
    return connection, store, settings.ui_state_classification_history_table


def _guard(job_id: str) -> JobOwnershipGuard:
    return JobOwnershipGuard(
        job_id=job_id, is_owned=lambda *_: False, ownership_table_sql='"OWNERSHIP"'
    )


def test_hana_superseded_job_writes_nothing():
    connection, store, table = _hana_stores()

    snapshot = store.save_classification_snapshot(
        ITEM[0], dataset_scope=ITEM[1], result=RESULT, owner_guard=_guard("job-old")
    )

    assert snapshot is None
    count = connection._connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
    assert count == 0


def test_hana_owner_check_runs_locked_inside_the_insert_transaction():
    connection, store, table = _hana_stores()

    snapshot = store.save_classification_snapshot(
        ITEM[0], dataset_scope=ITEM[1], result=RESULT, owner_guard=_guard("job-new")
    )

    assert snapshot is not None
    # One FOR UPDATE read, issued while the transaction was open.
    assert connection.locked_reads == [1]
    count = connection._connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
    assert count == 1
