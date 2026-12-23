"""Ownership guard for writing classification results of background jobs.

A background job may only store a classification snapshot for an item while
it still owns that item: when a user starts a newer job for the same item,
the older job is superseded and its late result must be dropped. Checking
ownership and then writing in two separate steps leaves a window in which a
newer job can take over (finding #60, CWE-362/367).

``JobOwnershipGuard`` carries what a UI-state store needs to make the check
and the write one step:

- HANA job store: the qualified ownership table. The HANA UI-state store
  locks the ownership row with ``SELECT ... FOR UPDATE`` in the same
  transaction as the snapshot insert, so a concurrent supersede (which
  deletes that row) waits until the snapshot is committed or rolled back.
- In-memory job store: its lock and an ownership check that must be called
  while holding that lock, so supersede cannot interleave.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass(frozen=True)
class JobOwnershipGuard:
    """Describe how to check that ``job_id`` still owns an item.

    Attributes:
        job_id: The job whose result is about to be stored.
        is_owned: ``(item_id, dataset_scope) -> bool``. For the in-memory store
            it must be called while ``lock`` is held.
        ownership_table_sql: Quoted, schema-qualified HANA ownership table
            (columns ``ITEM_ID``, ``DATASET_SCOPE``, ``JOB_ID``), or ``None``
            when ownership is not stored in HANA.
        lock: Context manager held around the check and the write when
            ownership lives in process memory; ``None`` for HANA.
    """

    job_id: str
    is_owned: Callable[[str, str], bool] = field(repr=False)
    ownership_table_sql: Optional[str] = None
    lock: Optional[AbstractContextManager] = field(default=None, repr=False)

    def held(self) -> AbstractContextManager:
        """Return the lock to hold during check and write (or a no-op)."""
        return self.lock if self.lock is not None else nullcontext()
