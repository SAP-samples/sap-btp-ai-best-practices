"""Persistence helpers for UI document assignments and saved classification state."""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from app.models.metal_composition import (
    MetalCompositionAppSettings,
    MetalCompositionResponse,
)
from app.utils.hana import HANAConnection

from .config import MetalCompositionSettings
from .job_ownership import JobOwnershipGuard
from .limits import get_resource_limits
from .persistence_common import (
    ensure_index,
    fetch_rows,
    qualified_table as _qualified_table,
)
from .timing import utc_now_iso


class DocumentAssignmentLimitError(ValueError):
    """Raised when appending a document would exceed the per-item maximum."""


@dataclass(frozen=True)
class StoredDocumentReference:
    source: str
    relative_path: str


@dataclass(frozen=True)
class PersistedClassificationSnapshot:
    item_id: str
    dataset_scope: str
    payload: MetalCompositionResponse
    status: str
    last_classified_at: str
    agent_outputs_json: Optional[str] = None
    timing_json: Optional[str] = None


@dataclass(frozen=True)
class PersistedAppSettings:
    use_material_master_metal_composition: bool = True
    updated_at: Optional[str] = None

    def to_model(self) -> MetalCompositionAppSettings:
        return MetalCompositionAppSettings(
            use_material_master_metal_composition=bool(self.use_material_master_metal_composition),
            updated_at=self.updated_at,
        )


class InMemoryMetalCompositionUIStateStore:
    """Test double that preserves the HANA store semantics in memory."""

    def __init__(self) -> None:
        self._document_history: List[tuple[str, str, str, str, List[StoredDocumentReference]]] = []
        self._classification_history: List[PersistedClassificationSnapshot] = []
        self._app_settings = PersistedAppSettings()
        # Serializes read-modify-write of one item's assignments.
        self._assignment_lock = threading.Lock()

    def append_document_assignment(
        self,
        item_id: str,
        *,
        dataset_scope: str,
        document_ref: StoredDocumentReference,
        max_documents: int,
    ) -> List[StoredDocumentReference]:
        """Add one document to the item's assignments in a single locked step.

        Returns the assignments after the append (unchanged when the document
        is already assigned). Raises ``DocumentAssignmentLimitError`` when the
        item already has ``max_documents`` documents.
        """
        with self._assignment_lock:
            current = self.get_document_assignments(item_id, dataset_scope=dataset_scope)
            if document_ref in current:
                return current
            if len(current) >= max_documents:
                raise DocumentAssignmentLimitError(
                    f"At most {max_documents} documents can be assigned to one item."
                )
            return self.replace_document_assignments(
                item_id, dataset_scope=dataset_scope, document_refs=[*current, document_ref]
            )

    def replace_document_assignments(
        self,
        item_id: str,
        *,
        dataset_scope: str,
        document_refs: Sequence[StoredDocumentReference],
    ) -> List[StoredDocumentReference]:
        self._document_history.append(
            (
                item_id,
                dataset_scope,
                str(uuid.uuid4()),
                utc_now_iso(),
                list(document_refs),
            )
        )
        return list(document_refs)

    def get_document_assignments(self, item_id: str, *, dataset_scope: str) -> List[StoredDocumentReference]:
        for stored_item_id, stored_scope, _revision_id, _updated_at, refs in reversed(self._document_history):
            if stored_item_id == item_id and stored_scope == dataset_scope:
                return list(refs)
        return []

    def get_document_assignment_map(
        self,
        keys: Iterable[tuple[str, str]],
    ) -> Dict[tuple[str, str], List[StoredDocumentReference]]:
        return {
            key: self.get_document_assignments(key[0], dataset_scope=key[1])
            for key in list(keys)
        }

    def get_document_assignment_keys(self) -> Set[Tuple[str, str]]:
        keys: Set[Tuple[str, str]] = set()
        cleared: Set[Tuple[str, str]] = set()
        for item_id, dataset_scope, _revision_id, _updated_at, refs in reversed(self._document_history):
            key = (item_id, dataset_scope)
            if key in keys or key in cleared:
                continue
            if refs:
                keys.add(key)
            else:
                cleared.add(key)
        return keys

    def save_classification_snapshot(
        self,
        item_id: str,
        *,
        dataset_scope: str,
        result: MetalCompositionResponse,
        last_classified_at: Optional[str] = None,
        owner_guard: Optional[JobOwnershipGuard] = None,
    ) -> Optional[PersistedClassificationSnapshot]:
        """Append a classification snapshot to the in-memory history.

        Inputs: item key, classification result, optional timestamp and an
        optional ownership guard of the background job that produced it.
        With a guard, the ownership check and the append run while the job
        store's lock is held. Returns the stored snapshot, or ``None`` when
        the job no longer owns the item.
        """
        if owner_guard is not None:
            with owner_guard.held():
                if not owner_guard.is_owned(item_id, dataset_scope):
                    return None
                return self._append_snapshot(item_id, dataset_scope, result, last_classified_at)
        return self._append_snapshot(item_id, dataset_scope, result, last_classified_at)

    def _append_snapshot(
        self,
        item_id: str,
        dataset_scope: str,
        result: MetalCompositionResponse,
        last_classified_at: Optional[str],
    ) -> PersistedClassificationSnapshot:
        """Build the snapshot record and append it; returns the record."""
        payload_dict = result.model_dump(mode="json")
        snapshot = PersistedClassificationSnapshot(
            item_id=item_id,
            dataset_scope=dataset_scope,
            payload=result,
            status=result.status,
            last_classified_at=last_classified_at or utc_now_iso(),
            agent_outputs_json=(
                json.dumps(payload_dict.get("agent_outputs"), sort_keys=True)
                if payload_dict.get("agent_outputs") is not None
                else None
            ),
            timing_json=json.dumps(payload_dict.get("timing") or {}, sort_keys=True),
        )
        self._classification_history.append(snapshot)
        return snapshot

    def get_classification_snapshot(
        self,
        item_id: str,
        *,
        dataset_scope: str,
    ) -> Optional[PersistedClassificationSnapshot]:
        for snapshot in reversed(self._classification_history):
            if snapshot.item_id == item_id and snapshot.dataset_scope == dataset_scope:
                return snapshot
        return None

    def get_classification_snapshot_map(
        self,
        keys: Iterable[tuple[str, str]],
    ) -> Dict[tuple[str, str], PersistedClassificationSnapshot]:
        return {
            key: snapshot
            for key in list(keys)
            if (snapshot := self.get_classification_snapshot(key[0], dataset_scope=key[1])) is not None
        }

    def get_classification_snapshot_keys(self) -> Set[Tuple[str, str]]:
        keys: Set[Tuple[str, str]] = set()
        for snapshot in reversed(self._classification_history):
            keys.add((snapshot.item_id, snapshot.dataset_scope))
        return keys

    def get_classification_stats(self) -> tuple[int, Optional[str]]:
        if not self._classification_history:
            return 0, None
        latest_snapshot_by_key: Dict[Tuple[str, str], PersistedClassificationSnapshot] = {}
        for snapshot in reversed(self._classification_history):
            latest_snapshot_by_key.setdefault((snapshot.item_id, snapshot.dataset_scope), snapshot)
        latest_classified_at = max(
            (snapshot.last_classified_at for snapshot in latest_snapshot_by_key.values()),
            default=None,
        )
        return len(latest_snapshot_by_key), latest_classified_at

    def clear_classification_snapshots(self) -> int:
        count, _latest_classified_at = self.get_classification_stats()
        self._classification_history = []
        return count

    def get_app_settings(self) -> PersistedAppSettings:
        return self._app_settings

    def update_app_settings(
        self,
        *,
        use_material_master_metal_composition: bool,
    ) -> PersistedAppSettings:
        self._app_settings = PersistedAppSettings(
            use_material_master_metal_composition=bool(use_material_master_metal_composition),
            updated_at=utc_now_iso(),
        )
        return self._app_settings

class MetalCompositionUIStateStore:
    """Persist UI state in SAP HANA with append-only history."""

    def __init__(
        self,
        settings: MetalCompositionSettings,
        *,
        connection: Optional[HANAConnection] = None,
    ) -> None:
        self.settings = settings
        self.connection = connection or HANAConnection()
        self.schema = settings.ui_state_hana_schema or settings.hana_schema or None
        self.document_assignments_table = settings.ui_state_document_assignments_table
        self.app_settings_table = settings.ui_state_app_settings_table
        self.classification_history_table = settings.ui_state_classification_history_table
        # Serializes assignment read-modify-write within this process; the
        # row locks below cover other app instances.
        self._assignment_lock = threading.Lock()
        self._initialize()

    def _initialize(self) -> None:
        if not self.connection.table_exists(self.document_assignments_table, schema=self.schema):
            self.connection.execute(
                f"""
                CREATE COLUMN TABLE {_qualified_table(self.document_assignments_table, self.schema)} (
                    "ENTRY_ID" NVARCHAR(36) PRIMARY KEY,
                    "REVISION_ID" NVARCHAR(36) NOT NULL,
                    "ITEM_ID" NVARCHAR(255) NOT NULL,
                    "DATASET_SCOPE" NVARCHAR(255) NOT NULL,
                    "DOCUMENT_SOURCE" NVARCHAR(32),
                    "DOCUMENT_RELATIVE_PATH" NVARCHAR(5000),
                    "POSITION" INTEGER,
                    "IS_CLEARED" SMALLINT NOT NULL,
                    "UPDATED_AT" NVARCHAR(64) NOT NULL
                )
                """
            )
            ensure_index(
                self.connection,
                self.document_assignments_table,
                schema=self.schema,
                columns=("ITEM_ID", "DATASET_SCOPE"),
            )

        if not self.connection.table_exists(self.app_settings_table, schema=self.schema):
            self.connection.execute(
                f"""
                CREATE COLUMN TABLE {_qualified_table(self.app_settings_table, self.schema)} (
                    "SETTINGS_ID" NVARCHAR(64) PRIMARY KEY,
                    "USE_MATERIAL_MASTER_METAL_COMPOSITION" SMALLINT NOT NULL,
                    "UPDATED_AT" NVARCHAR(64) NOT NULL
                )
                """
            )

        if not self.connection.table_exists(self.classification_history_table, schema=self.schema):
            self.connection.execute(
                f"""
                CREATE COLUMN TABLE {_qualified_table(self.classification_history_table, self.schema)} (
                    "HISTORY_ID" NVARCHAR(36) PRIMARY KEY,
                    "ITEM_ID" NVARCHAR(255) NOT NULL,
                    "DATASET_SCOPE" NVARCHAR(255) NOT NULL,
                    "PAYLOAD_JSON" NCLOB NOT NULL,
                    "AGENT_OUTPUTS_JSON" NCLOB,
                    "TIMING_JSON" NCLOB,
                    "STATUS" NVARCHAR(64) NOT NULL,
                    "LAST_CLASSIFIED_AT" NVARCHAR(64) NOT NULL,
                    "RECORDED_AT" NVARCHAR(64) NOT NULL
                )
                """
            )
            ensure_index(
                self.connection,
                self.classification_history_table,
                schema=self.schema,
                columns=("ITEM_ID", "DATASET_SCOPE"),
            )

    def _fetch_rows(self, sql: str, params: Sequence[object] | None = None) -> List[Dict[str, object]]:
        return fetch_rows(self.connection, sql, params)

    def replace_document_assignments(
        self,
        item_id: str,
        *,
        dataset_scope: str,
        document_refs: Sequence[StoredDocumentReference],
    ) -> List[StoredDocumentReference]:
        """Replace the item's assignments with ``document_refs``.

        The new revision is inserted and older revisions are deleted in one
        transaction, so readers never see the item without assignments.
        Returns the stored assignments.
        """
        with self.connection.transaction():
            self._write_assignment_revision(item_id, dataset_scope, document_refs)
        return self.get_document_assignments(item_id, dataset_scope=dataset_scope)

    def append_document_assignment(
        self,
        item_id: str,
        *,
        dataset_scope: str,
        document_ref: StoredDocumentReference,
        max_documents: int,
    ) -> List[StoredDocumentReference]:
        """Add one document to the item's assignments in a single transaction.

        The item's current assignment rows are read ``FOR UPDATE``, so a
        second upload for the same item (in this or another app instance)
        waits instead of writing a revision that drops this document
        (finding #70). Returns the assignments after the append. Raises
        ``DocumentAssignmentLimitError`` when the item already has
        ``max_documents`` documents.
        """
        with self._assignment_lock, self.connection.transaction():
            self._fetch_rows(
                f"""
                SELECT "ENTRY_ID"
                FROM {_qualified_table(self.document_assignments_table, self.schema)}
                WHERE "ITEM_ID" = ? AND "DATASET_SCOPE" = ?
                FOR UPDATE
                """,
                [item_id, dataset_scope],
            )
            current = self.get_document_assignments(item_id, dataset_scope=dataset_scope)
            if document_ref not in current:
                if len(current) >= max_documents:
                    raise DocumentAssignmentLimitError(
                        f"At most {max_documents} documents can be assigned to one item."
                    )
                self._write_assignment_revision(item_id, dataset_scope, [*current, document_ref])
        return self.get_document_assignments(item_id, dataset_scope=dataset_scope)

    def _write_assignment_revision(
        self,
        item_id: str,
        dataset_scope: str,
        document_refs: Sequence[StoredDocumentReference],
    ) -> None:
        """Insert a new assignment revision and delete the older ones.

        An empty ``document_refs`` writes a "cleared" marker row. Must run
        inside ``self.connection.transaction()``.
        """
        updated_at = utc_now_iso()
        revision_id = str(uuid.uuid4())
        rows: List[List[object]] = []
        if document_refs:
            for position, document_ref in enumerate(document_refs):
                rows.append(
                    [
                        str(uuid.uuid4()),
                        revision_id,
                        item_id,
                        dataset_scope,
                        document_ref.source,
                        document_ref.relative_path,
                        position,
                        0,
                        updated_at,
                    ]
                )
        else:
            rows.append(
                [
                    str(uuid.uuid4()),
                    revision_id,
                    item_id,
                    dataset_scope,
                    None,
                    None,
                    0,
                    1,
                    updated_at,
                ]
            )

        self.connection.executemany(
            f"""
            INSERT INTO {_qualified_table(self.document_assignments_table, self.schema)} (
                "ENTRY_ID", "REVISION_ID", "ITEM_ID", "DATASET_SCOPE", "DOCUMENT_SOURCE",
                "DOCUMENT_RELATIVE_PATH", "POSITION", "IS_CLEARED", "UPDATED_AT"
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        # Only the latest revision is read; drop older ones so the table stays bounded.
        self.connection.execute(
            f"""
            DELETE FROM {_qualified_table(self.document_assignments_table, self.schema)}
            WHERE "ITEM_ID" = ? AND "DATASET_SCOPE" = ? AND "REVISION_ID" <> ?
            """,
            [item_id, dataset_scope, revision_id],
        )

    def get_document_assignments(self, item_id: str, *, dataset_scope: str) -> List[StoredDocumentReference]:
        rows = self._fetch_rows(
            f"""
            SELECT "REVISION_ID", "DOCUMENT_SOURCE", "DOCUMENT_RELATIVE_PATH", "POSITION", "IS_CLEARED"
            FROM {_qualified_table(self.document_assignments_table, self.schema)}
            WHERE "ITEM_ID" = ? AND "DATASET_SCOPE" = ?
            ORDER BY "UPDATED_AT" DESC, "REVISION_ID" DESC, "POSITION" ASC, "ENTRY_ID" ASC
            """,
            [item_id, dataset_scope],
        )
        return self._extract_latest_document_refs(rows)

    def get_document_assignment_map(
        self,
        keys: Iterable[tuple[str, str]],
    ) -> Dict[tuple[str, str], List[StoredDocumentReference]]:
        key_list = list(keys)
        if not key_list:
            return {}

        clauses = " OR ".join('("ITEM_ID" = ? AND "DATASET_SCOPE" = ?)' for _ in key_list)
        params: List[str] = []
        for item_id, dataset_scope in key_list:
            params.extend((item_id, dataset_scope))

        rows = self._fetch_rows(
            f"""
            SELECT "ITEM_ID", "DATASET_SCOPE", "REVISION_ID", "DOCUMENT_SOURCE",
                   "DOCUMENT_RELATIVE_PATH", "POSITION", "IS_CLEARED"
            FROM {_qualified_table(self.document_assignments_table, self.schema)}
            WHERE {clauses}
            ORDER BY "ITEM_ID" ASC, "DATASET_SCOPE" ASC, "UPDATED_AT" DESC, "REVISION_ID" DESC,
                     "POSITION" ASC, "ENTRY_ID" ASC
            """,
            params,
        )

        assignment_map: Dict[tuple[str, str], List[StoredDocumentReference]] = {
            (item_id, dataset_scope): []
            for item_id, dataset_scope in key_list
        }
        active_revisions: Dict[tuple[str, str], str] = {}
        cleared_keys: Set[tuple[str, str]] = set()
        for row in rows:
            key = (str(row["item_id"]), str(row["dataset_scope"]))
            revision_id = str(row["revision_id"])
            if key in cleared_keys:
                continue
            if key not in active_revisions:
                active_revisions[key] = revision_id
                if int(row["is_cleared"] or 0):
                    cleared_keys.add(key)
                    assignment_map[key] = []
                    continue
            if active_revisions[key] != revision_id:
                continue
            assignment = self._row_to_document_ref(row)
            if assignment is not None:
                assignment_map[key].append(assignment)
        return assignment_map

    def get_document_assignment_keys(self) -> Set[Tuple[str, str]]:
        rows = self._fetch_rows(
            f"""
            SELECT "ITEM_ID", "DATASET_SCOPE", "REVISION_ID", "IS_CLEARED"
            FROM {_qualified_table(self.document_assignments_table, self.schema)}
            ORDER BY "ITEM_ID" ASC, "DATASET_SCOPE" ASC, "UPDATED_AT" DESC, "REVISION_ID" DESC, "ENTRY_ID" ASC
            """
        )
        keys: Set[Tuple[str, str]] = set()
        processed: Set[Tuple[str, str]] = set()
        for row in rows:
            key = (str(row["item_id"]), str(row["dataset_scope"]))
            if key in processed:
                continue
            processed.add(key)
            if int(row["is_cleared"] or 0) == 0:
                keys.add(key)
        return keys

    def get_app_settings(self) -> PersistedAppSettings:
        rows = self._fetch_rows(
            f"""
            SELECT "USE_MATERIAL_MASTER_METAL_COMPOSITION", "UPDATED_AT"
            FROM {_qualified_table(self.app_settings_table, self.schema)}
            WHERE "SETTINGS_ID" = ?
            """,
            ["global"],
        )
        if not rows:
            return PersistedAppSettings()
        return self._row_to_app_settings(rows[0])

    def update_app_settings(
        self,
        *,
        use_material_master_metal_composition: bool,
    ) -> PersistedAppSettings:
        now = utc_now_iso()
        self.connection.execute(
            f"""
            UPSERT {_qualified_table(self.app_settings_table, self.schema)} (
                "SETTINGS_ID", "USE_MATERIAL_MASTER_METAL_COMPOSITION", "UPDATED_AT"
            ) VALUES (?, ?, ?) WITH PRIMARY KEY
            """,
            [
                "global",
                1 if use_material_master_metal_composition else 0,
                now,
            ],
        )
        return PersistedAppSettings(
            use_material_master_metal_composition=bool(use_material_master_metal_composition),
            updated_at=now,
        )

    def save_classification_snapshot(
        self,
        item_id: str,
        *,
        dataset_scope: str,
        result: MetalCompositionResponse,
        last_classified_at: Optional[str] = None,
        owner_guard: Optional[JobOwnershipGuard] = None,
    ) -> Optional[PersistedClassificationSnapshot]:
        """Insert a classification snapshot into the HANA history table.

        Inputs: item key, classification result, optional timestamp and an
        optional ownership guard of the background job that produced it.

        With a guard, the ownership row is read ``FOR UPDATE`` in the same
        transaction as the insert and the pruning of old snapshots. A newer
        job that supersedes this one deletes that row, so it waits for this
        transaction; and if the newer job got there first, the row names the
        other job and nothing is written.

        Returns the latest snapshot after the insert, or ``None`` when the
        job no longer owns the item.
        """
        classified_at = last_classified_at or utc_now_iso()
        payload_dict = result.model_dump(mode="json")
        payload_json = json.dumps(payload_dict, sort_keys=True)
        agent_outputs_json = (
            json.dumps(payload_dict.get("agent_outputs"), sort_keys=True)
            if payload_dict.get("agent_outputs") is not None
            else None
        )
        timing_json = json.dumps(payload_dict.get("timing") or {}, sort_keys=True)
        with self.connection.transaction():
            if owner_guard is not None and not self._lock_ownership(owner_guard, item_id, dataset_scope):
                return None
            self._insert_snapshot_row(
                item_id,
                dataset_scope,
                [payload_json, agent_outputs_json, timing_json, result.status, classified_at],
            )
            self._prune_classification_history(item_id, dataset_scope=dataset_scope)
        snapshot = self.get_classification_snapshot(item_id, dataset_scope=dataset_scope)
        if snapshot is None:
            raise RuntimeError(f"Unable to load classification snapshot for {item_id}")
        return snapshot

    def _lock_ownership(self, owner_guard: JobOwnershipGuard, item_id: str, dataset_scope: str) -> bool:
        """Lock the item's ownership row and return whether the guard's job owns it.

        Must run inside ``self.connection.transaction()``. Without a HANA
        ownership table (in-memory job store) it falls back to the guard's
        own check under its lock, which is not atomic with this insert.
        """
        if owner_guard.ownership_table_sql is None:
            with owner_guard.held():
                return owner_guard.is_owned(item_id, dataset_scope)
        rows = self._fetch_rows(
            f"""
            SELECT "JOB_ID"
            FROM {owner_guard.ownership_table_sql}
            WHERE "ITEM_ID" = ? AND "DATASET_SCOPE" = ?
            FOR UPDATE
            """,
            [item_id, dataset_scope],
        )
        return bool(rows) and str(rows[0]["job_id"]) == owner_guard.job_id

    def _insert_snapshot_row(self, item_id: str, dataset_scope: str, values: List[object]) -> None:
        """Insert one history row.

        ``values`` holds payload JSON, agent outputs JSON, timing JSON, status
        and the classification timestamp, in that order.
        """
        payload_json, agent_outputs_json, timing_json, status, classified_at = values
        self.connection.execute(
            f"""
            INSERT INTO {_qualified_table(self.classification_history_table, self.schema)} (
                "HISTORY_ID", "ITEM_ID", "DATASET_SCOPE", "PAYLOAD_JSON", "AGENT_OUTPUTS_JSON",
                "TIMING_JSON", "STATUS", "LAST_CLASSIFIED_AT", "RECORDED_AT"
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                str(uuid.uuid4()),
                item_id,
                dataset_scope,
                payload_json,
                agent_outputs_json,
                timing_json,
                status,
                classified_at,
                utc_now_iso(),
            ],
        )

    def _prune_classification_history(self, item_id: str, *, dataset_scope: str) -> None:
        """Keep only the newest ``classification_history_keep`` snapshots of one item.

        Only the latest snapshot is ever read, so older rows (each holding a
        large PAYLOAD_JSON) would otherwise grow without bound and slow down
        every item detail and save.

        Args:
            item_id: Item id.
            dataset_scope: Dataset scope of the item.
        """
        keep = get_resource_limits().classification_history_keep
        rows = self._fetch_rows(
            f"""
            SELECT "HISTORY_ID"
            FROM {_qualified_table(self.classification_history_table, self.schema)}
            WHERE "ITEM_ID" = ? AND "DATASET_SCOPE" = ?
            ORDER BY "LAST_CLASSIFIED_AT" DESC, "RECORDED_AT" DESC, "HISTORY_ID" DESC
            """,
            [item_id, dataset_scope],
        )
        stale_ids = [str(row["history_id"]) for row in rows[keep:]]
        if not stale_ids:
            return
        placeholders = ", ".join("?" for _ in stale_ids)
        self.connection.execute(
            f"""
            DELETE FROM {_qualified_table(self.classification_history_table, self.schema)}
            WHERE "ITEM_ID" = ? AND "DATASET_SCOPE" = ? AND "HISTORY_ID" IN ({placeholders})
            """,
            [item_id, dataset_scope, *stale_ids],
        )

    def get_classification_snapshot(
        self,
        item_id: str,
        *,
        dataset_scope: str,
    ) -> Optional[PersistedClassificationSnapshot]:
        rows = self._fetch_rows(
            f"""
            SELECT "ITEM_ID", "DATASET_SCOPE", "PAYLOAD_JSON", "AGENT_OUTPUTS_JSON",
                   "TIMING_JSON", "STATUS", "LAST_CLASSIFIED_AT"
            FROM {_qualified_table(self.classification_history_table, self.schema)}
            WHERE "ITEM_ID" = ? AND "DATASET_SCOPE" = ?
            ORDER BY "LAST_CLASSIFIED_AT" DESC, "RECORDED_AT" DESC, "HISTORY_ID" DESC
            LIMIT 1
            """,
            [item_id, dataset_scope],
        )
        if not rows:
            return None
        return self._row_to_snapshot(rows[0])

    def get_classification_snapshot_map(
        self,
        keys: Iterable[tuple[str, str]],
    ) -> Dict[tuple[str, str], PersistedClassificationSnapshot]:
        key_list = list(keys)
        if not key_list:
            return {}

        clauses = " OR ".join('("ITEM_ID" = ? AND "DATASET_SCOPE" = ?)' for _ in key_list)
        params: List[str] = []
        for item_id, dataset_scope in key_list:
            params.extend((item_id, dataset_scope))

        rows = self._fetch_rows(
            f"""
            SELECT "ITEM_ID", "DATASET_SCOPE", "PAYLOAD_JSON", "AGENT_OUTPUTS_JSON",
                   "TIMING_JSON", "STATUS", "LAST_CLASSIFIED_AT"
            FROM {_qualified_table(self.classification_history_table, self.schema)}
            WHERE {clauses}
            ORDER BY "ITEM_ID" ASC, "DATASET_SCOPE" ASC, "LAST_CLASSIFIED_AT" DESC,
                     "RECORDED_AT" DESC, "HISTORY_ID" DESC
            """,
            params,
        )

        snapshot_map: Dict[tuple[str, str], PersistedClassificationSnapshot] = {}
        for row in rows:
            key = (str(row["item_id"]), str(row["dataset_scope"]))
            if key in snapshot_map:
                continue
            snapshot_map[key] = self._row_to_snapshot(row)
        return snapshot_map

    def get_classification_snapshot_keys(self) -> Set[Tuple[str, str]]:
        rows = self._fetch_rows(
            f"""
            SELECT DISTINCT "ITEM_ID", "DATASET_SCOPE"
            FROM {_qualified_table(self.classification_history_table, self.schema)}
            """
        )
        return {(str(row["item_id"]), str(row["dataset_scope"])) for row in rows}

    def get_classification_stats(self) -> tuple[int, Optional[str]]:
        rows = self._fetch_rows(
            f"""
            SELECT COUNT(*) AS "saved_classification_count", MAX("LAST_CLASSIFIED_AT") AS "latest_classified_at"
            FROM (
                SELECT "ITEM_ID", "DATASET_SCOPE", MAX("LAST_CLASSIFIED_AT") AS "LAST_CLASSIFIED_AT"
                FROM {_qualified_table(self.classification_history_table, self.schema)}
                GROUP BY "ITEM_ID", "DATASET_SCOPE"
            )
            """
        )
        if not rows:
            return 0, None
        row = rows[0]
        return int(row["saved_classification_count"] or 0), (
            None if row["latest_classified_at"] is None else str(row["latest_classified_at"])
        )

    def clear_classification_snapshots(self) -> int:
        count, _latest_classified_at = self.get_classification_stats()
        if count <= 0:
            return 0
        self.connection.execute(
            f'DELETE FROM {_qualified_table(self.classification_history_table, self.schema)}'
        )
        return count

    @staticmethod
    def _extract_latest_document_refs(rows: Sequence[Dict[str, object]]) -> List[StoredDocumentReference]:
        if not rows:
            return []
        revision_id = str(rows[0]["revision_id"])
        if int(rows[0]["is_cleared"] or 0):
            return []
        refs: List[StoredDocumentReference] = []
        for row in rows:
            if str(row["revision_id"]) != revision_id:
                break
            assignment = MetalCompositionUIStateStore._row_to_document_ref(row)
            if assignment is not None:
                refs.append(assignment)
        return refs

    @staticmethod
    def _row_to_app_settings(row: Dict[str, object]) -> PersistedAppSettings:
        return PersistedAppSettings(
            use_material_master_metal_composition=bool(int(row.get("use_material_master_metal_composition") or 0)),
            updated_at=(None if row.get("updated_at") is None else str(row["updated_at"])),
        )

    @staticmethod
    def _row_to_document_ref(row: Dict[str, object]) -> Optional[StoredDocumentReference]:
        source = row.get("document_source")
        relative_path = row.get("document_relative_path")
        if source is None or relative_path is None:
            return None
        return StoredDocumentReference(
            source=str(source),
            relative_path=str(relative_path),
        )

    @staticmethod
    def _row_to_snapshot(row: Dict[str, object]) -> PersistedClassificationSnapshot:
        return PersistedClassificationSnapshot(
            item_id=str(row["item_id"]),
            dataset_scope=str(row["dataset_scope"]),
            payload=MetalCompositionResponse.model_validate_json(str(row["payload_json"])),
            status=str(row["status"]),
            last_classified_at=str(row["last_classified_at"]),
            agent_outputs_json=(
                None if row.get("agent_outputs_json") is None else str(row["agent_outputs_json"])
            ),
            timing_json=(None if row.get("timing_json") is None else str(row["timing_json"])),
        )
