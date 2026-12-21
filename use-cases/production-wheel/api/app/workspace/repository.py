"""Transactional HANA repository; MemoryRepository is a deterministic test double.

Analytical rows occupy registered relational tables. JSON is confined to entity
configuration, nested evidence, and artifacts, never used as the query data model.
"""

from __future__ import annotations
import copy
import hashlib
import json
import os
import queue
import re
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .models import INPUT_VIEWS, RESULT_VIEWS

CATALOG = json.loads(Path(__file__).with_name("columns.json").read_text())
KINDS = {
    "ai_settings": "AI_SETTINGS",
    "profiles": "PLANT_PROFILES",
    "constraint_code_jobs": "CONSTRAINT_CODE_JOBS",
    "datasets": "DATASETS",
    "drafts": "RUN_DRAFTS",
    "runs": "RUNS",
    "contexts": "CONTEXTS",
}
PREFIX = "PRODUCTION_WHEEL_"
STORAGE_VIEWS = INPUT_VIEWS | RESULT_VIEWS | {"plant_profile_matrix", "sap_policy_rules"}


def identifier(name: str) -> str:
    """Quote an application-owned SQL identifier after strict validation."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
        raise ValueError("invalid column identifier")
    return '"' + name.upper() + '"'


def connect_hana():
    """Open a HANA connection with a millisecond connection timeout.

    Queries resolve against ``HANA_SCHEMA`` when set (e.g. an admin login
    working in an application schema), otherwise the login user's own schema.
    """
    from dotenv import load_dotenv
    from hdbcli import dbapi

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    return dbapi.connect(
        address=os.environ["HANA_ADDRESS"],
        port=int(os.getenv("HANA_PORT", "443")),
        user=os.environ["HANA_USER"],
        password=os.environ["HANA_PASSWORD"],
        encrypt=os.getenv("HANA_ENCRYPT", "true").lower() == "true",
        connectTimeout=10000,
        # Empty string keeps the login user's default schema.
        currentSchema=os.getenv("HANA_SCHEMA", ""),
    )


def _json(value: Any) -> str:
    """Serialize configuration and nested evidence deterministically, rejecting NaN."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, default=str, allow_nan=False
    )


def _read_filters(view, filters=None):
    """Validate the finite repository predicate vocabulary and typed point value.

    Only a positive integer point_index on catalogued point-scoped result views
    is accepted. Column names and operators are never taken from caller SQL.
    """
    if view not in STORAGE_VIEWS:
        raise ValueError("unknown analytical view")
    filters = dict(filters or {})
    if set(filters) - {"point_index"}:
        raise ValueError("unsupported repository read filter")
    if "point_index" in filters:
        if view not in RESULT_VIEWS or "point_index" not in CATALOG.get(view, {}):
            raise ValueError("view does not support point_index filtering")
        value = filters["point_index"]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError("point_index filter requires a positive integer")
    return filters


def _matches_read_filters(row, filters):
    """Match memory rows to the same numeric point predicate used by HANA."""
    if not filters:
        return True
    try:
        return float(row.get("point_index")) == filters["point_index"]
    except (TypeError, ValueError):
        return False


class MemoryRepository:
    """In-memory repository used only by unit tests, with rollback and CAS semantics."""

    def __init__(self):
        """Initialize isolated tables, entities, and binary artifacts."""
        self.entities = {}
        self.tables = {}
        self.artifacts = {}
        self.lock = threading.RLock()

    def ensure(self):
        """No setup is required for this test-only repository."""

    @contextmanager
    def transaction(self):
        """Rollback all mutations in a failed transaction."""
        with self.lock:
            old = copy.deepcopy((self.entities, self.tables, self.artifacts))
            try:
                yield self
            except BaseException:
                self.entities, self.tables, self.artifacts = old
                raise

    def insert(self, kind, key, value):
        """Insert a versioned entity, rejecting duplicate identities."""
        with self.lock:
            if (kind, key) in self.entities:
                raise ValueError("duplicate entity")
            self.entities[kind, key] = copy.deepcopy(value)

    def get(self, kind, key):
        """Return a detached entity or raise KeyError for an unknown ID."""
        with self.lock:
            return copy.deepcopy(self.entities[kind, key])

    def lock_entity(self, kind, key):
        """Read while the caller transaction owns the memory repository lock."""
        return self.get(kind, key)

    def list(self, kind, filters=None):
        """List entities matching exact metadata fields, newest first."""
        with self.lock:
            items = [
                copy.deepcopy(v)
                for (k, _), v in self.entities.items()
                if k == kind and all(v.get(f) == x for f, x in (filters or {}).items())
            ]
        return sorted(items, key=lambda x: x.get("created_at", ""), reverse=True)

    def cas(self, kind, key, revision, changes):
        """Atomically patch one entity only when its revision is unchanged."""
        with self.lock:
            value = self.get(kind, key)
            if value.get("revision", 1) != revision:
                raise ValueError("stale revision; reload current state")
            value.update(copy.deepcopy(changes))
            value["revision"] = revision + 1
            self.entities[kind, key] = value
            return copy.deepcopy(value)

    def replace_tables(self, owner_id, tables):
        """Replace a publication's registered relational row collections."""
        for view, rows in tables.items():
            if view not in STORAGE_VIEWS:
                raise ValueError(f"unknown view: {view}")
            self.tables[owner_id, view] = copy.deepcopy(rows)

    def delete_owner(self, kind, key):
        """Permanently delete one entity ID and its owned rows/artifacts; return nothing."""
        with self.transaction():
            self.get(kind, key)
            del self.entities[kind, key]
            self.tables = {k: v for k, v in self.tables.items() if k[0] != key}
            self.artifacts = {k: v for k, v in self.artifacts.items() if k[0] != key}

    def rows(self, owner_id, view, filters=None):
        """Return detached rows after optional point filtering, matching HANA reads."""
        predicates = _read_filters(view, filters)
        with self.lock:
            return copy.deepcopy(
                [
                    row
                    for row in self.tables.get((owner_id, view), [])
                    if _matches_read_filters(row, predicates)
                ]
            )

    def sum_by_point(self, owner_id, view, value_column):
        """Sum a catalogued numeric column grouped by point_index without loading blobs."""
        _read_filters(view, None)
        columns = CATALOG.get(view, {})
        if "point_index" not in columns or value_column not in columns:
            raise ValueError("view does not support point aggregation for that column")
        from production_wheel.extraction.common import as_number

        totals: dict[int, float] = {}
        with self.lock:
            for row in self.tables.get((owner_id, view), []):
                key = int(as_number(row.get("point_index")) or 0)
                totals[key] = totals.get(key, 0.0) + (as_number(row.get(value_column)) or 0.0)
        return totals

    def rows_by_owners(self, owner_ids, view):
        """Read rows for multiple owners in one call, grouped by owner_id."""
        _read_filters(view, None)
        return {oid: self.rows(oid, view) for oid in owner_ids}

    def put_artifact(self, owner_id, name, data):
        """Persist an opaque upload, report, or restart checkpoint."""
        self.artifacts[owner_id, name] = bytes(data)

    def artifact(self, owner_id, name):
        """Read an immutable source or a saved report/checkpoint."""
        return self.artifacts[owner_id, name]


class HanaRepository:
    """HANA storage with per-thread transactions and additive catalog migrations."""

    def __init__(self, connection_factory=connect_hana, *, pool_size: int = 8):
        """Initialize connection factory, optional LIFO connection pool, and thread-local transactions."""
        self.factory = connection_factory
        self.local = threading.local()
        self.lock = threading.RLock()
        self.ready = False
        self.specs = {}
        self._existing_tables: set[str] = set()
        # Pool real HANA connections to avoid a fresh TCP+TLS handshake per query.
        # Keep custom/mock test factories unpooled so unit test assertions stay exact.
        self._pool: queue.LifoQueue | None = (
            queue.LifoQueue(maxsize=max(1, int(pool_size)))
            if connection_factory is connect_hana
            else None
        )

    def _acquire_connection(self):
        """Borrow a live pooled HANA connection or open a fresh one."""
        if self._pool is not None:
            while True:
                try:
                    conn = self._pool.get_nowait()
                except queue.Empty:
                    break
                try:
                    if hasattr(conn, "isconnected") and not conn.isconnected():
                        conn.close()
                        continue
                    return conn
                except Exception:
                    try:
                        conn.close()
                    except Exception:
                        pass
        return self.factory()

    def _release_connection(self, conn, *, healthy: bool) -> None:
        """Return a healthy connection to the pool, or close it if unhealthy/pool full."""
        if healthy and self._pool is not None:
            try:
                if not hasattr(conn, "isconnected") or conn.isconnected():
                    self._pool.put_nowait(conn)
                    return
            except queue.Full:
                pass
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass

    @contextmanager
    def transaction(self):
        """Use one HANA transaction across nested service/repository operations."""
        if getattr(self.local, "connection", None) is not None:
            yield self
            return
        conn = self._acquire_connection()
        conn.setautocommit(False)
        self.local.connection = conn
        healthy = False
        try:
            yield self
            conn.commit()
            healthy = True
        except BaseException:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            self.local.connection = None
            self._release_connection(conn, healthy=healthy)

    @contextmanager
    def cursor(self):
        """Open a cursor in the current or a new transaction and always close it."""
        with self.transaction():
            cursor = self.local.connection.cursor()
            try:
                yield cursor
            finally:
                cursor.close()

    def _ensure_table(self, name, spec, primary, extension_fields=None):
        """Ensure tables, updating spec with existing types only for uncatalogued fields.

        Extension columns may have been created by earlier numeric inference.
        Preserve supported physical types and their values; declared catalog
        fields still require the explicit schema contract.
        """
        with self.lock:
            extension_fields = extension_fields or {}
            if self.specs.get(name) == spec:
                return
            # DDL uses a separate committed connection: HANA DDL must not commit
            # an in-flight dataset/result publication transaction.
            conn = self.factory()
            cur = conn.cursor()
            try:
                cur.execute(
                    "SELECT COLUMN_NAME, DATA_TYPE_NAME, LENGTH FROM SYS.TABLE_COLUMNS WHERE SCHEMA_NAME=CURRENT_SCHEMA AND TABLE_NAME=?",
                    (name,),
                )
                existing = {r[0]: (r[1], r[2]) for r in cur.fetchall()}
                if not existing:
                    columns = ", ".join(f"{identifier(k)} {v}" for k, v in spec.items())
                    pk = ", ".join(identifier(k) for k in primary)
                    cur.execute(
                        f"CREATE COLUMN TABLE {identifier(name)} ({columns}, PRIMARY KEY ({pk}))"
                    )
                else:
                    for key, sqltype in spec.items():
                        expected = sqltype.split("(")[0].split()[0]
                        found = existing.get(key.upper())
                        if key in extension_fields and found is not None:
                            if found[0] in ("DOUBLE", "INTEGER", "NCLOB"):
                                sqltype = _extension_type(found[0], extension_fields[key])
                                spec[key] = sqltype
                                if sqltype == found[0]:
                                    continue
                                expected = "NVARCHAR"
                            if found[0] == "NVARCHAR":
                                spec[key] = f"NVARCHAR({int(found[1])})"
                                continue
                        if found is None:
                            cur.execute(
                                f"ALTER TABLE {identifier(name)} ADD ({identifier(key)} {sqltype})"
                            )
                        elif (
                            found[0] in ("DOUBLE", "INTEGER") and expected == "NVARCHAR"
                        ):
                            cur.execute(
                                f"ALTER TABLE {identifier(name)} ALTER ({identifier(key)} {sqltype})"
                            )
                        elif found[0] != expected:
                            raise RuntimeError(
                                f"incompatible HANA column {name}.{key}: {found[0]} vs {expected}"
                            )
                        elif expected == "NVARCHAR" and found[1] < int(
                            re.search(r"\d+", sqltype)[0]
                        ):
                            raise RuntimeError(f"undersized HANA column {name}.{key}")
                conn.commit()
                self.specs[name] = dict(spec)
            finally:
                cur.close()
                conn.close()

    def ensure(self):
        """Create/validate metadata and source-artifact tables before any writes."""
        if self.ready:
            return
        for suffix in KINDS.values():
            self._ensure_table(
                PREFIX + suffix,
                {
                    "id": "NVARCHAR(64)",
                    "revision": "INTEGER",
                    "status": "NVARCHAR(40)",
                    "dataset_id": "NVARCHAR(64)",
                    "name": "NVARCHAR(255)",
                    "created_at": "NVARCHAR(40)",
                    "payload": "NCLOB",
                },
                ["id"],
            )
        self._ensure_table(
            PREFIX + "ARTIFACTS",
            {
                "owner_id": "NVARCHAR(64)",
                "name": "NVARCHAR(255)",
                "sha256": "NVARCHAR(64)",
                "content": "BLOB",
            },
            ["owner_id", "name"],
        )
        from .schema_migrations import (
            migrate_cycle_stock_policy,
            migrate_option_metrics,
            migrate_runner_thresholds,
            migrate_sap_settings,
            migrate_subgroup_columns,
        )

        migrate_option_metrics(self.factory)
        migrate_subgroup_columns(self.factory)
        self.ready = True
        # Needs the ready repository (list/cas/rows), so it runs after the flag.
        migrate_runner_thresholds(self)
        migrate_cycle_stock_policy(self)
        # Last: the two migrations above remove the rows their profile sections took over.
        migrate_sap_settings(self)

    def insert(self, kind, key, value):
        """Insert an entity whose searchable identity/state fields are relational."""
        self.ensure()
        table = PREFIX + KINDS[kind]
        with self.cursor() as c:
            c.execute(
                f'INSERT INTO {identifier(table)} ("ID","REVISION","STATUS","DATASET_ID","NAME","CREATED_AT","PAYLOAD") VALUES (?,?,?,?,?,?,?)',
                (
                    key,
                    value.get("revision", 1),
                    value.get("status"),
                    value.get("dataset_id"),
                    value.get("name"),
                    value.get("created_at"),
                    _json(value),
                ),
            )

    def get(self, kind, key):
        """Fetch one metadata/configuration entity by stable ID."""
        self.ensure()
        with self.cursor() as c:
            c.execute(
                f'SELECT "PAYLOAD" FROM {identifier(PREFIX + KINDS[kind])} WHERE "ID"=?',
                (key,),
            )
            row = c.fetchone()
        if row is None:
            raise KeyError(key)
        return json.loads(row[0])

    def lock_entity(self, kind, key):
        """Lock a metadata row in the caller transaction without changing its revision."""
        self.ensure()
        with self.cursor() as cursor:
            cursor.execute(f'SELECT "PAYLOAD" FROM {identifier(PREFIX + KINDS[kind])} WHERE "ID"=? FOR UPDATE', (key,))
            row = cursor.fetchone()
        if row is None:
            raise KeyError(key)
        return json.loads(row[0])

    def list(self, kind, filters=None):
        """List metadata entities; pushes indexed column filters into SQL."""
        self.ensure()
        filters = dict(filters or {})
        sql_clauses: list[str] = []
        params: list[Any] = []
        remaining_filters: dict[str, Any] = {}
        column_map = {"status": "STATUS", "dataset_id": "DATASET_ID"}
        for k, val in filters.items():
            if k in column_map and val is not None:
                sql_clauses.append(f'"{column_map[k]}"=?')
                params.append(val)
            else:
                remaining_filters[k] = val
        where_sql = f" WHERE {' AND '.join(sql_clauses)}" if sql_clauses else ""
        with self.cursor() as c:
            c.execute(
                f'SELECT "PAYLOAD" FROM {identifier(PREFIX + KINDS[kind])}{where_sql} ORDER BY "CREATED_AT" DESC',
                tuple(params),
            )
            rows = c.fetchall()
        return (
            [
                v
                for row in rows
                if all(
                    (v := json.loads(row[0])).get(k) == val
                    for k, val in remaining_filters.items()
                )
            ]
            if remaining_filters
            else [json.loads(row[0]) for row in rows]
        )

    def cas(self, kind, key, revision, changes):
        """Compare-and-swap protects drafts and atomically claims queued jobs."""
        value = self.get(kind, key)
        if value.get("revision", 1) != revision:
            raise ValueError("stale revision; reload current state")
        value.update(changes)
        value["revision"] = revision + 1
        with self.cursor() as c:
            c.execute(
                f'UPDATE {identifier(PREFIX + KINDS[kind])} SET "REVISION"=?,"STATUS"=?,"DATASET_ID"=?,"NAME"=?,"PAYLOAD"=? WHERE "ID"=? AND "REVISION"=?',
                (
                    revision + 1,
                    value.get("status"),
                    value.get("dataset_id"),
                    value.get("name"),
                    _json(value),
                    key,
                    revision,
                ),
            )
            if c.rowcount != 1:
                raise ValueError("stale revision; reload current state")
        return value

    def _row_spec(self, view, rows):
        """Use the checked-in field catalog with additive application-owned evidence."""
        spec = {
            "owner_id": "NVARCHAR(64)",
            "row_id": "INTEGER",
            **CATALOG.get(view, {}),
        }
        table = PREFIX + "DATA_" + view.upper()
        extensions = {}
        for row in rows:
            for k, v in row.items():
                identifier(k)
                if k not in CATALOG.get(view, {}) and k not in ("owner_id", "row_id"):
                    extensions.setdefault(k, []).append(v)
                    # Reuse validated physical types; new evidence remains stable
                    # NCLOB regardless of which value or null appears first.
                    spec[k] = self.specs.get(table, {}).get(k, "NCLOB")
        for key, values in extensions.items():
            spec[key] = _extension_type(spec[key], values)
        # Empty new audit tables still exist, so absence is queryable after restart.
        self._ensure_table(
            table, spec, ["owner_id", "row_id"], extension_fields=extensions
        )
        return spec

    def delete_owner(self, kind, key):
        """Delete a catalog entity and its HANA rows/blobs atomically by bound owner ID."""
        self.ensure()
        with self.cursor() as c:
            self.get(kind, key)
            # Some analytical tables may never have been materialized. Discover
            # existing tables, then restrict deletion to registered app views.
            c.execute("SELECT TABLE_NAME FROM SYS.TABLES WHERE SCHEMA_NAME=CURRENT_SCHEMA")
            existing = {row[0] for row in c.fetchall()}
            for view in sorted(STORAGE_VIEWS):
                table = PREFIX + "DATA_" + view.upper()
                if table in existing:
                    c.execute(f'DELETE FROM {identifier(table)} WHERE "OWNER_ID"=?', (key,))
            c.execute(f'DELETE FROM {identifier(PREFIX + "ARTIFACTS")} WHERE "OWNER_ID"=?', (key,))
            c.execute(f'DELETE FROM {identifier(PREFIX + KINDS[kind])} WHERE "ID"=?', (key,))

    def replace_tables(self, owner_id, tables):
        """Write normalized column rows in batches inside atomic publication."""
        self.ensure()
        specs = {
            view: self._row_spec(view, rows)
            for view, rows in tables.items()
            if view in STORAGE_VIEWS
        }
        if set(specs) != set(tables):
            raise ValueError("unknown analytical view")
        with self.transaction():
            for view, rows in tables.items():
                spec = specs[view]
                keys = list(spec)
                table = identifier(PREFIX + "DATA_" + view.upper())
                with self.cursor() as c:
                    c.execute(f'DELETE FROM {table} WHERE "OWNER_ID"=?', (owner_id,))
                    sql = f"INSERT INTO {table} ({','.join(identifier(k) for k in keys)}) VALUES ({','.join('?' for _ in keys)})"
                    batch = []
                    for i, row in enumerate(rows):
                        values = {"owner_id": owner_id, "row_id": i, **row}
                        batch.append(
                            tuple(_sql_value(values.get(k), spec[k]) for k in keys)
                        )
                        if len(batch) >= 250:
                            c.executemany(sql, batch)
                            batch = []
                    if batch:
                        c.executemany(sql, batch)

    def rows(self, owner_id, view, filters=None):
        """Read owner/point-scoped rows using bound predicates before data transfer."""
        predicates = _read_filters(view, filters)
        table = PREFIX + "DATA_" + view.upper()
        with self.cursor() as c:
            c.execute(
                "SELECT COLUMN_NAME FROM SYS.TABLE_COLUMNS WHERE SCHEMA_NAME=CURRENT_SCHEMA AND TABLE_NAME=? ORDER BY POSITION",
                (table,),
            )
            columns = [r[0].lower() for r in c.fetchall()]
            if not columns:
                return []
            where = '"OWNER_ID"=?'
            parameters = [owner_id]
            if "point_index" in predicates:
                if "point_index" not in columns:
                    raise ValueError("stored view has no point_index column")
                where += ' AND "POINT_INDEX"=?'
                parameters.append(predicates["point_index"])
            c.execute(
                f'SELECT * FROM {identifier(table)} WHERE {where} ORDER BY "ROW_ID"',
                tuple(parameters),
            )
            rows = c.fetchall()
        return [
            {
                k: _read_value(v)
                for k, v in zip(columns, row)
                if k not in ("owner_id", "row_id")
            }
            for row in rows
        ]

    def sum_by_point(self, owner_id, view, value_column):
        """Aggregate a catalogued numeric column per point_index in SQL to avoid NCLOB transfers."""
        _read_filters(view, None)
        columns = CATALOG.get(view, {})
        if "point_index" not in columns or value_column not in columns:
            raise ValueError("view does not support point aggregation for that column")
        from production_wheel.extraction.common import as_number

        table = PREFIX + "DATA_" + view.upper()
        with self.cursor() as c:
            if table not in self._existing_tables:
                c.execute(
                    "SELECT 1 FROM SYS.TABLES WHERE SCHEMA_NAME=CURRENT_SCHEMA AND TABLE_NAME=?",
                    (table,),
                )
                if c.fetchone() is None:
                    return {}
                self._existing_tables.add(table)
            c.execute(
                f'SELECT "POINT_INDEX", SUM({identifier(value_column)}) FROM {identifier(table)} WHERE "OWNER_ID"=? GROUP BY "POINT_INDEX"',
                (owner_id,),
            )
            aggregated = c.fetchall()
        totals: dict[int, float] = {}
        for raw_point, raw_total in aggregated:
            key = int(as_number(raw_point) or 0)
            totals[key] = totals.get(key, 0.0) + (as_number(raw_total) or 0.0)
        return totals

    def rows_by_owners(self, owner_ids, view):
        """Read rows for multiple owners in one SQL query, grouped by owner_id."""
        _read_filters(view, None)
        ids = list(dict.fromkeys(owner_ids))
        grouped = {oid: [] for oid in ids}
        if not ids:
            return grouped
        table = PREFIX + "DATA_" + view.upper()
        with self.cursor() as c:
            c.execute(
                "SELECT COLUMN_NAME FROM SYS.TABLE_COLUMNS WHERE SCHEMA_NAME=CURRENT_SCHEMA AND TABLE_NAME=? ORDER BY POSITION",
                (table,),
            )
            columns = [r[0].lower() for r in c.fetchall()]
            if not columns:
                return grouped
            owner_pos = columns.index("owner_id")
            placeholders = ", ".join("?" for _ in ids)
            c.execute(
                f'SELECT * FROM {identifier(table)} WHERE "OWNER_ID" IN ({placeholders}) ORDER BY "OWNER_ID", "ROW_ID"',
                tuple(ids),
            )
            for row in c.fetchall():
                oid = _read_value(row[owner_pos])
                if oid in grouped:
                    grouped[oid].append(
                        {
                            k: _read_value(v)
                            for k, v in zip(columns, row)
                            if k not in ("owner_id", "row_id")
                        }
                    )
        return grouped

    def put_artifact(self, owner_id, name, data):
        """Save source bytes, report text, or a durable publication checkpoint."""
        self.ensure()
        with self.cursor() as c:
            c.execute(
                f'UPSERT {identifier(PREFIX + "ARTIFACTS")} ("OWNER_ID","NAME","SHA256","CONTENT") VALUES (?,?,?,?) WITH PRIMARY KEY',
                (owner_id, name, hashlib.sha256(data).hexdigest(), bytes(data)),
            )

    def artifact(self, owner_id, name):
        """Return verified artifact bytes, detecting storage corruption."""
        self.ensure()
        with self.cursor() as c:
            c.execute(
                f'SELECT "CONTENT","SHA256" FROM {identifier(PREFIX + "ARTIFACTS")} WHERE "OWNER_ID"=? AND "NAME"=?',
                (owner_id, name),
            )
            row = c.fetchone()
        if row is None:
            raise KeyError(name)
        data = bytes(row[0])
        if hashlib.sha256(data).hexdigest() != row[1]:
            raise ValueError("artifact checksum mismatch")
        return data


def _extension_type(sqltype, values):
    """Preserve numeric extension types unless source text requires lossless widening.

    Excel error strings remain source evidence. Numeric-to-NVARCHAR conversion
    follows the existing HANA migration path and retains earlier snapshot values.
    """
    if sqltype in ("DOUBLE", "INTEGER"):
        try:
            for value in values:
                _sql_value(value, sqltype)
        except (ValueError, TypeError, OverflowError):
            return "NVARCHAR(5000)"
    return sqltype


def _sql_value(value, sqltype):
    """Normalize CSV-era scalars without converting material or line identifiers."""
    if value is None or value == "":
        return None
    if sqltype in ("DOUBLE", "INTEGER"):
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return int(value.lower() == "true")
        return float(value) if sqltype == "DOUBLE" else int(value)
    if isinstance(value, (dict, list, tuple)):
        return _json(value)
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def _read_value(value):
    """Decode nested evidence only; identifiers remain strings."""
    if isinstance(value, str) and value[:1] in ("{", "["):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value
