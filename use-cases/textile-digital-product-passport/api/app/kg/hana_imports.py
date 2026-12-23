"""HANA bootstrap, import jobs, and staged payload persistence."""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator, Sequence

from hdbcli import dbapi

from app.config import Settings, optional_schema_name
from app.integrations.service_bindings import HANACredentials, get_hana_credentials
from app.kg.field_authority import SEED as FIELD_AUTHORITY_SEED
from app.kg.field_authority import SUPERSEDED_SEED as FIELD_AUTHORITY_SUPERSEDED
from app.kg.field_criticality import default_seed as field_criticality_seed
from app.kg.field_criticality import (
    default_not_applicable_seed as field_not_applicable_seed,
)
from app.kg.domain import (
    FieldAssertion,
    FieldContract,
    FieldRevision,
    ImportPayload,
    ImportStatus,
    SourceRecord,
    SourceSnapshot,
    ValidationFinding,
)
from app.kg.hana_schema import (
    TABLE_SPECS,
    TableSpec,
    _json,
    _utc_naive,
    quote_identifier,
)

logger = logging.getLogger(__name__)

# (host, user, schema) combinations whose binding schema was already checked or created in
# this process, so the existence check runs once and not on every connection.
_ENSURED_SCHEMAS: set[tuple[str | None, str | None, str]] = set()


class ImportConflictError(RuntimeError):
    """Raised when a second full import is requested while one is active."""


class ImportRepository:
    """Direct hdbcli repository for schema bootstrap and staged imports."""

    def __init__(self, settings: Settings) -> None:
        """Initialize the repository with validated application settings.

        Args:
            settings: Runtime HANA and graph configuration.
        """

        self.settings = settings

    @contextmanager
    def connection(self) -> Iterator[dbapi.Connection]:
        """Open one explicit-transaction HANA connection.

        Every HANA access of the application (SQL and SPARQL) goes through this
        method. Host, port, user, password and the optional application schema
        come from the ``hana`` service binding (Cloud Foundry ``VCAP_SERVICES``
        or the local ``vcap-local.json``, see docs/service-bindings.md). TLS and
        server-certificate validation are always on; the binding's optional
        ``certificate`` (PEM) is used as the trust store.

        When the binding has a ``schema``, the connection works in that schema
        instead of the login user's own one: the schema is created on the first
        connection of the process if it does not exist, and ``SET SCHEMA``
        selects it on every connection, so unqualified table names resolve there.

        Yields:
            Active hdbcli connection.

        Raises:
            BindingConfigurationError: HANA is not bound or the binding is
                invalid (the message never contains credential values).
            ValueError: The binding's schema is not a plain identifier.
        """

        credentials = get_hana_credentials()
        schema = optional_schema_name(credentials.schema)
        tls_options: dict[str, object] = {
            "encrypt": True,
            "sslValidateCertificate": True,
        }
        if credentials.certificate:
            tls_options["sslTrustStore"] = credentials.certificate
        connection = dbapi.connect(
            address=credentials.host,
            port=credentials.port,
            user=credentials.user,
            password=credentials.password,
            **tls_options,
        )
        try:
            if schema:
                self._select_schema(connection, schema, credentials)
            yield connection
        finally:
            connection.close()

    def _select_schema(
        self,
        connection: dbapi.Connection,
        schema: str,
        credentials: HANACredentials,
    ) -> None:
        """Create the configured schema once per process if needed, then select it.

        Args:
            connection: Freshly opened connection.
            schema: Validated schema name (plain identifier, see ``app.config``).
            credentials: Binding credentials of ``connection``; host and user
                key the per-process "schema already ensured" cache.
        """

        cursor = connection.cursor()
        try:
            key = (credentials.host, credentials.user, schema)
            if key not in _ENSURED_SCHEMAS:
                cursor.execute(
                    "SELECT COUNT(*) FROM SCHEMAS WHERE SCHEMA_NAME = ?", (schema,)
                )
                if int(cursor.fetchone()[0]) == 0:
                    cursor.execute(f'CREATE SCHEMA "{schema}"')
                    connection.commit()
                    logger.info("Created HANA schema %s", schema)
                _ENSURED_SCHEMAS.add(key)
            cursor.execute(f'SET SCHEMA "{schema}"')
        finally:
            cursor.close()

    def ensure_ready(self) -> str:
        """Create or validate all required HANA tables in CURRENT_SCHEMA.

        Returns:
            Runtime user's current schema.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute("SELECT CURRENT_SCHEMA FROM DUMMY")
                schema = str(cursor.fetchone()[0])
                for spec in TABLE_SPECS:
                    if self._table_exists(cursor, schema, spec.name):
                        self._assert_table_contract(cursor, schema, spec)
                    else:
                        cursor.execute(spec.ddl)
                for version in (1, 2, 3):
                    cursor.execute(
                        """
                        SELECT COUNT(*) FROM "DPP_KG_MIGRATION"
                        WHERE "VERSION" = ?
                        """,
                        (version,),
                    )
                    if int(cursor.fetchone()[0]) == 0:
                        cursor.execute(
                            """
                            INSERT INTO "DPP_KG_MIGRATION" ("VERSION")
                            VALUES (?)
                            """,
                            (version,),
                        )
                self._seed_field_authority(cursor)
                self._seed_field_criticality(cursor)
                connection.commit()
                logger.info("DPP HANA objects ready in schema %s", schema)
                return schema
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    @staticmethod
    def _seed_field_authority(cursor: dbapi.Cursor) -> None:
        """Insert client-matrix authoritative-source rows that are not yet stored.

        Idempotent, like the migration-row seeding above: only field ids absent
        from the table are inserted, so a user's later edit on the settings page
        (an existing row with a changed source) is never overwritten. New fields
        added to the seed in a future release are picked up on the next boot.

        Rows still holding a superseded seed value (e.g. the six lab-tested
        fields seeded as ``SAP`` / "Test Report" before the quality-report
        source existed) are then switched to their current seed source. That
        UPDATE matches only the exact old (source, comment) pair, so a source a
        user edited is never touched. Finally the retired seed comment is
        replaced by the current seed comment wherever it is still stored
        (comments are not editable in the UI). Re-running changes nothing.

        Args:
            cursor: Open cursor inside the bootstrap transaction.
        """

        cursor.execute('SELECT "FIELD_ID" FROM "DPP_KG_FIELD_AUTHORITY"')
        existing = {str(row[0]) for row in cursor.fetchall()}
        for field_id, (source, comment) in FIELD_AUTHORITY_SEED.items():
            if field_id in existing:
                continue
            cursor.execute(
                """
                INSERT INTO "DPP_KG_FIELD_AUTHORITY"
                  ("FIELD_ID", "AUTHORITATIVE_SOURCE", "SOURCE_COMMENT")
                VALUES (?, ?, ?)
                """,
                (field_id, source, comment),
            )

        # Upgrade untouched rows from a superseded seed value. Superseded
        # comments are non-null, so plain equality is a safe guard.
        for field_id, (old_source, old_comment) in (
            FIELD_AUTHORITY_SUPERSEDED.items()
        ):
            new_source = FIELD_AUTHORITY_SEED[field_id][0]
            cursor.execute(
                """
                UPDATE "DPP_KG_FIELD_AUTHORITY"
                SET "AUTHORITATIVE_SOURCE" = ?
                WHERE "FIELD_ID" = ?
                  AND "AUTHORITATIVE_SOURCE" = ?
                  AND "SOURCE_COMMENT" = ?
                """,
                (new_source, field_id, old_source, old_comment),
            )
            new_comment = FIELD_AUTHORITY_SEED[field_id][1]
            if new_comment != old_comment:
                cursor.execute(
                    """
                    UPDATE "DPP_KG_FIELD_AUTHORITY"
                    SET "SOURCE_COMMENT" = ?
                    WHERE "FIELD_ID" = ? AND "SOURCE_COMMENT" = ?
                    """,
                    (new_comment, field_id, old_comment),
                )

    @staticmethod
    def _seed_field_criticality(cursor: dbapi.Cursor) -> None:
        """Insert default field-policy rows (from the YAML) that are not yet stored.

        Idempotent, like the authority seed: only field ids absent from the
        table are inserted, so a user's later edit is never overwritten and new
        default-critical fields ship on the next boot. Each seeded row carries
        its criticality (``NONE`` when the field is only seeded for the
        "not applicable when empty" flag) and that flag. Fields not seeded
        resolve to NONE (non-critical) and "empty is a gap" at read time.

        Args:
            cursor: Open cursor inside the bootstrap transaction.
        """

        cursor.execute('SELECT "FIELD_ID" FROM "DPP_KG_CRITICALITY_SETTINGS"')
        existing = {str(row[0]) for row in cursor.fetchall()}
        levels = field_criticality_seed()
        not_applicable = field_not_applicable_seed()
        for field_id in sorted(set(levels) | not_applicable):
            if field_id in existing:
                continue
            cursor.execute(
                """
                INSERT INTO "DPP_KG_CRITICALITY_SETTINGS"
                  ("FIELD_ID", "CRITICALITY", "EMPTY_NOT_APPLICABLE")
                VALUES (?, ?, ?)
                """,
                (
                    field_id,
                    levels.get(field_id, "NONE"),
                    1 if field_id in not_applicable else 0,
                ),
            )

    @staticmethod
    def _table_exists(cursor: dbapi.Cursor, schema: str, table: str) -> bool:
        """Return whether a table exists in the selected schema."""

        cursor.execute(
            """
            SELECT COUNT(*) FROM SYS.TABLES
            WHERE SCHEMA_NAME = ? AND TABLE_NAME = ?
            """,
            (schema, table),
        )
        return int(cursor.fetchone()[0]) > 0

    @staticmethod
    def _assert_table_contract(
        cursor: dbapi.Cursor, schema: str, spec: TableSpec
    ) -> None:
        """Reconcile an existing table with its spec, then validate the contract.

        Additive columns declared on the spec are added automatically when
        missing (``ALTER TABLE ... ADD``), so a new nullable column ships to an
        already-deployed landscape without a manual migration. Only the listed
        additive columns are ever added; nothing is dropped or altered. After
        reconciliation the required-column contract is validated and any
        incompatibility raises.
        """

        def _columns() -> dict[str, str]:
            cursor.execute(
                """
                SELECT COLUMN_NAME, DATA_TYPE_NAME
                FROM SYS.TABLE_COLUMNS
                WHERE SCHEMA_NAME = ? AND TABLE_NAME = ?
                """,
                (schema, spec.name),
            )
            return {str(row[0]): str(row[1]).upper() for row in cursor.fetchall()}

        actual = _columns()
        missing_additive = {
            name: definition
            for name, definition in spec.additive_columns.items()
            if name not in actual
        }
        if missing_additive:
            table = quote_identifier(spec.name)
            for definition in missing_additive.values():
                cursor.execute(f'ALTER TABLE {table} ADD ({definition})')
            actual = _columns()
        problems = [
            f"{name}: expected {expected}, got {actual.get(name)}"
            for name, expected in spec.required_columns.items()
            if actual.get(name) != expected
        ]
        if problems:
            raise RuntimeError(
                f"HANA table {schema}.{spec.name} has an incompatible contract: "
                + "; ".join(problems)
            )

    def health(self) -> dict[str, Any]:
        """Return HANA identity, schema, and active-release readiness."""

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute("SELECT CURRENT_USER, CURRENT_SCHEMA FROM DUMMY")
                user, schema = cursor.fetchone()
                cursor.execute(
                    """
                    SELECT "IMPORT_ID", "CONTRACT_HASH", "DATA_GRAPH_IRI"
                    FROM "DPP_KG_IMPORT_RUN"
                    WHERE "IS_ACTIVE_RELEASE" = 1
                    ORDER BY "FINISHED_AT" DESC, "IMPORT_ID" DESC
                    LIMIT 1
                    """
                )
                row = cursor.fetchone()
                return {
                    "connected": True,
                    "current_user": str(user),
                    "current_schema": str(schema),
                    "active_import_id": str(row[0]) if row else None,
                    "contract_hash": str(row[1]) if row else None,
                    "data_graph_iri": str(row[2]) if row else None,
                }
            finally:
                cursor.close()

    def current_timestamp(self) -> datetime:
        """Return HANA's current UTC timestamp for one import recording clock."""

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute("SELECT CURRENT_UTCTIMESTAMP FROM DUMMY")
                value = cursor.fetchone()[0]
                return (
                    value.replace(tzinfo=timezone.utc)
                    if value.tzinfo is None
                    else value.astimezone(timezone.utc)
                )
            finally:
                cursor.close()

    def create_import(
        self,
        import_id: str,
        adapter: str,
        *,
        input_kind: str,
        source_root: str,
        manifest: Sequence[dict[str, Any]] = (),
        requested_by: str | None = None,
    ) -> dict[str, Any]:
        """Persist a queued full-import job.

        Args:
            import_id: Application-generated import UUID.
            adapter: Configured source-adapter name.
            input_kind: Transport kind such as ``multipart`` or ``filesystem``.
            source_root: Server-local bundle root used only by the worker.
            manifest: Uploaded file metadata retained after temporary cleanup.
            requested_by: User id that requested the job (XSUAA logon name,
                ``local-developer``, ``public`` or ``cli``); used for the
                owner check on reads and for audit attribution.

        Returns:
            Created import row.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                # Serialize the empty-set check without adding a dedicated lock
                # table. The migration row is guaranteed by ensure_ready().
                cursor.execute(
                    """
                    SELECT "VERSION" FROM "DPP_KG_MIGRATION"
                    WHERE "VERSION" = 1
                    FOR UPDATE
                    """
                )
                if cursor.fetchone() is None:
                    raise RuntimeError("HANA bootstrap migration row is missing")
                cursor.execute(
                    """
                    SELECT COUNT(*) FROM "DPP_KG_IMPORT_RUN"
                    WHERE "STATUS" IN ('QUEUED', 'RUNNING')
                    """
                )
                if int(cursor.fetchone()[0]) > 0:
                    raise ImportConflictError("Another full import is already active")
                cursor.execute(
                    """
                    INSERT INTO "DPP_KG_IMPORT_RUN"
                      ("IMPORT_ID", "ADAPTER", "STATUS", "REQUESTED_BY")
                    VALUES (?, ?, ?, ?)
                    """,
                    (import_id, adapter, ImportStatus.QUEUED.value, requested_by),
                )
                cursor.execute(
                    """
                    INSERT INTO "DPP_KG_IMPORT_INPUT"
                      ("IMPORT_ID", "INPUT_KIND", "SOURCE_ROOT", "MANIFEST_JSON")
                    VALUES (?, ?, ?, ?)
                    """,
                    (import_id, input_kind, source_root, _json(list(manifest))),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()
        return self.get_import(import_id)

    def get_import_input(self, import_id: str) -> dict[str, Any]:
        """Return the server-owned input descriptor for one durable import.

        Args:
            import_id: Durable import job identifier.

        Returns:
            Input kind, internal source root, and persisted file manifest.

        Raises:
            KeyError: If the import has no input descriptor.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "INPUT_KIND", "SOURCE_ROOT", "MANIFEST_JSON",
                           "CREATED_AT"
                    FROM "DPP_KG_IMPORT_INPUT"
                    WHERE "IMPORT_ID" = ?
                    """,
                    (import_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    raise KeyError(import_id)
                return {
                    "input_kind": str(row[0]),
                    "source_root": str(row[1]),
                    "manifest": json.loads(str(row[2])),
                    "created_at": row[3],
                }
            finally:
                cursor.close()

    def claim_import(self, import_id: str) -> bool:
        """Atomically move one queued import to running state."""

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "STATUS" FROM "DPP_KG_IMPORT_RUN"
                    WHERE "IMPORT_ID" = ?
                    FOR UPDATE
                    """,
                    (import_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    raise KeyError(import_id)
                claimed = str(row[0]) == ImportStatus.QUEUED.value
                if claimed:
                    cursor.execute(
                        """
                        UPDATE "DPP_KG_IMPORT_RUN"
                        SET "STATUS" = 'RUNNING',
                            "STARTED_AT" = CURRENT_UTCTIMESTAMP
                        WHERE "IMPORT_ID" = ?
                        """,
                        (import_id,),
                    )
                connection.commit()
                return claimed
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def requeue_interrupted_imports(self) -> list[str]:
        """Return imports interrupted by a restart, reset to QUEUED for re-run.

        Both RUNNING imports and QUEUED imports are interrupted: a QUEUED row
        is left when the process dies between the 202 response and the
        background task's claim. Nothing else would ever claim it, and
        ``create_import`` rejects new imports while it exists. The caller
        re-runs every returned id; ``run_import`` claims it and resumes, or
        fails it with "upload again" when the staged files are gone.

        Returns:
            Interrupted import ids, now all QUEUED.
        """

        # ponytail: safe only for a single API instance, where startup runs
        # before any request. With several instances this would requeue
        # another instance's in-flight import; use a HANA lease then.
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "IMPORT_ID" FROM "DPP_KG_IMPORT_RUN"
                    WHERE "STATUS" IN ('QUEUED', 'RUNNING')
                    """
                )
                import_ids = [str(row[0]) for row in cursor.fetchall()]
                if import_ids:
                    cursor.execute(
                        """
                        UPDATE "DPP_KG_IMPORT_RUN"
                        SET "STATUS" = 'QUEUED', "STARTED_AT" = NULL
                        WHERE "STATUS" IN ('QUEUED', 'RUNNING')
                        """
                    )
                connection.commit()
                return import_ids
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def clear_import_staging(self, import_id: str) -> None:
        """Remove only incomplete rows owned by one requeued import.

        Args:
            import_id: Queued or running import being restarted.

        Raises:
            RuntimeError: If the import is already terminal.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "STATUS" FROM "DPP_KG_IMPORT_RUN"
                    WHERE "IMPORT_ID" = ?
                    FOR UPDATE
                    """,
                    (import_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    raise KeyError(import_id)
                if str(row[0]) not in {
                    ImportStatus.QUEUED.value,
                    ImportStatus.RUNNING.value,
                }:
                    raise RuntimeError(
                        f"Cannot clear terminal import {import_id}: {row[0]}"
                    )
                cursor.execute(
                    """
                    DELETE FROM "DPP_KG_ASSERTION_DERIVATION"
                    WHERE "ASSERTION_ID" IN (
                      SELECT "ASSERTION_ID" FROM "DPP_KG_ASSERTION"
                      WHERE "IMPORT_ID" = ?
                    )
                    """,
                    (import_id,),
                )
                cursor.execute(
                    """
                    DELETE FROM "DPP_KG_FIELD_REVISION_ASSERTION"
                    WHERE "ASSERTION_ID" IN (
                      SELECT "ASSERTION_ID" FROM "DPP_KG_ASSERTION"
                      WHERE "IMPORT_ID" = ?
                    )
                    """,
                    (import_id,),
                )
                cursor.execute(
                    """
                    DELETE FROM "DPP_KG_ASSERTION"
                    WHERE "IMPORT_ID" = ?
                    """,
                    (import_id,),
                )
                cursor.execute(
                    """
                    DELETE FROM "DPP_KG_SOURCE_RECORD"
                    WHERE "SNAPSHOT_ID" IN (
                      SELECT "SNAPSHOT_ID" FROM "DPP_KG_SOURCE_SNAPSHOT"
                      WHERE "IMPORT_ID" = ?
                    )
                    """,
                    (import_id,),
                )
                cursor.execute(
                    """
                    DELETE FROM "DPP_KG_SOURCE_SNAPSHOT"
                    WHERE "IMPORT_ID" = ?
                    """,
                    (import_id,),
                )
                cursor.execute(
                    """
                    DELETE FROM "DPP_KG_VALIDATION"
                    WHERE "IMPORT_ID" = ?
                    """,
                    (import_id,),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def update_import_progress(
        self, import_id: str, current: int, total: int
    ) -> None:
        """Persist bounded import progress for API polling."""

        self._execute_update(
            """
            UPDATE "DPP_KG_IMPORT_RUN"
            SET "PROGRESS_CURRENT" = ?, "PROGRESS_TOTAL" = ?
            WHERE "IMPORT_ID" = ?
            """,
            (current, total, import_id),
        )

    def complete_import(
        self,
        import_id: str,
        status: ImportStatus,
        *,
        contract_hash: str | None = None,
        dataset_hash: str | None = None,
        source_count: int = 0,
        record_count: int = 0,
        assertion_count: int = 0,
        graph_iris: tuple[str, str, str] | None = None,
        error_message: str | None = None,
        activate: bool = False,
    ) -> None:
        """Persist the terminal state and optionally activate one release."""

        if status not in {
            ImportStatus.SUCCEEDED,
            ImportStatus.NO_CHANGE,
            ImportStatus.REJECTED,
            ImportStatus.FAILED,
        }:
            raise ValueError(f"Import completion requires a terminal status: {status}")
        if activate and status is not ImportStatus.SUCCEEDED:
            raise ValueError("Only a successful import can become the active release")

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "STATUS" FROM "DPP_KG_IMPORT_RUN"
                    WHERE "IMPORT_ID" = ?
                    FOR UPDATE
                    """,
                    (import_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    raise KeyError(import_id)
                if str(row[0]) != ImportStatus.RUNNING.value:
                    raise RuntimeError(
                        f"Import {import_id} cannot finish from status {row[0]}"
                    )
                if activate:
                    cursor.execute(
                        """
                        UPDATE "DPP_KG_IMPORT_RUN"
                        SET "IS_ACTIVE_RELEASE" = 0
                        WHERE "IS_ACTIVE_RELEASE" = 1
                        """
                    )
                ontology_iri, data_iri, provenance_iri = graph_iris or (
                    None,
                    None,
                    None,
                )
                cursor.execute(
                    """
                    UPDATE "DPP_KG_IMPORT_RUN"
                    SET "STATUS" = ?,
                        "CONTRACT_HASH" = ?,
                        "DATASET_HASH" = ?,
                        "FINISHED_AT" = CURRENT_UTCTIMESTAMP,
                        "SOURCE_COUNT" = ?,
                        "RECORD_COUNT" = ?,
                        "ASSERTION_COUNT" = ?,
                        "PROGRESS_CURRENT" = "PROGRESS_TOTAL",
                        "IS_ACTIVE_RELEASE" = ?,
                        "ONTOLOGY_GRAPH_IRI" = ?,
                        "DATA_GRAPH_IRI" = ?,
                        "PROVENANCE_GRAPH_IRI" = ?,
                        "ERROR_MESSAGE" = ?
                    WHERE "IMPORT_ID" = ?
                    """,
                    (
                        status.value,
                        contract_hash,
                        dataset_hash,
                        source_count,
                        record_count,
                        assertion_count,
                        1 if activate else 0,
                        ontology_iri,
                        data_iri,
                        provenance_iri,
                        error_message,
                        import_id,
                    ),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def activate_import(
        self,
        import_id: str,
        *,
        contract_hash: str,
        dataset_hash: str,
        source_count: int,
        record_count: int,
        assertion_count: int,
        graph_iris: tuple[str, str, str],
        revisions: Sequence[FieldRevision],
        revision_attachments: Sequence[tuple[str, Sequence[str]]],
        dpp_versions: Sequence[dict[str, Any]],
    ) -> None:
        """Atomically publish revisions, DPP versions, and the active release.

        RDF graphs are staged under import-specific IRIs before this method is
        called. A transaction failure leaves the previous active release and
        DPP versions untouched.

        Args:
            import_id: Running import to activate.
            contract_hash: Field-contract revision used by the import.
            dataset_hash: Deterministic source-receipt set hash.
            source_count: Number of decoded source receipts.
            record_count: Number of retained source rows.
            assertion_count: Number of staged immutable assertions.
            graph_iris: Ontology, data, and provenance graph IRIs.
            revisions: New canonical field revisions.
            revision_attachments: Same-value assertion memberships to add to
                existing revisions.
            dpp_versions: Immutable DPP publication rows and their pins.
        """

        ontology_iri, data_iri, provenance_iri = graph_iris
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "STATUS" FROM "DPP_KG_IMPORT_RUN"
                    WHERE "IMPORT_ID" = ?
                    FOR UPDATE
                    """,
                    (import_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    raise KeyError(import_id)
                if str(row[0]) != ImportStatus.RUNNING.value:
                    raise RuntimeError(
                        f"Import {import_id} cannot activate from status {row[0]}"
                    )

                self._insert_revisions(cursor, revisions)
                memberships = [
                    (revision_id, assertion_id)
                    for revision_id, assertion_ids in revision_attachments
                    for assertion_id in dict.fromkeys(assertion_ids)
                ]
                if memberships:
                    cursor.executemany(
                        """
                        UPSERT "DPP_KG_FIELD_REVISION_ASSERTION"
                          ("REVISION_ID", "ASSERTION_ID")
                        VALUES (?, ?)
                        WITH PRIMARY KEY
                        """,
                        memberships,
                    )

                for publication in dpp_versions:
                    cursor.execute(
                        """
                        INSERT INTO "DPP_KG_DPP_VERSION"
                          ("DPP_VERSION_ID", "DPP_UUID", "MODEL_ID", "VERSION",
                           "CONTRACT_HASH", "PROJECTION_HASH", "ISSUED_AT",
                           "UPDATED_AT")
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            publication["version_id"],
                            publication["dpp_uuid"],
                            publication["model_id"],
                            publication["version"],
                            publication["contract_hash"],
                            publication["projection_hash"],
                            _utc_naive(publication["issued_at"]),
                            _utc_naive(publication["updated_at"]),
                        ),
                    )
                    pins = publication.get("revisions", ())
                    if pins:
                        cursor.executemany(
                            """
                            INSERT INTO "DPP_KG_DPP_VERSION_FIELD"
                              ("DPP_VERSION_ID", "SUBJECT_ID", "FIELD_ID",
                               "VIEW_KIND", "REVISION_ID", "PUBLISHED_AT")
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            [
                                (
                                    publication["version_id"],
                                    subject_id,
                                    field_id,
                                    view,
                                    revision_id,
                                    _utc_naive(publication["updated_at"]),
                                )
                                for subject_id, field_id, view, revision_id in pins
                            ],
                        )

                cursor.execute(
                    """
                    UPDATE "DPP_KG_IMPORT_RUN"
                    SET "IS_ACTIVE_RELEASE" = 0
                    WHERE "IS_ACTIVE_RELEASE" = 1
                    """
                )
                cursor.execute(
                    """
                    UPDATE "DPP_KG_IMPORT_RUN"
                    SET "STATUS" = 'SUCCEEDED',
                        "CONTRACT_HASH" = ?,
                        "DATASET_HASH" = ?,
                        "FINISHED_AT" = CURRENT_UTCTIMESTAMP,
                        "SOURCE_COUNT" = ?,
                        "RECORD_COUNT" = ?,
                        "ASSERTION_COUNT" = ?,
                        "PROGRESS_CURRENT" = "PROGRESS_TOTAL",
                        "IS_ACTIVE_RELEASE" = 1,
                        "ONTOLOGY_GRAPH_IRI" = ?,
                        "DATA_GRAPH_IRI" = ?,
                        "PROVENANCE_GRAPH_IRI" = ?,
                        "ERROR_MESSAGE" = NULL
                    WHERE "IMPORT_ID" = ?
                    """,
                    (
                        contract_hash,
                        dataset_hash,
                        source_count,
                        record_count,
                        assertion_count,
                        ontology_iri,
                        data_iri,
                        provenance_iri,
                        import_id,
                    ),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def find_duplicate_import(
        self, adapter: str, contract_hash: str, dataset_hash: str
    ) -> str | None:
        """Return an earlier successful import for identical decoded inputs."""

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "IMPORT_ID"
                    FROM "DPP_KG_IMPORT_RUN"
                    WHERE "ADAPTER" = ?
                      AND "CONTRACT_HASH" = ?
                      AND "DATASET_HASH" = ?
                      AND "STATUS" = 'SUCCEEDED'
                    ORDER BY "FINISHED_AT" DESC, "IMPORT_ID" DESC
                    LIMIT 1
                    """,
                    (adapter, contract_hash, dataset_hash),
                )
                row = cursor.fetchone()
                return str(row[0]) if row else None
            finally:
                cursor.close()

    def find_exact_rerun(
        self,
        adapter: str,
        contract_hash: str,
        snapshots: Sequence[SourceSnapshot],
    ) -> str | None:
        """Find a successful import with the same exact source receipts.

        Equal file bytes do not identify a receipt by themselves. The source
        kind, server-controlled locator, content hash, schema fingerprint, and
        mapping version together distinguish separate processing events while
        making a repeat read by the same mapper a no-op.

        Args:
            adapter: Configured bundle adapter.
            contract_hash: Normalized DPP contract revision hash.
            snapshots: Source receipts decoded for the proposed import.

        Returns:
            Matching successful import ID, or ``None``.
        """

        expected = {
            (
                item.adapter,
                item.source_kind,
                item.locator,
                item.content_hash,
                item.schema_fingerprint,
                str(item.metadata.get("mapping_version") or ""),
            )
            for item in snapshots
        }
        if len(expected) != len(snapshots):
            return None

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT I."IMPORT_ID", S."ADAPTER", S."SOURCE_KIND",
                           S."LOCATOR", S."CONTENT_HASH",
                           S."SCHEMA_FINGERPRINT", S."METADATA_JSON"
                    FROM "DPP_KG_IMPORT_RUN" I
                    JOIN "DPP_KG_SOURCE_SNAPSHOT" S
                      ON S."IMPORT_ID" = I."IMPORT_ID"
                    WHERE I."ADAPTER" = ?
                      AND I."CONTRACT_HASH" = ?
                      AND I."STATUS" = 'SUCCEEDED'
                    ORDER BY I."FINISHED_AT" DESC, I."IMPORT_ID",
                             S."LOCATOR"
                    """,
                    (adapter, contract_hash),
                )
                candidates: dict[
                    str, set[tuple[str, str, str, str, str, str]]
                ] = {}
                order: list[str] = []
                for row in cursor.fetchall():
                    import_id = str(row[0])
                    if import_id not in candidates:
                        candidates[import_id] = set()
                        order.append(import_id)
                    metadata = json.loads(str(row[6]))
                    candidates[import_id].add(
                        (
                            *(str(value) for value in row[1:6]),
                            str(metadata.get("mapping_version") or ""),
                        )
                    )
                return next(
                    (
                        import_id
                        for import_id in order
                        if candidates[import_id] == expected
                    ),
                    None,
                )
            finally:
                cursor.close()

    def get_import(self, import_id: str) -> dict[str, Any]:
        """Return one import job and bounded validation findings."""

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "IMPORT_ID", "ADAPTER", "STATUS", "CONTRACT_HASH",
                           "DATASET_HASH", "CREATED_AT", "STARTED_AT",
                           "FINISHED_AT", "PROGRESS_CURRENT", "PROGRESS_TOTAL",
                           "SOURCE_COUNT", "RECORD_COUNT", "ASSERTION_COUNT",
                           "IS_ACTIVE_RELEASE", "ONTOLOGY_GRAPH_IRI",
                           "DATA_GRAPH_IRI", "PROVENANCE_GRAPH_IRI",
                           "ERROR_MESSAGE", "REQUESTED_BY"
                    FROM "DPP_KG_IMPORT_RUN"
                    WHERE "IMPORT_ID" = ?
                    """,
                    (import_id,),
                )
                row = cursor.fetchone()
                if not row:
                    raise KeyError(import_id)
                columns = [description[0].lower() for description in cursor.description]
                result = dict(zip(columns, row, strict=True))
                result["is_active_release"] = bool(result["is_active_release"])
                cursor.execute(
                    """
                    SELECT "SEVERITY", "CODE", "MESSAGE", "SNAPSHOT_ID",
                           "RECORD_ID", "CREATED_AT"
                    FROM "DPP_KG_VALIDATION"
                    WHERE "IMPORT_ID" = ?
                    ORDER BY "CREATED_AT", "FINDING_ID"
                    LIMIT 100
                    """,
                    (import_id,),
                )
                finding_columns = [
                    description[0].lower() for description in cursor.description
                ]
                result["validation_findings"] = [
                    dict(zip(finding_columns, finding, strict=True))
                    for finding in cursor.fetchall()
                ]
                return result
            finally:
                cursor.close()

    def persist_payload(self, payload: ImportPayload) -> None:
        """Persist decoded sources, assertions, revisions, and findings atomically."""

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                self._insert_contracts(cursor, payload.field_contracts)
                self._insert_snapshots(cursor, payload.snapshots)
                self._insert_records(cursor, payload.records)
                self._insert_assertions(cursor, payload.assertions)
                self._insert_revisions(cursor, payload.revisions)
                self._insert_findings(cursor, payload.findings)
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    @staticmethod
    def _insert_contracts(
        cursor: dbapi.Cursor, contracts: Sequence[FieldContract]
    ) -> None:
        """Insert contract rows not already recorded for the same hash."""

        if not contracts:
            return
        cursor.executemany(
            """
            UPSERT "DPP_KG_FIELD_CONTRACT"
              ("CONTRACT_HASH", "FIELD_ID", "FIELD_NAME", "FIELD_TYPE",
               "CARDINALITY", "GRANULARITY", "UNIT", "OBLIGATION",
               "POC_DISPOSITION", "ACCESS_RIGHTS", "SOURCE_SYSTEM",
               "SOURCE_FIELD", "CALCULATION", "DEFINITION",
               "RAW_CONTRACT_JSON")
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            WITH PRIMARY KEY
            """,
            [
                (
                    item.contract_hash,
                    item.field_id,
                    item.name,
                    item.field_type,
                    item.cardinality,
                    item.granularity,
                    item.unit,
                    item.obligation,
                    item.poc_disposition,
                    item.access_rights,
                    item.source_system,
                    item.source_field,
                    item.calculation,
                    item.definition,
                    _json(item.raw_contract),
                )
                for item in contracts
            ],
        )

    @staticmethod
    def _insert_snapshots(
        cursor: dbapi.Cursor, snapshots: Sequence[SourceSnapshot]
    ) -> None:
        """Insert immutable source snapshot events."""

        if not snapshots:
            return
        cursor.executemany(
            """
            INSERT INTO "DPP_KG_SOURCE_SNAPSHOT"
              ("SNAPSHOT_ID", "IMPORT_ID", "ADAPTER", "SOURCE_KIND",
               "LOCATOR", "CONTENT_HASH", "SCHEMA_FINGERPRINT",
               "OBSERVED_AT", "METADATA_JSON")
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    item.snapshot_id,
                    item.import_id,
                    item.adapter,
                    item.source_kind,
                    item.locator,
                    item.content_hash,
                    item.schema_fingerprint,
                    _utc_naive(item.observed_at),
                    _json(item.metadata),
                )
                for item in snapshots
            ],
        )

    @staticmethod
    def _insert_records(cursor: dbapi.Cursor, records: Sequence[SourceRecord]) -> None:
        """Insert raw and normalized source rows."""

        if not records:
            return
        cursor.executemany(
            """
            INSERT INTO "DPP_KG_SOURCE_RECORD"
              ("RECORD_ID", "SNAPSHOT_ID", "RECORD_LOCATOR", "NATURAL_KEY",
               "RAW_JSON", "NORMALIZED_JSON", "STATUS")
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    item.record_id,
                    item.snapshot_id,
                    item.locator,
                    item.natural_key,
                    _json(item.raw_payload),
                    _json(item.normalized_payload),
                    item.status,
                )
                for item in records
            ],
        )

    @staticmethod
    def _insert_assertions(
        cursor: dbapi.Cursor, assertions: Sequence[FieldAssertion]
    ) -> None:
        """Insert immutable field observations and derivation lineage."""

        if not assertions:
            return
        cursor.executemany(
            """
            INSERT INTO "DPP_KG_ASSERTION"
              ("ASSERTION_ID", "IMPORT_ID", "SUBJECT_ID", "FIELD_ID",
               "VIEW_KIND", "NORMALIZED_VALUE_JSON", "RAW_VALUE_JSON",
               "VALUE_HASH", "UNIT", "GRANULARITY", "SOURCE_SNAPSHOT_ID",
               "SOURCE_RECORD_ID", "OBSERVED_AT", "RECORDED_AT",
               "EFFECTIVE_FROM", "EFFECTIVE_TO", "RULE_VERSION",
               "MATCH_METHOD", "CONFIDENCE", "INFERRED",
               "GOVERNANCE_STATUS")
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?)
            """,
            [
                (
                    item.assertion_id,
                    item.import_id,
                    item.subject_id,
                    item.field_id,
                    item.view.value,
                    _json(item.normalized_value),
                    _json(item.raw_value),
                    item.value_hash,
                    item.unit,
                    item.granularity,
                    item.source_snapshot_id,
                    item.source_record_id,
                    _utc_naive(item.observed_at),
                    _utc_naive(item.recorded_at),
                    _utc_naive(item.effective_from),
                    _utc_naive(item.effective_to),
                    item.rule_version,
                    item.match_method,
                    item.confidence,
                    1 if item.inferred else 0,
                    item.governance.value,
                )
                for item in assertions
            ],
        )
        derivations = [
            (item.assertion_id, input_id)
            for item in assertions
            for input_id in item.derivation_inputs
        ]
        if derivations:
            cursor.executemany(
                """
                INSERT INTO "DPP_KG_ASSERTION_DERIVATION"
                  ("ASSERTION_ID", "INPUT_ASSERTION_ID")
                VALUES (?, ?)
                """,
                derivations,
            )

    @staticmethod
    def _insert_revisions(
        cursor: dbapi.Cursor, revisions: Sequence[FieldRevision]
    ) -> None:
        """Insert immutable field revisions and assertion memberships."""

        if not revisions:
            return
        cursor.executemany(
            """
            INSERT INTO "DPP_KG_FIELD_REVISION"
              ("REVISION_ID", "SUBJECT_ID", "FIELD_ID", "VIEW_KIND",
               "REVISION_NUMBER", "VALUE_SET_HASH", "GOVERNANCE_STATUS",
               "CREATED_AT", "SUPERSEDES_REVISION_ID")
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    item.revision_id,
                    item.subject_id,
                    item.field_id,
                    item.view.value,
                    item.revision_number,
                    item.value_set_hash,
                    item.governance.value,
                    _utc_naive(item.created_at),
                    item.supersedes_revision_id,
                )
                for item in revisions
            ],
        )
        cursor.executemany(
            """
            INSERT INTO "DPP_KG_FIELD_REVISION_ASSERTION"
              ("REVISION_ID", "ASSERTION_ID")
            VALUES (?, ?)
            """,
            [
                (item.revision_id, assertion_id)
                for item in revisions
                for assertion_id in item.assertion_ids
            ],
        )

    @staticmethod
    def _insert_findings(
        cursor: dbapi.Cursor, findings: Sequence[ValidationFinding]
    ) -> None:
        """Insert deterministic validation findings."""

        if not findings:
            return
        cursor.executemany(
            """
            INSERT INTO "DPP_KG_VALIDATION"
              ("FINDING_ID", "IMPORT_ID", "SEVERITY", "CODE", "MESSAGE",
               "SNAPSHOT_ID", "RECORD_ID")
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    item.finding_id,
                    item.import_id,
                    item.severity.value,
                    item.code,
                    item.message,
                    item.snapshot_id,
                    item.record_id,
                )
                for item in findings
            ],
        )

    def _execute_update(self, sql: str, parameters: tuple[Any, ...]) -> None:
        """Execute one parameterized DML statement in an explicit transaction."""

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(sql, parameters)
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()
