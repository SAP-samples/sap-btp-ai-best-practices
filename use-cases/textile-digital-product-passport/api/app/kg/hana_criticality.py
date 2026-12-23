"""HANA persistence for the editable per-field criticality policy.

``FieldCriticalityRepository`` owns the ``DPP_KG_CRITICALITY_SETTINGS`` table, which
records, per DPP field, whether it is model-critical, variant-critical, or
non-critical, and whether an empty value is "not applicable" rather than a gap
(``EMPTY_NOT_APPLICABLE``). The table is created and seeded from
:func:`app.kg.field_criticality.default_seed` at bootstrap (see
``ImportRepository.ensure_ready``); this repository provides the read used by the
read service to build the effective readiness policy, and the upsert used when a
user edits a field's criticality on the settings page.

It extends :class:`ImportRepository` only to reuse ``connection()``; it shares no
state with the import pipeline.
"""

from __future__ import annotations

from typing import Any, Mapping

from app.kg.field_criticality import normalize_field_id, normalize_level
from app.kg.hana_imports import ImportRepository


class FieldCriticalityRepository(ImportRepository):
    """Read and update the per-field criticality policy."""

    def get_field_criticality(self) -> list[dict[str, Any]]:
        """Return every persisted criticality row in field-id order.

        Returns:
            One dict per field with ``field_id``, ``criticality``
            (``NONE``/``MODEL``/``VARIANT``), ``empty_not_applicable`` (bool),
            and ISO ``updated_at`` or ``None``.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "FIELD_ID", "CRITICALITY", "EMPTY_NOT_APPLICABLE",
                           "UPDATED_AT"
                    FROM "DPP_KG_CRITICALITY_SETTINGS"
                    ORDER BY "FIELD_ID" ASC
                    """
                )
                return [
                    {
                        "field_id": str(row[0]),
                        "criticality": str(row[1]),
                        "empty_not_applicable": bool(row[2]),
                        "updated_at": (
                            row[3].isoformat() if row[3] is not None else None
                        ),
                    }
                    for row in cursor.fetchall()
                ]
            finally:
                cursor.close()

    def set_field_criticality(
        self, edits: Mapping[str, str], updated_by: str | None = None
    ) -> int:
        """Upsert the criticality level for one or more fields.

        Args:
            edits: field_id -> level (``NONE``/``MODEL``/``VARIANT``, any case).
                Each pair is validated before any row is written; an invalid
                value raises before the batch commits.
            updated_by: User id of the editor (XSUAA logon name, or the fixed
                ``local-developer`` / ``public`` identity), stored in
                ``UPDATED_BY`` for audit attribution.

        Returns:
            Number of fields written.

        Raises:
            ValueError: If a field id or level is malformed.
        """

        normalized: list[tuple[str, str]] = []
        for field_id, level in edits.items():
            fid = normalize_field_id(field_id)
            if not fid:
                raise ValueError(f"Empty field id in criticality edit: {field_id!r}")
            normalized.append((fid, normalize_level(level)))

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                for fid, level in normalized:
                    cursor.execute(
                        """
                        UPSERT "DPP_KG_CRITICALITY_SETTINGS"
                          ("FIELD_ID", "CRITICALITY", "UPDATED_BY", "UPDATED_AT")
                        VALUES (?, ?, ?, CURRENT_UTCTIMESTAMP)
                        WITH PRIMARY KEY
                        """,
                        (fid, level, updated_by),
                    )
                connection.commit()
                return len(normalized)
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def set_field_not_applicable(
        self, edits: Mapping[str, bool], updated_by: str | None = None
    ) -> int:
        """Set whether an empty value is "not applicable" for one or more fields.

        Existing rows keep their criticality; only the flag changes. A field
        with no row yet is inserted as non-critical (``NONE``) so the flag can
        be stored without touching the criticality policy.

        Args:
            edits: field_id -> flag. ``True`` reports an empty value as
                ``NOT_APPLICABLE`` (not a gap); ``False`` restores ``MISSING``.
            updated_by: User id of the editor (XSUAA logon name, or the fixed
                ``local-developer`` / ``public`` identity), stored in
                ``UPDATED_BY`` for audit attribution.

        Returns:
            Number of fields written.

        Raises:
            ValueError: If a field id is empty or a flag is not a boolean.
        """

        normalized: list[tuple[str, int]] = []
        for field_id, flag in edits.items():
            fid = normalize_field_id(field_id)
            if not fid:
                raise ValueError(f"Empty field id in not-applicable edit: {field_id!r}")
            if not isinstance(flag, bool):
                raise ValueError(f"Not-applicable flag for {fid} must be a boolean")
            normalized.append((fid, 1 if flag else 0))

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                for fid, flag in normalized:
                    # UPDATE first so an existing criticality is preserved; a
                    # plain UPSERT would need the NOT NULL CRITICALITY value.
                    cursor.execute(
                        """
                        UPDATE "DPP_KG_CRITICALITY_SETTINGS"
                        SET "EMPTY_NOT_APPLICABLE" = ?,
                            "UPDATED_BY" = ?,
                            "UPDATED_AT" = CURRENT_UTCTIMESTAMP
                        WHERE "FIELD_ID" = ?
                        """,
                        (flag, updated_by, fid),
                    )
                    if cursor.rowcount == 0:
                        cursor.execute(
                            """
                            INSERT INTO "DPP_KG_CRITICALITY_SETTINGS"
                              ("FIELD_ID", "CRITICALITY", "EMPTY_NOT_APPLICABLE",
                               "UPDATED_BY")
                            VALUES (?, 'NONE', ?, ?)
                            """,
                            (fid, flag, updated_by),
                        )
                connection.commit()
                return len(normalized)
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()
