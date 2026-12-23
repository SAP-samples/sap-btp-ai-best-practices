"""HANA persistence for the editable per-field authoritative-source policy.

``FieldAuthorityRepository`` owns the ``DPP_KG_FIELD_AUTHORITY`` table, which
records, per DPP field, whether SAP (S/4HANA) or the label supplier is the authoritative
source used to build the synthetic ``authoritative`` evidence view. The table is
created and seeded from :data:`app.kg.field_authority.SEED` at bootstrap (see
``ImportRepository.ensure_ready``); this repository provides the read used by the
read service and the settings API, and the upsert used when a user edits a
field's source on the settings page.

It extends :class:`ImportRepository` only to reuse ``connection()``; it shares no
state with the import pipeline.
"""

from __future__ import annotations

from typing import Any, Mapping

from app.kg.field_authority import normalize_field_id, normalize_source
from app.kg.hana_imports import ImportRepository


class FieldAuthorityRepository(ImportRepository):
    """Read and update the per-field authoritative-source policy."""

    def get_field_authority(self) -> list[dict[str, Any]]:
        """Return every persisted authoritative-source row in field-id order.

        Returns:
            One dict per field with ``field_id``, ``source`` (``SAP``/``LABEL``),
            ``comment`` (or ``None``), and ISO ``updated_at`` (or ``None``).
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "FIELD_ID", "AUTHORITATIVE_SOURCE", "SOURCE_COMMENT",
                           "UPDATED_AT"
                    FROM "DPP_KG_FIELD_AUTHORITY"
                    ORDER BY "FIELD_ID" ASC
                    """
                )
                return [
                    {
                        "field_id": str(row[0]),
                        "source": str(row[1]),
                        "comment": str(row[2]) if row[2] is not None else None,
                        "updated_at": (
                            row[3].isoformat() if row[3] is not None else None
                        ),
                    }
                    for row in cursor.fetchall()
                ]
            finally:
                cursor.close()

    def set_field_authority(
        self,
        edits: Mapping[str, str],
        comments: Mapping[str, str | None] | None = None,
        updated_by: str | None = None,
    ) -> int:
        """Upsert the authoritative source for one or more fields.

        Args:
            edits: field_id -> source (``SAP``/``LABEL``, any case). Each pair is
                validated before it is written; an invalid value raises before any
                row is committed.
            comments: Optional field_id -> comment overrides. Fields absent here
                keep their existing comment (``NULL`` on first insert).
            updated_by: User id of the editor (XSUAA logon name, or the fixed
                ``local-developer`` / ``public`` identity), stored in
                ``UPDATED_BY`` for audit attribution.

        Returns:
            Number of fields written.

        Raises:
            ValueError: If a field id or source is malformed.
        """

        comments = comments or {}
        # Validate everything first so a bad edit never commits a partial batch.
        normalized: list[tuple[str, str, str | None]] = []
        for field_id, source in edits.items():
            fid = normalize_field_id(field_id)
            if not fid:
                raise ValueError(f"Empty field id in authority edit: {field_id!r}")
            normalized.append(
                (fid, normalize_source(source), comments.get(fid))
            )

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                for fid, source, comment in normalized:
                    if fid in comments:
                        cursor.execute(
                            """
                            UPSERT "DPP_KG_FIELD_AUTHORITY"
                              ("FIELD_ID", "AUTHORITATIVE_SOURCE", "SOURCE_COMMENT",
                               "UPDATED_BY", "UPDATED_AT")
                            VALUES (?, ?, ?, ?, CURRENT_UTCTIMESTAMP)
                            WITH PRIMARY KEY
                            """,
                            (fid, source, comment, updated_by),
                        )
                    else:
                        # Preserve any existing comment: only touch source + time.
                        cursor.execute(
                            """
                            UPSERT "DPP_KG_FIELD_AUTHORITY"
                              ("FIELD_ID", "AUTHORITATIVE_SOURCE", "UPDATED_BY",
                               "UPDATED_AT")
                            VALUES (?, ?, ?, CURRENT_UTCTIMESTAMP)
                            WITH PRIMARY KEY
                            """,
                            (fid, source, updated_by),
                        )
                connection.commit()
                return len(normalized)
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()
