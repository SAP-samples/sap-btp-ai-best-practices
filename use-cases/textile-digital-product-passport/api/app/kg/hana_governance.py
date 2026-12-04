"""Temporal field governance and immutable DPP publication queries."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Sequence

from app.kg.hana_imports import ImportRepository
from app.kg.hana_schema import _utc_naive


class GovernanceRepository(ImportRepository):
    """Add field revision, temporal projection, and DPP publication behavior."""

    def latest_revision(
        self, subject_id: str, field_id: str, view: str
    ) -> dict[str, Any] | None:
        """Return the latest committed revision for one field/view key."""

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "REVISION_ID", "REVISION_NUMBER", "VALUE_SET_HASH",
                           "GOVERNANCE_STATUS", "CREATED_AT"
                    FROM "DPP_KG_FIELD_REVISION"
                    WHERE "SUBJECT_ID" = ? AND "FIELD_ID" = ?
                      AND "VIEW_KIND" = ?
                    ORDER BY "REVISION_NUMBER" DESC, "REVISION_ID" DESC
                    LIMIT 1
                    """,
                    (subject_id, field_id, view),
                )
                row = cursor.fetchone()
                if not row:
                    return None
                return {
                    "revision_id": str(row[0]),
                    "revision_number": int(row[1]),
                    "value_set_hash": str(row[2]),
                    "governance_status": str(row[3]),
                    "created_at": row[4],
                }
            finally:
                cursor.close()

    def latest_revisions(
        self,
        keys: Sequence[tuple[str, str, str]],
    ) -> dict[tuple[str, str, str], dict[str, Any]]:
        """Return latest committed revisions for many field/view keys.

        Args:
            keys: Requested ``(subject_id, field_id, view)`` tuples.

        Returns:
            Latest revision metadata keyed by the requested tuple.

        The import bundle contains thousands of governed keys. Resolving them
        through :meth:`latest_revision` would open one TLS HANA connection per
        key, so this method reuses one connection and bounds each subject
        filter to 500 bind parameters.
        """

        requested = set(keys)
        if not requested:
            return {}
        subjects = sorted({subject_id for subject_id, _, _ in requested})
        results: dict[tuple[str, str, str], dict[str, Any]] = {}
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                for start in range(0, len(subjects), 500):
                    batch = subjects[start : start + 500]
                    placeholders = ", ".join("?" for _ in batch)
                    cursor.execute(
                        f"""
                        SELECT "REVISION_ID", "SUBJECT_ID", "FIELD_ID",
                               "VIEW_KIND", "REVISION_NUMBER",
                               "VALUE_SET_HASH", "GOVERNANCE_STATUS",
                               "CREATED_AT"
                        FROM (
                          SELECT R.*,
                                 ROW_NUMBER() OVER (
                                   PARTITION BY R."SUBJECT_ID", R."FIELD_ID",
                                                R."VIEW_KIND"
                                   ORDER BY R."REVISION_NUMBER" DESC,
                                            R."REVISION_ID" DESC
                                 ) AS "RN"
                          FROM "DPP_KG_FIELD_REVISION" R
                          WHERE R."SUBJECT_ID" IN ({placeholders})
                        )
                        WHERE "RN" = 1
                        """,
                        tuple(batch),
                    )
                    for row in cursor.fetchall():
                        key = (str(row[1]), str(row[2]), str(row[3]))
                        if key not in requested:
                            continue
                        results[key] = {
                            "revision_id": str(row[0]),
                            "revision_number": int(row[4]),
                            "value_set_hash": str(row[5]),
                            "governance_status": str(row[6]),
                            "created_at": row[7],
                        }
                return results
            finally:
                cursor.close()

    def attach_assertions_to_revision(
        self, revision_id: str, assertion_ids: Sequence[str]
    ) -> None:
        """Attach same-value provenance assertions to an existing revision.

        The revision value set remains immutable. This method only permits
        approved assertions for the same subject/field/view whose value hash
        already belongs to the selected revision.

        Args:
            revision_id: Existing selected field revision.
            assertion_ids: Later immutable assertions carrying more provenance.
        """

        unique_ids = tuple(dict.fromkeys(assertion_ids))
        if not unique_ids:
            return
        placeholders = ", ".join("?" for _ in unique_ids)
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "SUBJECT_ID", "FIELD_ID", "VIEW_KIND"
                    FROM "DPP_KG_FIELD_REVISION"
                    WHERE "REVISION_ID" = ?
                    FOR UPDATE
                    """,
                    (revision_id,),
                )
                revision = cursor.fetchone()
                if revision is None:
                    raise KeyError(revision_id)
                cursor.execute(
                    """
                    SELECT DISTINCT A."VALUE_HASH"
                    FROM "DPP_KG_FIELD_REVISION_ASSERTION" RA
                    JOIN "DPP_KG_ASSERTION" A
                      ON A."ASSERTION_ID" = RA."ASSERTION_ID"
                    WHERE RA."REVISION_ID" = ?
                    """,
                    (revision_id,),
                )
                selected_hashes = {str(row[0]) for row in cursor.fetchall()}
                cursor.execute(
                    f"""
                    SELECT "ASSERTION_ID", "SUBJECT_ID", "FIELD_ID",
                           "VIEW_KIND", "VALUE_HASH", "GOVERNANCE_STATUS"
                    FROM "DPP_KG_ASSERTION"
                    WHERE "ASSERTION_ID" IN ({placeholders})
                    """,
                    unique_ids,
                )
                assertions = cursor.fetchall()
                if len(assertions) != len(unique_ids):
                    found = {str(row[0]) for row in assertions}
                    missing = sorted(set(unique_ids) - found)
                    raise KeyError(f"Unknown assertions: {missing}")
                revision_key = tuple(str(value) for value in revision)
                for row in assertions:
                    assertion_key = tuple(str(value) for value in row[1:4])
                    if assertion_key != revision_key:
                        raise ValueError(
                            f"Assertion {row[0]} does not belong to revision "
                            f"{revision_id}"
                        )
                    if str(row[4]) not in selected_hashes:
                        raise ValueError(
                            f"Assertion {row[0]} changes revision {revision_id}"
                        )
                    if str(row[5]) != "APPROVED":
                        raise ValueError(
                            f"Assertion {row[0]} is not approved provenance"
                        )
                cursor.executemany(
                    """
                    UPSERT "DPP_KG_FIELD_REVISION_ASSERTION"
                      ("REVISION_ID", "ASSERTION_ID")
                    VALUES (?, ?)
                    WITH PRIMARY KEY
                    """,
                    [(revision_id, assertion_id) for assertion_id in unique_ids],
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def attach_revision_assertions(
        self, revision_id: str, assertion_ids: Sequence[str]
    ) -> None:
        """Attach later same-value provenance using the service-facing name."""

        self.attach_assertions_to_revision(revision_id, assertion_ids)

    def list_subject_revisions(self, subject_id: str) -> list[dict[str, Any]]:
        """Return the latest approved revision for every field and view.

        Args:
            subject_id: Product model or variant identifier.

        Returns:
            Selected revision metadata ordered by field and view.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "REVISION_ID", "FIELD_ID", "VIEW_KIND",
                           "REVISION_NUMBER", "VALUE_SET_HASH",
                           "GOVERNANCE_STATUS", "CREATED_AT",
                           "SUPERSEDES_REVISION_ID"
                    FROM (
                      SELECT R.*,
                             ROW_NUMBER() OVER (
                               PARTITION BY R."FIELD_ID", R."VIEW_KIND"
                               ORDER BY R."REVISION_NUMBER" DESC,
                                        R."CREATED_AT" DESC,
                                        R."REVISION_ID" DESC
                             ) AS "RN"
                      FROM "DPP_KG_FIELD_REVISION" R
                      WHERE R."SUBJECT_ID" = ?
                        AND R."GOVERNANCE_STATUS" = 'APPROVED'
                    )
                    WHERE "RN" = 1
                    ORDER BY "FIELD_ID", "VIEW_KIND"
                    """,
                    (subject_id,),
                )
                return [
                    {
                        "revision_id": str(row[0]),
                        "field_id": str(row[1]),
                        "view": str(row[2]),
                        "revision_number": int(row[3]),
                        "value_set_hash": str(row[4]),
                        "governance_status": str(row[5]),
                        "created_at": row[6],
                        "supersedes_revision_id": row[7],
                    }
                    for row in cursor.fetchall()
                ]
            finally:
                cursor.close()

    def get_release(
        self,
        *,
        as_of: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Return the active or historically latest successful release.

        Args:
            as_of: Optional import-finish cutoff used for temporal governance
                responses.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                where = (
                    '"STATUS" = \'SUCCEEDED\' AND "FINISHED_AT" <= ?'
                    if as_of
                    else '"IS_ACTIVE_RELEASE" = 1'
                )
                parameters = (
                    (_utc_naive(as_of),)
                    if as_of
                    else ()
                )
                cursor.execute(
                    f"""
                    SELECT "IMPORT_ID", "CONTRACT_HASH", "ONTOLOGY_GRAPH_IRI",
                           "DATA_GRAPH_IRI", "PROVENANCE_GRAPH_IRI"
                    FROM "DPP_KG_IMPORT_RUN"
                    WHERE {where}
                    ORDER BY "FINISHED_AT" DESC, "IMPORT_ID" DESC
                    LIMIT 1
                    """,
                    parameters,
                )
                row = cursor.fetchone()
                if not row:
                    return None
                return {
                    "import_id": str(row[0]),
                    "contract_hash": str(row[1]),
                    "ontology_graph_iri": str(row[2]),
                    "data_graph_iri": str(row[3]),
                    "provenance_graph_iri": str(row[4]),
                }
            finally:
                cursor.close()

    def get_active_release(self) -> dict[str, Any] | None:
        """Return current active graph and contract identifiers."""

        return self.get_release()

    def subject_exists(self, subject_type: str, subject_id: str) -> bool:
        """Return whether a model or variant focus exists in published data.

        Args:
            subject_type: Supported public subject type, ``model`` or ``variant``.
            subject_id: Exact business identifier supplied by the caller.

        Returns:
            True when the subject can be used as a validated focus hint.
        """

        if subject_type == "model":
            return self.latest_dpp_version(subject_id) is not None
        if subject_type != "variant":
            return False
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT COUNT(*)
                    FROM "DPP_KG_DPP_VERSION_FIELD"
                    WHERE "SUBJECT_ID" = ?
                    """,
                    (subject_id,),
                )
                return int(cursor.fetchone()[0]) > 0
            finally:
                cursor.close()

    def get_contracts(self, contract_hash: str) -> list[dict[str, Any]]:
        """Return all 96 field definitions for one contract revision.

        The returned dict for each field includes the promoted contract columns
        plus ``raw_contract``: the decoded ``RAW_CONTRACT_JSON`` workbook row.
        The raw payload is the only place the source ``Section`` grouping is
        retained (it is never promoted to a column), so readiness and export
        grouping read it from here.

        Args:
            contract_hash: Immutable hash identifying one contract revision.

        Returns:
            One dict per contract field, ordered by field id.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "FIELD_ID", "FIELD_NAME", "FIELD_TYPE",
                           "CARDINALITY", "GRANULARITY", "UNIT",
                           "OBLIGATION", "POC_DISPOSITION", "ACCESS_RIGHTS",
                           "SOURCE_SYSTEM", "SOURCE_FIELD", "CALCULATION",
                           "DEFINITION", "RAW_CONTRACT_JSON"
                    FROM "DPP_KG_FIELD_CONTRACT"
                    WHERE "CONTRACT_HASH" = ?
                    ORDER BY "FIELD_ID"
                    """,
                    (contract_hash,),
                )
                columns = [item[0].lower() for item in cursor.description]
                contracts: list[dict[str, Any]] = []
                for row in cursor.fetchall():
                    record = dict(zip(columns, row, strict=True))
                    raw_json = record.pop("raw_contract_json", None)
                    try:
                        record["raw_contract"] = (
                            json.loads(str(raw_json)) if raw_json else {}
                        )
                    except (TypeError, ValueError):
                        record["raw_contract"] = {}
                    contracts.append(record)
                return contracts
            finally:
                cursor.close()

    def list_model_ids(self, *, limit: int = 5000) -> list[str]:
        """Return every distinct product-model id that has a published DPP.

        Enumerates the models that back the portfolio dashboard. Every published
        product model has at least one row in ``DPP_KG_DPP_VERSION``, so a
        distinct scan of that table is the authoritative product list.

        Args:
            limit: Defensive upper bound on the number of models returned.

        Returns:
            Distinct model identifiers ordered ascending.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT DISTINCT "MODEL_ID"
                    FROM "DPP_KG_DPP_VERSION"
                    ORDER BY "MODEL_ID"
                    LIMIT ?
                    """,
                    (int(limit),),
                )
                return [str(row[0]) for row in cursor.fetchall()]
            finally:
                cursor.close()

    def get_current_field_projections(
        self,
        model_id: str,
        view: str,
        *,
        variant_id: str | None = None,
        as_of: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Return the selected approved field revisions and their provenance.

        Variant revisions override model revisions field by field. Temporal
        filtering applies to the revision, observation, and optional source
        validity interval; no mutable current flag is involved.

        Args:
            model_id: Product model subject identifier.
            view: Evidence view name.
            variant_id: Optional product variant subject identifier.
            as_of: Optional historical cutoff, defaulting to current UTC time.

        Returns:
            One projection record per selected field.
        """

        cutoff = _utc_naive(as_of or datetime.now(timezone.utc))
        subjects = (variant_id, model_id) if variant_id else (model_id,)
        subject_placeholders = ", ".join("?" for _ in subjects)
        preference_sql = (
            'CASE WHEN R."SUBJECT_ID" = ? THEN 0 ELSE 1 END,'
            if variant_id
            else ""
        )
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f"""
                    WITH ELIGIBLE AS (
                      SELECT R."REVISION_ID", R."SUBJECT_ID", R."FIELD_ID",
                             R."VIEW_KIND", R."REVISION_NUMBER",
                             R."VALUE_SET_HASH", R."GOVERNANCE_STATUS",
                             R."CREATED_AT", R."SUPERSEDES_REVISION_ID",
                             ROW_NUMBER() OVER (
                               PARTITION BY R."FIELD_ID"
                               ORDER BY {preference_sql}
                                        R."REVISION_NUMBER" DESC,
                                        R."CREATED_AT" DESC,
                                        R."REVISION_ID" DESC
                             ) AS "RN"
                      FROM "DPP_KG_FIELD_REVISION" R
                      WHERE R."SUBJECT_ID" IN ({subject_placeholders})
                        AND R."VIEW_KIND" = ?
                        AND R."GOVERNANCE_STATUS" = 'APPROVED'
                        AND R."CREATED_AT" <= ?
                        AND EXISTS (
                          SELECT 1
                          FROM "DPP_KG_FIELD_REVISION_ASSERTION" RX
                          JOIN "DPP_KG_ASSERTION" AX
                            ON AX."ASSERTION_ID" = RX."ASSERTION_ID"
                          WHERE RX."REVISION_ID" = R."REVISION_ID"
                            AND AX."GOVERNANCE_STATUS" = 'APPROVED'
                            AND AX."RECORDED_AT" <= ?
                            AND COALESCE(
                                  AX."OBSERVED_AT", AX."RECORDED_AT"
                                ) <= ?
                            AND (AX."EFFECTIVE_FROM" IS NULL
                                 OR AX."EFFECTIVE_FROM" <= ?)
                            AND (AX."EFFECTIVE_TO" IS NULL
                                 OR AX."EFFECTIVE_TO" > ?)
                        )
                    )
                    SELECT E."REVISION_ID", E."SUBJECT_ID", E."FIELD_ID",
                           E."VIEW_KIND", E."REVISION_NUMBER",
                           E."VALUE_SET_HASH", E."GOVERNANCE_STATUS",
                           E."CREATED_AT", E."SUPERSEDES_REVISION_ID",
                           A."ASSERTION_ID", A."IMPORT_ID",
                           A."NORMALIZED_VALUE_JSON", A."RAW_VALUE_JSON",
                           A."VALUE_HASH", A."UNIT", A."GRANULARITY",
                           A."OBSERVED_AT", A."RECORDED_AT",
                           A."EFFECTIVE_FROM", A."EFFECTIVE_TO",
                           A."RULE_VERSION", A."MATCH_METHOD",
                           A."CONFIDENCE", A."INFERRED",
                           A."GOVERNANCE_STATUS",
                           S."SNAPSHOT_ID", S."SOURCE_KIND", S."LOCATOR",
                           S."CONTENT_HASH", S."OBSERVED_AT",
                           SR."RECORD_ID", SR."RECORD_LOCATOR",
                           SR."NATURAL_KEY"
                    FROM ELIGIBLE E
                    JOIN "DPP_KG_FIELD_REVISION_ASSERTION" RA
                      ON RA."REVISION_ID" = E."REVISION_ID"
                    JOIN "DPP_KG_ASSERTION" A
                      ON A."ASSERTION_ID" = RA."ASSERTION_ID"
                    LEFT JOIN "DPP_KG_SOURCE_SNAPSHOT" S
                      ON S."SNAPSHOT_ID" = A."SOURCE_SNAPSHOT_ID"
                    LEFT JOIN "DPP_KG_SOURCE_RECORD" SR
                      ON SR."RECORD_ID" = A."SOURCE_RECORD_ID"
                    WHERE E."RN" = 1
                      AND A."GOVERNANCE_STATUS" = 'APPROVED'
                      AND A."RECORDED_AT" <= ?
                      AND COALESCE(A."OBSERVED_AT", A."RECORDED_AT") <= ?
                      AND (A."EFFECTIVE_FROM" IS NULL
                           OR A."EFFECTIVE_FROM" <= ?)
                      AND (A."EFFECTIVE_TO" IS NULL
                           OR A."EFFECTIVE_TO" > ?)
                    ORDER BY E."FIELD_ID", A."OBSERVED_AT" DESC,
                             A."RECORDED_AT" DESC, A."ASSERTION_ID"
                    """,
                    (
                        *((variant_id,) if variant_id else ()),
                        *subjects,
                        view,
                        cutoff,
                        cutoff,
                        cutoff,
                        cutoff,
                        cutoff,
                        cutoff,
                        cutoff,
                        cutoff,
                        cutoff,
                    ),
                )
                grouped: dict[str, dict[str, Any]] = {}
                value_keys: dict[str, set[str]] = {}
                for row in cursor.fetchall():
                    field_id = str(row[2])
                    projection = grouped.setdefault(
                        field_id,
                        {
                            "subject_id": str(row[1]),
                            "field_id": field_id,
                            "view": str(row[3]),
                            "revision_id": str(row[0]),
                            "revision_number": int(row[4]),
                            "value_set_hash": str(row[5]),
                            "governance_status": str(row[6]),
                            "revision_created_at": row[7],
                            "supersedes_revision_id": row[8],
                            "selected_values": [],
                            "assertions": [],
                        },
                    )
                    normalized_json = str(row[11])
                    seen = value_keys.setdefault(field_id, set())
                    if normalized_json not in seen:
                        projection["selected_values"].append(
                            json.loads(normalized_json)
                        )
                        seen.add(normalized_json)
                    projection["assertions"].append(
                        {
                            "assertion_id": str(row[9]),
                            "import_id": str(row[10]),
                            "normalized_value": json.loads(normalized_json),
                            "raw_value": json.loads(str(row[12]))
                            if row[12] is not None
                            else None,
                            "value_hash": str(row[13]),
                            "unit": row[14],
                            "granularity": row[15],
                            "observed_at": row[16],
                            "recorded_at": row[17],
                            "effective_from": row[18],
                            "effective_to": row[19],
                            "rule_version": row[20],
                            "match_method": row[21],
                            "confidence": float(row[22]),
                            "inferred": bool(row[23]),
                            "governance_status": str(row[24]),
                            "source": {
                                "snapshot_id": row[25],
                                "source_kind": row[26],
                                "locator": row[27],
                                "content_hash": row[28],
                                "observed_at": row[29],
                                "record_id": row[30],
                                "record_locator": row[31],
                                "natural_key": row[32],
                            },
                        }
                    )
                return list(grouped.values())
            finally:
                cursor.close()

    def get_field_projections(
        self,
        model_id: str,
        view: str,
        *,
        variant_id: str | None = None,
        as_of: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Alias the temporal projection query for API/service callers."""

        return self.get_current_field_projections(
            model_id,
            view,
            variant_id=variant_id,
            as_of=as_of,
        )

    def get_field_projection(
        self,
        subject_id: str,
        view: str,
        *,
        as_of: datetime | None = None,
        variant_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return temporal selected fields using the orchestration-facing name."""

        return self.get_current_field_projections(
            subject_id,
            view,
            variant_id=variant_id,
            as_of=as_of,
        )

    def get_dpp_field_projections(
        self,
        dpp_version_id: str,
        model_id: str,
        view: str,
        *,
        variant_id: str | None = None,
        as_of: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Return values from the exact field revisions pinned by a DPP version.

        Args:
            dpp_version_id: Immutable DPP version identifier.
            model_id: Product model subject.
            view: Evidence view name.
            variant_id: Optional exact variant whose revisions override model
                revisions.
            as_of: Optional evidence-time cutoff.
        """

        return self.get_dpp_field_projections_for_views(
            dpp_version_id,
            model_id,
            (view,),
            variant_id=variant_id,
            as_of=as_of,
        )[view]

    def get_dpp_field_projections_for_views(
        self,
        dpp_version_id: str,
        model_id: str,
        views: Sequence[str],
        *,
        variant_id: str | None = None,
        as_of: datetime | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Return pinned approved field projections for several evidence views.

        Args:
            dpp_version_id: Immutable DPP publication identifier.
            model_id: Exact 13-digit product model.
            views: Non-empty evidence-view names to load together.
            variant_id: Optional 16-digit variant overriding model fields.
            as_of: Optional evidence cutoff.

        Returns:
            Projection rows keyed by evidence view, using one HANA query.
        """

        requested_views = tuple(dict.fromkeys(str(view) for view in views))
        if not requested_views:
            return {}
        cutoff = _utc_naive(as_of or datetime.now(timezone.utc))
        subjects = (variant_id, model_id) if variant_id else (model_id,)
        subject_placeholders = ", ".join("?" for _ in subjects)
        view_placeholders = ", ".join("?" for _ in requested_views)
        preference_sql = (
            'CASE WHEN P."SUBJECT_ID" = ? THEN 0 ELSE 1 END,'
            if variant_id
            else ""
        )
        parameters: tuple[Any, ...] = (
            *((variant_id,) if variant_id else ()),
            dpp_version_id,
            *subjects,
            *requested_views,
            cutoff,
            cutoff,
            cutoff,
            cutoff,
        )
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f"""
                    WITH PINNED AS (
                      SELECT P."PUBLISHED_AT", R.*,
                             ROW_NUMBER() OVER (
                               PARTITION BY R."VIEW_KIND", R."FIELD_ID"
                               ORDER BY {preference_sql}
                                        R."REVISION_NUMBER" DESC,
                                        R."REVISION_ID" DESC
                             ) AS "RN"
                      FROM "DPP_KG_DPP_VERSION_FIELD" P
                      JOIN "DPP_KG_FIELD_REVISION" R
                        ON R."REVISION_ID" = P."REVISION_ID"
                      WHERE P."DPP_VERSION_ID" = ?
                        AND P."SUBJECT_ID" IN ({subject_placeholders})
                        AND P."VIEW_KIND" IN ({view_placeholders})
                    )
                    SELECT E."REVISION_ID", E."SUBJECT_ID", E."FIELD_ID",
                           E."VIEW_KIND", E."REVISION_NUMBER",
                           E."VALUE_SET_HASH", E."GOVERNANCE_STATUS",
                           E."CREATED_AT", E."SUPERSEDES_REVISION_ID",
                           A."ASSERTION_ID", A."IMPORT_ID",
                           A."NORMALIZED_VALUE_JSON", A."RAW_VALUE_JSON",
                           A."VALUE_HASH", A."UNIT", A."GRANULARITY",
                           A."OBSERVED_AT", A."RECORDED_AT",
                           A."EFFECTIVE_FROM", A."EFFECTIVE_TO",
                           A."RULE_VERSION", A."MATCH_METHOD",
                           A."CONFIDENCE", A."INFERRED",
                           A."GOVERNANCE_STATUS",
                           S."SNAPSHOT_ID", S."SOURCE_KIND", S."LOCATOR",
                           S."CONTENT_HASH", S."OBSERVED_AT",
                           SR."RECORD_ID", SR."RECORD_LOCATOR",
                           SR."NATURAL_KEY", E."PUBLISHED_AT"
                    FROM PINNED E
                    JOIN "DPP_KG_FIELD_REVISION_ASSERTION" RA
                      ON RA."REVISION_ID" = E."REVISION_ID"
                    JOIN "DPP_KG_ASSERTION" A
                      ON A."ASSERTION_ID" = RA."ASSERTION_ID"
                    LEFT JOIN "DPP_KG_SOURCE_SNAPSHOT" S
                      ON S."SNAPSHOT_ID" = A."SOURCE_SNAPSHOT_ID"
                    LEFT JOIN "DPP_KG_SOURCE_RECORD" SR
                      ON SR."RECORD_ID" = A."SOURCE_RECORD_ID"
                    WHERE E."RN" = 1
                      AND A."GOVERNANCE_STATUS" = 'APPROVED'
                      AND A."RECORDED_AT" <= ?
                      AND COALESCE(A."OBSERVED_AT", A."RECORDED_AT") <= ?
                      AND (A."EFFECTIVE_FROM" IS NULL
                           OR A."EFFECTIVE_FROM" <= ?)
                      AND (A."EFFECTIVE_TO" IS NULL
                           OR A."EFFECTIVE_TO" > ?)
                    ORDER BY E."VIEW_KIND", E."FIELD_ID", A."OBSERVED_AT" DESC,
                             A."RECORDED_AT" DESC, A."ASSERTION_ID"
                    """,
                    parameters,
                )
                grouped: dict[str, dict[str, dict[str, Any]]] = {
                    view: {} for view in requested_views
                }
                value_keys: dict[tuple[str, str], set[str]] = {}
                for row in cursor.fetchall():
                    view = str(row[3])
                    field_id = str(row[2])
                    projection = grouped.setdefault(view, {}).setdefault(
                        field_id,
                        {
                            "subject_id": str(row[1]),
                            "field_id": field_id,
                            "view": str(row[3]),
                            "revision_id": str(row[0]),
                            "revision_number": int(row[4]),
                            "value_set_hash": str(row[5]),
                            "governance_status": str(row[6]),
                            "revision_created_at": row[7],
                            "supersedes_revision_id": row[8],
                            "published_at": row[33],
                            "selected_values": [],
                            "assertions": [],
                        },
                    )
                    normalized_json = str(row[11])
                    seen = value_keys.setdefault((view, field_id), set())
                    if normalized_json not in seen:
                        projection["selected_values"].append(
                            json.loads(normalized_json)
                        )
                        seen.add(normalized_json)
                    projection["assertions"].append(
                        {
                            "assertion_id": str(row[9]),
                            "import_id": str(row[10]),
                            "normalized_value": json.loads(normalized_json),
                            "raw_value": json.loads(str(row[12]))
                            if row[12] is not None
                            else None,
                            "value_hash": str(row[13]),
                            "unit": row[14],
                            "granularity": row[15],
                            "observed_at": row[16],
                            "recorded_at": row[17],
                            "effective_from": row[18],
                            "effective_to": row[19],
                            "rule_version": row[20],
                            "match_method": row[21],
                            "confidence": float(row[22]),
                            "inferred": bool(row[23]),
                            "governance_status": str(row[24]),
                            "source": {
                                "snapshot_id": row[25],
                                "source_kind": row[26],
                                "locator": row[27],
                                "content_hash": row[28],
                                "observed_at": row[29],
                                "record_id": row[30],
                                "record_locator": row[31],
                                "natural_key": row[32],
                            },
                        }
                    )
                return {
                    view: list(grouped.get(view, {}).values())
                    for view in requested_views
                }
            finally:
                cursor.close()

    def get_candidate_assertions(
        self,
        import_id: str | None,
        model_id: str,
        view: str,
        *,
        variant_id: str | None = None,
        as_of: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Return non-approved evidence from one successful release.

        Args:
            import_id: Optional release whose staged assertions are in scope.
            model_id: Product model subject.
            view: Evidence view name.
            variant_id: Optional exact variant subject.
            as_of: Optional evidence-time cutoff.
        """

        return self.get_candidate_assertions_for_views(
            import_id,
            model_id,
            (view,),
            variant_id=variant_id,
            as_of=as_of,
        )[view]

    def get_candidate_assertions_for_views(
        self,
        import_id: str | None,
        model_id: str,
        views: Sequence[str],
        *,
        variant_id: str | None = None,
        as_of: datetime | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Return current non-approved assertions for several evidence views.

        Args:
            import_id: Optional successful release to scope assertions.
            model_id: Exact 13-digit product model.
            views: Non-empty evidence-view names to load together.
            variant_id: Optional 16-digit variant subject.
            as_of: Optional evidence cutoff.

        Returns:
            Candidate/rejected assertions keyed by evidence view from one query.
        """

        requested_views = tuple(dict.fromkeys(str(view) for view in views))
        if not requested_views:
            return {}
        cutoff = _utc_naive(as_of or datetime.now(timezone.utc))
        subjects = (variant_id, model_id) if variant_id else (model_id,)
        subject_placeholders = ", ".join("?" for _ in subjects)
        view_placeholders = ", ".join("?" for _ in requested_views)
        import_clause = 'AND A."IMPORT_ID" = ?' if import_id else ""
        parameters: tuple[Any, ...] = (
            *subjects,
            *((import_id,) if import_id else ()),
            *requested_views,
            cutoff,
            cutoff,
            cutoff,
            cutoff,
        )
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f"""
                    SELECT A."ASSERTION_ID", A."SUBJECT_ID", A."FIELD_ID",
                           A."VIEW_KIND", A."NORMALIZED_VALUE_JSON",
                           A."RAW_VALUE_JSON", A."UNIT", A."GRANULARITY",
                           A."OBSERVED_AT", A."RECORDED_AT",
                           A."EFFECTIVE_FROM", A."EFFECTIVE_TO",
                           A."RULE_VERSION", A."MATCH_METHOD",
                           A."CONFIDENCE", A."INFERRED",
                           A."GOVERNANCE_STATUS", S."SNAPSHOT_ID",
                           S."SOURCE_KIND", S."LOCATOR", S."CONTENT_HASH",
                           SR."RECORD_ID", SR."RECORD_LOCATOR",
                           SR."NATURAL_KEY", D."INPUT_ASSERTION_ID"
                    FROM "DPP_KG_ASSERTION" A
                    LEFT JOIN "DPP_KG_SOURCE_SNAPSHOT" S
                      ON S."SNAPSHOT_ID" = A."SOURCE_SNAPSHOT_ID"
                    LEFT JOIN "DPP_KG_SOURCE_RECORD" SR
                      ON SR."RECORD_ID" = A."SOURCE_RECORD_ID"
                    LEFT JOIN "DPP_KG_ASSERTION_DERIVATION" D
                      ON D."ASSERTION_ID" = A."ASSERTION_ID"
                    WHERE A."SUBJECT_ID" IN ({subject_placeholders})
                      {import_clause}
                      AND A."VIEW_KIND" IN ({view_placeholders})
                      AND A."GOVERNANCE_STATUS" <> 'APPROVED'
                      AND A."RECORDED_AT" <= ?
                      AND COALESCE(A."OBSERVED_AT", A."RECORDED_AT") <= ?
                      AND (A."EFFECTIVE_FROM" IS NULL
                           OR A."EFFECTIVE_FROM" <= ?)
                      AND (A."EFFECTIVE_TO" IS NULL
                           OR A."EFFECTIVE_TO" > ?)
                    ORDER BY A."VIEW_KIND", A."FIELD_ID", A."OBSERVED_AT" DESC,
                             A."RECORDED_AT" DESC, A."ASSERTION_ID",
                             D."INPUT_ASSERTION_ID"
                    """,
                    parameters,
                )
                assertions: dict[str, dict[str, dict[str, Any]]] = {
                    view: {} for view in requested_views
                }
                for row in cursor.fetchall():
                    view = str(row[3])
                    assertion_id = str(row[0])
                    assertion = assertions.setdefault(view, {}).setdefault(
                        assertion_id,
                        {
                            "assertion_id": str(row[0]),
                            "subject_id": str(row[1]),
                            "field_id": str(row[2]),
                            "view": str(row[3]),
                            "normalized_value": json.loads(str(row[4])),
                            "raw_value": json.loads(str(row[5]))
                            if row[5] is not None
                            else None,
                            "unit": row[6],
                            "granularity": row[7],
                            "observed_at": row[8],
                            "recorded_at": row[9],
                            "effective_from": row[10],
                            "effective_to": row[11],
                            "rule_version": row[12],
                            "match_method": row[13],
                            "confidence": float(row[14]),
                            "inferred": bool(row[15]),
                            "governance_status": str(row[16]),
                            "source": {
                                "snapshot_id": row[17],
                                "source_kind": row[18],
                                "locator": row[19],
                                "content_hash": row[20],
                                "record_id": row[21],
                                "record_locator": row[22],
                                "natural_key": row[23],
                            },
                            "derivation_input_assertion_ids": [],
                        },
                    )
                    if row[24] is not None:
                        assertion["derivation_input_assertion_ids"].append(
                            str(row[24])
                        )
                return {
                    view: list(assertions.get(view, {}).values())
                    for view in requested_views
                }
            finally:
                cursor.close()

    def get_field_history(
        self, subject_id: str, field_id: str, view: str
    ) -> list[dict[str, Any]]:
        """Return chronological revisions and their assertion evidence."""

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT R."REVISION_ID", R."REVISION_NUMBER",
                           R."VALUE_SET_HASH", R."GOVERNANCE_STATUS",
                           R."CREATED_AT", R."SUPERSEDES_REVISION_ID",
                           A."ASSERTION_ID", A."NORMALIZED_VALUE_JSON",
                           A."RAW_VALUE_JSON", A."OBSERVED_AT",
                           A."RECORDED_AT", A."EFFECTIVE_FROM",
                           A."EFFECTIVE_TO", A."SOURCE_SNAPSHOT_ID",
                           A."MATCH_METHOD", A."CONFIDENCE", A."INFERRED",
                           A."GOVERNANCE_STATUS", A."IMPORT_ID",
                           A."VALUE_HASH", A."UNIT", A."GRANULARITY",
                           A."RULE_VERSION", S."SOURCE_KIND", S."LOCATOR",
                           S."CONTENT_HASH", SR."RECORD_LOCATOR",
                           SR."NATURAL_KEY", D."INPUT_ASSERTION_ID"
                    FROM "DPP_KG_FIELD_REVISION" R
                    JOIN "DPP_KG_FIELD_REVISION_ASSERTION" RA
                      ON RA."REVISION_ID" = R."REVISION_ID"
                    JOIN "DPP_KG_ASSERTION" A
                      ON A."ASSERTION_ID" = RA."ASSERTION_ID"
                    LEFT JOIN "DPP_KG_SOURCE_SNAPSHOT" S
                      ON S."SNAPSHOT_ID" = A."SOURCE_SNAPSHOT_ID"
                    LEFT JOIN "DPP_KG_SOURCE_RECORD" SR
                      ON SR."RECORD_ID" = A."SOURCE_RECORD_ID"
                    LEFT JOIN "DPP_KG_ASSERTION_DERIVATION" D
                      ON D."ASSERTION_ID" = A."ASSERTION_ID"
                    WHERE R."SUBJECT_ID" = ? AND R."FIELD_ID" = ?
                      AND R."VIEW_KIND" = ?
                    ORDER BY R."REVISION_NUMBER", A."OBSERVED_AT",
                             A."ASSERTION_ID", D."INPUT_ASSERTION_ID"
                    """,
                    (subject_id, field_id, view),
                )
                grouped: dict[str, dict[str, Any]] = {}
                assertions_by_revision: dict[str, dict[str, dict[str, Any]]] = {}
                for row in cursor.fetchall():
                    revision_id = str(row[0])
                    revision = grouped.setdefault(
                        revision_id,
                        {
                            "revision_id": revision_id,
                            "revision_number": int(row[1]),
                            "value_set_hash": str(row[2]),
                            "governance_status": str(row[3]),
                            "created_at": row[4],
                            "supersedes_revision_id": row[5],
                            "assertions": [],
                        },
                    )
                    by_assertion = assertions_by_revision.setdefault(revision_id, {})
                    assertion_id = str(row[6])
                    assertion = by_assertion.get(assertion_id)
                    if assertion is None:
                        assertion = {
                            "assertion_id": str(row[6]),
                            "normalized_value": json.loads(str(row[7])),
                            "raw_value": json.loads(str(row[8])) if row[8] else None,
                            "observed_at": row[9],
                            "recorded_at": row[10],
                            "effective_from": row[11],
                            "effective_to": row[12],
                            "source_snapshot_id": row[13],
                            "match_method": row[14],
                            "confidence": float(row[15]),
                            "inferred": bool(row[16]),
                            "governance_status": str(row[17]),
                            "import_id": str(row[18]),
                            "value_hash": str(row[19]),
                            "unit": row[20],
                            "granularity": row[21],
                            "rule_version": row[22],
                            "source": {
                                "snapshot_id": row[13],
                                "source_kind": row[23],
                                "locator": row[24],
                                "content_hash": row[25],
                                "record_locator": row[26],
                                "natural_key": row[27],
                            },
                            "derivation_input_assertion_ids": [],
                        }
                        by_assertion[assertion_id] = assertion
                        revision["assertions"].append(assertion)
                    if row[28] is not None:
                        assertion["derivation_input_assertion_ids"].append(
                            str(row[28])
                        )
                return list(grouped.values())
            finally:
                cursor.close()

    def save_dpp_version(
        self,
        *,
        version_id: str,
        dpp_uuid: str,
        model_id: str,
        version: str,
        contract_hash: str,
        projection_hash: str,
        issued_at: datetime,
        updated_at: datetime,
        revisions: Sequence[tuple[str, str, str, str]],
    ) -> None:
        """Persist one immutable DPP version and its selected field revisions."""

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    INSERT INTO "DPP_KG_DPP_VERSION"
                      ("DPP_VERSION_ID", "DPP_UUID", "MODEL_ID", "VERSION",
                       "CONTRACT_HASH", "PROJECTION_HASH", "ISSUED_AT",
                       "UPDATED_AT")
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        version_id,
                        dpp_uuid,
                        model_id,
                        version,
                        contract_hash,
                        projection_hash,
                        _utc_naive(issued_at),
                        _utc_naive(updated_at),
                    ),
                )
                if revisions:
                    cursor.executemany(
                        """
                        INSERT INTO "DPP_KG_DPP_VERSION_FIELD"
                          ("DPP_VERSION_ID", "SUBJECT_ID", "FIELD_ID",
                           "VIEW_KIND", "REVISION_ID", "PUBLISHED_AT")
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                version_id,
                                subject_id,
                                field_id,
                                view,
                                revision_id,
                                _utc_naive(updated_at),
                            )
                            for subject_id, field_id, view, revision_id in revisions
                        ],
                    )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def latest_dpp_version(
        self,
        model_id: str,
        *,
        as_of: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Return the newest immutable DPP version at an optional cutoff.

        Args:
            model_id: Product model identifier.
            as_of: Optional publication-time cutoff for historical projection.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cutoff_clause = ' AND "UPDATED_AT" <= ?' if as_of else ""
                parameters: tuple[Any, ...] = (
                    (model_id, _utc_naive(as_of))
                    if as_of
                    else (model_id,)
                )
                cursor.execute(
                    f"""
                    SELECT "DPP_VERSION_ID", "DPP_UUID", "VERSION",
                           "CONTRACT_HASH", "PROJECTION_HASH", "ISSUED_AT",
                           "UPDATED_AT"
                    FROM "DPP_KG_DPP_VERSION"
                    WHERE "MODEL_ID" = ?
                    {cutoff_clause}
                    ORDER BY "UPDATED_AT" DESC, "DPP_VERSION_ID" DESC
                    LIMIT 1
                    """,
                    parameters,
                )
                row = cursor.fetchone()
                if not row:
                    return None
                result = {
                    "dpp_version_id": str(row[0]),
                    "dpp_uuid": str(row[1]),
                    "version": str(row[2]),
                    "contract_hash": str(row[3]),
                    "projection_hash": str(row[4]),
                    "issued_at": row[5],
                    "updated_at": row[6],
                }
                cursor.execute(
                    """
                    SELECT "SUBJECT_ID", "FIELD_ID", "VIEW_KIND",
                           "REVISION_ID", "PUBLISHED_AT"
                    FROM "DPP_KG_DPP_VERSION_FIELD"
                    WHERE "DPP_VERSION_ID" = ?
                    ORDER BY "SUBJECT_ID", "FIELD_ID", "VIEW_KIND"
                    """,
                    (result["dpp_version_id"],),
                )
                result["field_revisions"] = [
                    {
                        "subject_id": str(pin[0]),
                        "field_id": str(pin[1]),
                        "view": str(pin[2]),
                        "revision_id": str(pin[3]),
                        "published_at": pin[4],
                    }
                    for pin in cursor.fetchall()
                ]
                return result
            finally:
                cursor.close()

    def get_variant_summaries(
        self,
        dpp_version_id: str,
        model_id: str,
        *,
        as_of: datetime | None = None,
    ) -> list[dict[str, str | None]]:
        """Return current size and EAN labels for one model's variants.

        Args:
            dpp_version_id: Immutable publication whose variant pins are read.
            model_id: Exact 13-digit parent material identifier.
            as_of: Optional evidence cutoff, defaulting to current UTC time.

        Returns:
            Stable 16-digit variant rows. A size or EAN is ``None`` when no
            approved scalar exists or multiple pinned values conflict.
        """

        cutoff = _utc_naive(as_of or datetime.now(timezone.utc))
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT DISTINCT "SUBJECT_ID"
                    FROM "DPP_KG_DPP_VERSION_FIELD"
                    WHERE "DPP_VERSION_ID" = ?
                      AND "SUBJECT_ID" LIKE ?
                      AND LENGTH("SUBJECT_ID") = 16
                    ORDER BY "SUBJECT_ID"
                    """,
                    (dpp_version_id, f"{model_id}%"),
                )
                variants = [str(row[0]) for row in cursor.fetchall()]
                summaries = {
                    variant: {"variant_id": variant, "size": None, "ean": None}
                    for variant in variants
                }
                if not variants:
                    return []

                placeholders = ", ".join("?" for _ in variants)
                cursor.execute(
                    f"""
                    SELECT P."SUBJECT_ID", P."FIELD_ID",
                           A."NORMALIZED_VALUE_JSON"
                    FROM "DPP_KG_DPP_VERSION_FIELD" P
                    JOIN "DPP_KG_FIELD_REVISION" R
                      ON R."REVISION_ID" = P."REVISION_ID"
                    JOIN "DPP_KG_FIELD_REVISION_ASSERTION" RA
                      ON RA."REVISION_ID" = R."REVISION_ID"
                    JOIN "DPP_KG_ASSERTION" A
                      ON A."ASSERTION_ID" = RA."ASSERTION_ID"
                    WHERE P."DPP_VERSION_ID" = ?
                      AND P."SUBJECT_ID" IN ({placeholders})
                      AND P."VIEW_KIND" = 'current'
                      AND P."FIELD_ID" IN ('F009', 'F071')
                      AND R."GOVERNANCE_STATUS" = 'APPROVED'
                      AND A."GOVERNANCE_STATUS" = 'APPROVED'
                      AND A."RECORDED_AT" <= ?
                      AND COALESCE(A."OBSERVED_AT", A."RECORDED_AT") <= ?
                      AND (A."EFFECTIVE_FROM" IS NULL
                           OR A."EFFECTIVE_FROM" <= ?)
                      AND (A."EFFECTIVE_TO" IS NULL
                           OR A."EFFECTIVE_TO" > ?)
                    ORDER BY P."SUBJECT_ID", P."FIELD_ID", A."ASSERTION_ID"
                    """,
                    (dpp_version_id, *variants, cutoff, cutoff, cutoff, cutoff),
                )
                values: dict[tuple[str, str], set[str]] = {}
                for subject_id, field_id, normalized_json in cursor.fetchall():
                    values.setdefault((str(subject_id), str(field_id)), set()).add(
                        str(normalized_json)
                    )
                for (subject_id, field_id), encoded_values in values.items():
                    if len(encoded_values) != 1:
                        continue
                    value = json.loads(next(iter(encoded_values)))
                    key = "ean" if field_id == "F009" else "size"
                    summaries[subject_id][key] = (
                        None if value is None else str(value)
                    )
                return list(summaries.values())
            finally:
                cursor.close()

    def get_variant_field_availability(
        self,
        dpp_version_id: str,
        model_id: str,
        views: Sequence[str],
        field_ids: Sequence[str],
        *,
        as_of: datetime | None = None,
    ) -> dict[str, dict[str, list[str]]]:
        """Return approved variant IDs that supply each requested field/view.

        Args:
            dpp_version_id: Immutable publication that pins approved revisions.
            model_id: Exact 13-digit parent material identifier.
            views: Evidence views requested by the product comparison.
            field_ids: Contract fields whose missing values need a sibling hint.
            as_of: Optional evidence cutoff, defaulting to current UTC time.

        Returns:
            ``{view: {field_id: [variant_id, ...]}}`` in stable identifier
            order. Only active approved values are returned; this is an
            availability signal, not a value roll-up.
        """

        requested_views = tuple(dict.fromkeys(str(view) for view in views))
        requested_fields = tuple(dict.fromkeys(str(field_id) for field_id in field_ids))
        result = {view: {} for view in requested_views}
        if not requested_views or not requested_fields:
            return result

        cutoff = _utc_naive(as_of or datetime.now(timezone.utc))
        view_placeholders = ", ".join("?" for _ in requested_views)
        field_placeholders = ", ".join("?" for _ in requested_fields)
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f"""
                    SELECT DISTINCT P."VIEW_KIND", P."FIELD_ID", P."SUBJECT_ID"
                    FROM "DPP_KG_DPP_VERSION_FIELD" P
                    JOIN "DPP_KG_FIELD_REVISION" R
                      ON R."REVISION_ID" = P."REVISION_ID"
                    JOIN "DPP_KG_FIELD_REVISION_ASSERTION" RA
                      ON RA."REVISION_ID" = R."REVISION_ID"
                    JOIN "DPP_KG_ASSERTION" A
                      ON A."ASSERTION_ID" = RA."ASSERTION_ID"
                    WHERE P."DPP_VERSION_ID" = ?
                      AND P."SUBJECT_ID" LIKE ?
                      AND LENGTH(P."SUBJECT_ID") = 16
                      AND P."VIEW_KIND" IN ({view_placeholders})
                      AND P."FIELD_ID" IN ({field_placeholders})
                      AND R."GOVERNANCE_STATUS" = 'APPROVED'
                      AND A."GOVERNANCE_STATUS" = 'APPROVED'
                      AND A."RECORDED_AT" <= ?
                      AND COALESCE(A."OBSERVED_AT", A."RECORDED_AT") <= ?
                      AND (A."EFFECTIVE_FROM" IS NULL
                           OR A."EFFECTIVE_FROM" <= ?)
                      AND (A."EFFECTIVE_TO" IS NULL
                           OR A."EFFECTIVE_TO" > ?)
                    ORDER BY P."VIEW_KIND", P."FIELD_ID", P."SUBJECT_ID"
                    """,
                    (
                        dpp_version_id,
                        f"{model_id}%",
                        *requested_views,
                        *requested_fields,
                        cutoff,
                        cutoff,
                        cutoff,
                        cutoff,
                    ),
                )
                for view, field_id, variant_id in cursor.fetchall():
                    result.setdefault(str(view), {}).setdefault(str(field_id), []).append(
                        str(variant_id)
                    )
                return result
            finally:
                cursor.close()

    def get_variant_field_availability_bulk(
        self,
        dpp_version_ids: Sequence[str],
        field_ids: Sequence[str],
        view: str,
        *,
        as_of: datetime | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Return per-model variant enumeration + field availability, in bulk.

        Portfolio-wide equivalent of :meth:`get_variant_field_availability`. Two
        batched queries (mirroring :meth:`get_portfolio_field_inputs`) list, for
        the given view, every 16-digit variant per model and which variants
        supply an approved value for each requested field. It returns an
        availability signal only, never values.

        Args:
            dpp_version_ids: Latest immutable DPP versions included in the view.
            field_ids: Variant-critical fields whose per-variant coverage is
                needed (e.g. ``["F009", "F071"]``).
            view: Evidence view applied to every product.
            as_of: Optional evidence-time cutoff, defaulting to current UTC time.

        Returns:
            ``model_id -> {"variant_ids": [...], "available": {field_id: [variant_id, ...]}}``
            in stable identifier order. Models with no variants are absent.
        """

        requested = sorted(set(dpp_version_ids))
        requested_fields = tuple(dict.fromkeys(str(field_id) for field_id in field_ids))
        if not requested or not requested_fields:
            return {}
        cutoff = _utc_naive(as_of or datetime.now(timezone.utc))
        field_placeholders = ", ".join("?" for _ in requested_fields)
        results: dict[str, dict[str, Any]] = {}

        def model_entry(model_id: str) -> dict[str, Any]:
            """Return the mutable accumulator for one model's variant data."""

            return results.setdefault(
                model_id, {"variant_ids": [], "available": {}}
            )

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                for start in range(0, len(requested), 500):
                    batch = requested[start : start + 500]
                    placeholders = ", ".join("?" for _ in batch)

                    # 1) Enumerate every 16-digit variant pinned in this view.
                    cursor.execute(
                        f"""
                        SELECT DISTINCT D."MODEL_ID", P."SUBJECT_ID"
                        FROM "DPP_KG_DPP_VERSION_FIELD" P
                        JOIN "DPP_KG_DPP_VERSION" D
                          ON D."DPP_VERSION_ID" = P."DPP_VERSION_ID"
                        WHERE P."DPP_VERSION_ID" IN ({placeholders})
                          AND P."VIEW_KIND" = ?
                          AND LENGTH(P."SUBJECT_ID") = 16
                        ORDER BY D."MODEL_ID", P."SUBJECT_ID"
                        """,
                        (*batch, view),
                    )
                    for model_id, variant_id in cursor.fetchall():
                        model_entry(str(model_id))["variant_ids"].append(
                            str(variant_id)
                        )

                    # 2) Which variants supply an approved value per field.
                    cursor.execute(
                        f"""
                        SELECT DISTINCT D."MODEL_ID", P."FIELD_ID", P."SUBJECT_ID"
                        FROM "DPP_KG_DPP_VERSION_FIELD" P
                        JOIN "DPP_KG_DPP_VERSION" D
                          ON D."DPP_VERSION_ID" = P."DPP_VERSION_ID"
                        JOIN "DPP_KG_FIELD_REVISION" R
                          ON R."REVISION_ID" = P."REVISION_ID"
                        JOIN "DPP_KG_FIELD_REVISION_ASSERTION" RA
                          ON RA."REVISION_ID" = R."REVISION_ID"
                        JOIN "DPP_KG_ASSERTION" A
                          ON A."ASSERTION_ID" = RA."ASSERTION_ID"
                        WHERE P."DPP_VERSION_ID" IN ({placeholders})
                          AND P."VIEW_KIND" = ?
                          AND LENGTH(P."SUBJECT_ID") = 16
                          AND P."FIELD_ID" IN ({field_placeholders})
                          AND R."GOVERNANCE_STATUS" = 'APPROVED'
                          AND A."GOVERNANCE_STATUS" = 'APPROVED'
                          AND A."RECORDED_AT" <= ?
                          AND COALESCE(A."OBSERVED_AT", A."RECORDED_AT") <= ?
                          AND (A."EFFECTIVE_FROM" IS NULL
                               OR A."EFFECTIVE_FROM" <= ?)
                          AND (A."EFFECTIVE_TO" IS NULL
                               OR A."EFFECTIVE_TO" > ?)
                        ORDER BY D."MODEL_ID", P."FIELD_ID", P."SUBJECT_ID"
                        """,
                        (
                            *batch,
                            view,
                            *requested_fields,
                            cutoff,
                            cutoff,
                            cutoff,
                            cutoff,
                        ),
                    )
                    for model_id, field_id, variant_id in cursor.fetchall():
                        entry = model_entry(str(model_id))
                        entry["available"].setdefault(str(field_id), []).append(
                            str(variant_id)
                        )
                return results
            finally:
                cursor.close()

    def latest_dpp_versions(
        self,
        model_ids: Sequence[str],
    ) -> dict[str, dict[str, Any]]:
        """Return latest immutable DPP metadata for many product models.

        Args:
            model_ids: Product model identifiers to resolve.

        Returns:
            Latest publication metadata keyed by model ID.
        """

        requested = sorted(set(model_ids))
        if not requested:
            return {}
        results: dict[str, dict[str, Any]] = {}
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                for start in range(0, len(requested), 500):
                    batch = requested[start : start + 500]
                    placeholders = ", ".join("?" for _ in batch)
                    cursor.execute(
                        f"""
                        SELECT "MODEL_ID", "DPP_VERSION_ID", "DPP_UUID",
                               "VERSION", "CONTRACT_HASH", "PROJECTION_HASH",
                               "ISSUED_AT", "UPDATED_AT"
                        FROM (
                          SELECT D.*,
                                 ROW_NUMBER() OVER (
                                   PARTITION BY D."MODEL_ID"
                                   ORDER BY D."UPDATED_AT" DESC,
                                            D."DPP_VERSION_ID" DESC
                                 ) AS "RN"
                          FROM "DPP_KG_DPP_VERSION" D
                          WHERE D."MODEL_ID" IN ({placeholders})
                        )
                        WHERE "RN" = 1
                        """,
                        tuple(batch),
                    )
                    for row in cursor.fetchall():
                        model_id = str(row[0])
                        results[model_id] = {
                            "dpp_version_id": str(row[1]),
                            "dpp_uuid": str(row[2]),
                            "version": str(row[3]),
                            "contract_hash": str(row[4]),
                            "projection_hash": str(row[5]),
                            "issued_at": row[6],
                            "updated_at": row[7],
                        }
                return results
            finally:
                cursor.close()

    def get_portfolio_field_inputs(
        self,
        dpp_version_ids: Sequence[str],
        active_import_id: str,
        view: str,
        *,
        as_of: datetime | None = None,
    ) -> dict[str, dict[str, dict[str, Any]]]:
        """Return minimal field inputs for portfolio-wide readiness scoring.

        The product-detail projection includes provenance, source records, and
        raw values. The portfolio needs only normalized approved values and the
        governance states of current non-approved assertions. Reading those for
        every model in two bounded queries avoids the per-product HANA loop.

        Args:
            dpp_version_ids: Latest immutable DPP versions included in the view.
            active_import_id: Active import used to scope candidate assertions.
            view: Evidence view applied to every product model.
            as_of: Optional evidence-time cutoff, defaulting to current UTC time.

        Returns:
            Nested ``model_id -> field_id`` inputs containing approved normalized
            assertions, revision governance, and candidate governance statuses.
        """

        requested = sorted(set(dpp_version_ids))
        if not requested:
            return {}
        cutoff = _utc_naive(as_of or datetime.now(timezone.utc))
        results: dict[str, dict[str, dict[str, Any]]] = {}

        def field_input(model_id: str, field_id: str) -> dict[str, Any]:
            """Return the mutable accumulator for one portfolio field."""

            return results.setdefault(model_id, {}).setdefault(
                field_id,
                {
                    "assertions": [],
                    "revision_governance_status": None,
                    "candidate_governance_statuses": [],
                },
            )

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                for start in range(0, len(requested), 500):
                    batch = requested[start : start + 500]
                    placeholders = ", ".join("?" for _ in batch)
                    cursor.execute(
                        f"""
                        SELECT D."MODEL_ID", P."FIELD_ID",
                               R."GOVERNANCE_STATUS",
                               A."NORMALIZED_VALUE_JSON"
                        FROM "DPP_KG_DPP_VERSION_FIELD" P
                        JOIN "DPP_KG_DPP_VERSION" D
                          ON D."DPP_VERSION_ID" = P."DPP_VERSION_ID"
                         AND D."MODEL_ID" = P."SUBJECT_ID"
                        JOIN "DPP_KG_FIELD_REVISION" R
                          ON R."REVISION_ID" = P."REVISION_ID"
                        JOIN "DPP_KG_FIELD_REVISION_ASSERTION" RA
                          ON RA."REVISION_ID" = R."REVISION_ID"
                        JOIN "DPP_KG_ASSERTION" A
                          ON A."ASSERTION_ID" = RA."ASSERTION_ID"
                        WHERE P."DPP_VERSION_ID" IN ({placeholders})
                          AND P."VIEW_KIND" = ?
                          AND A."GOVERNANCE_STATUS" = 'APPROVED'
                          AND A."RECORDED_AT" <= ?
                          AND COALESCE(A."OBSERVED_AT", A."RECORDED_AT") <= ?
                          AND (A."EFFECTIVE_FROM" IS NULL
                               OR A."EFFECTIVE_FROM" <= ?)
                          AND (A."EFFECTIVE_TO" IS NULL
                               OR A."EFFECTIVE_TO" > ?)
                        ORDER BY D."MODEL_ID", P."FIELD_ID",
                                 A."OBSERVED_AT" DESC, A."RECORDED_AT" DESC,
                                 A."ASSERTION_ID"
                        """,
                        (*batch, view, cutoff, cutoff, cutoff, cutoff),
                    )
                    for row in cursor.fetchall():
                        item = field_input(str(row[0]), str(row[1]))
                        item["revision_governance_status"] = str(row[2])
                        item["assertions"].append(
                            {"normalized_value": json.loads(str(row[3]))}
                        )

                    cursor.execute(
                        f"""
                        SELECT A."SUBJECT_ID", A."FIELD_ID",
                               A."GOVERNANCE_STATUS"
                        FROM "DPP_KG_ASSERTION" A
                        JOIN "DPP_KG_DPP_VERSION" D
                          ON D."MODEL_ID" = A."SUBJECT_ID"
                        WHERE D."DPP_VERSION_ID" IN ({placeholders})
                          AND A."IMPORT_ID" = ?
                          AND A."VIEW_KIND" = ?
                          AND A."GOVERNANCE_STATUS" <> 'APPROVED'
                          AND A."RECORDED_AT" <= ?
                          AND COALESCE(A."OBSERVED_AT", A."RECORDED_AT") <= ?
                          AND (A."EFFECTIVE_FROM" IS NULL
                               OR A."EFFECTIVE_FROM" <= ?)
                          AND (A."EFFECTIVE_TO" IS NULL
                               OR A."EFFECTIVE_TO" > ?)
                        ORDER BY A."SUBJECT_ID", A."FIELD_ID",
                                 A."ASSERTION_ID"
                        """,
                        (
                            *batch,
                            active_import_id,
                            view,
                            cutoff,
                            cutoff,
                            cutoff,
                            cutoff,
                        ),
                    )
                    for row in cursor.fetchall():
                        field_input(str(row[0]), str(row[1]))[
                            "candidate_governance_statuses"
                        ].append(str(row[2]))
                return results
            finally:
                cursor.close()
