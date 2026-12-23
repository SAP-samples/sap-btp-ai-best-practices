"""HANA persistence for asynchronous quality-report ingestion jobs.

``QualityRepository`` owns the ``DPP_KG_QUALITY_JOB`` table and is the
quality-side analog of the import repository in :mod:`app.kg.hana_imports`. It is
deliberately independent of the DPP import machinery:

* **No single-active guard.** Unlike ``create_import`` (which rejects a second
  active full import), quality jobs run concurrently and alongside DPP imports.
* **Report-number supersession.** Successful jobs remain additive across distinct
  reports, while a newer successful ingestion deactivates and removes the prior
  graphs for the same report number.

``active_quality_graphs`` returns every live report's graph triple so the QA
layer can union them into the SPARQL scope.
"""

from __future__ import annotations

import json
from typing import Any

from hdbcli import dbapi

from app.kg.domain import ImportStatus
from app.kg.hana_graph import GraphRepository

# Terminal states a quality job may complete into.
_TERMINAL_STATUSES = {ImportStatus.SUCCEEDED.value, ImportStatus.FAILED.value}

# Quality-specific review-gate states (not part of the DPP-import ImportStatus).
# Flow: QUEUED -> RUNNING -> AWAITING_REVIEW -> COMMITTING -> SUCCEEDED/FAILED.
QUALITY_AWAITING_REVIEW = "AWAITING_REVIEW"
QUALITY_COMMITTING = "COMMITTING"

# Column order used by SELECT * style reads, kept in one place for get/list.
_JOB_COLUMNS = (
    "JOB_ID",
    "STATUS",
    "PDF_FILENAME",
    "PDF_SHA256",
    "MIME_TYPE",
    "REPORT_NUMBER",
    "MATERIAL_ID",
    "SUBJECT_TYPE",
    "SUBJECT_IRI",
    "PRODUCT_RESOLVED",
    "ONTOLOGY_GRAPH_IRI",
    "DATA_GRAPH_IRI",
    "PROVENANCE_GRAPH_IRI",
    "OBSERVATION_COUNT",
    "IS_ACTIVE_RELEASE",
    "PROGRESS_CURRENT",
    "PROGRESS_TOTAL",
    "FINDING",
    "ERROR_MESSAGE",
    "EXTRACTED_REPORT_JSON",
    "RESOLUTION_JSON",
    "CREATED_AT",
    "STARTED_AT",
    "FINISHED_AT",
    "REQUESTED_BY",
    "REVIEWED_BY",
    "REVIEWED_AT",
)


class QualityRepository(GraphRepository):
    """Persist and query asynchronous quality-report ingestion jobs."""

    def create_quality_job(
        self,
        job_id: str,
        *,
        pdf_filename: str,
        pdf_sha256: str,
        mime_type: str | None = None,
        requested_by: str | None = None,
    ) -> dict[str, Any]:
        """Insert one queued quality-report job.

        Args:
            job_id: Preallocated job identifier (shared with upload staging).
            pdf_filename: Original PDF filename.
            pdf_sha256: SHA-256 of the uploaded PDF bytes.
            mime_type: Document MIME type, if known.
            requested_by: User id that requested the job (XSUAA logon name,
                ``local-developer``, ``public`` or ``cli``); used for the
                owner check on reads and for audit attribution.

        Returns:
            The persisted queued job row.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    INSERT INTO "DPP_KG_QUALITY_JOB"
                      ("JOB_ID", "STATUS", "PDF_FILENAME", "PDF_SHA256",
                       "MIME_TYPE", "REQUESTED_BY")
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        ImportStatus.QUEUED.value,
                        pdf_filename,
                        pdf_sha256,
                        mime_type,
                        requested_by,
                    ),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()
        return self.get_quality_job(job_id)

    def claim_quality_job(self, job_id: str) -> bool:
        """Atomically move one queued quality job to running state.

        Args:
            job_id: Quality-report job identifier.

        Returns:
            True if this call transitioned the job from QUEUED to RUNNING.

        Raises:
            KeyError: If the job does not exist.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "STATUS" FROM "DPP_KG_QUALITY_JOB"
                    WHERE "JOB_ID" = ?
                    FOR UPDATE
                    """,
                    (job_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    raise KeyError(job_id)
                claimed = str(row[0]) == ImportStatus.QUEUED.value
                if claimed:
                    cursor.execute(
                        """
                        UPDATE "DPP_KG_QUALITY_JOB"
                        SET "STATUS" = 'RUNNING',
                            "STARTED_AT" = CURRENT_UTCTIMESTAMP
                        WHERE "JOB_ID" = ?
                        """,
                        (job_id,),
                    )
                connection.commit()
                return claimed
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def update_quality_job_resolution(
        self,
        job_id: str,
        *,
        report_number: str | None,
        material_id: str | None,
        subject_type: str | None,
        subject_iri: str | None,
        product_resolved: bool,
        finding: str | None,
        extracted_report: Any,
        resolution: Any,
    ) -> None:
        """Persist extraction/resolution outcomes for one running job.

        Used by the one-shot (no review) flow. The extracted report and its
        resolution are stored like a draft's so the committed report can later
        be re-read, e.g. to derive the quality-report DPP evidence view.

        Args:
            job_id: Quality-report job identifier.
            report_number: QR1 report number, if extracted.
            material_id: Resolved material id.
            subject_type: ``product_model``/``product_variant`` or ``None``.
            subject_iri: DPP product IRI the sample represents, or ``None``.
            product_resolved: Whether the product exists in the active DPP release.
            finding: Human-readable resolution note, if any.
            extracted_report: ``QualityReport.model_dump()`` of the extraction.
            resolution: Serialized product resolution (links + finding).
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    UPDATE "DPP_KG_QUALITY_JOB"
                    SET "REPORT_NUMBER" = ?,
                        "MATERIAL_ID" = ?,
                        "SUBJECT_TYPE" = ?,
                        "SUBJECT_IRI" = ?,
                        "PRODUCT_RESOLVED" = ?,
                        "FINDING" = ?,
                        "EXTRACTED_REPORT_JSON" = ?,
                        "RESOLUTION_JSON" = ?
                    WHERE "JOB_ID" = ?
                    """,
                    (
                        report_number,
                        material_id,
                        subject_type,
                        subject_iri,
                        1 if product_resolved else 0,
                        finding,
                        json.dumps(extracted_report, default=str),
                        json.dumps(resolution, default=str),
                        job_id,
                    ),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def save_quality_draft(
        self,
        job_id: str,
        *,
        extracted_report: dict[str, Any],
        resolution: dict[str, Any],
        report_number: str | None,
        material_id: str | None,
        subject_type: str | None,
        subject_iri: str | None,
        product_resolved: bool,
        finding: str | None,
    ) -> None:
        """Persist an extracted draft and move the job to AWAITING_REVIEW.

        Stores the full extracted report and product resolution as JSON so the
        confirm step can rebuild the RDF without re-reading the PDF, and records
        the resolution summary columns for polling/override display.

        Args:
            job_id: Quality-report job identifier.
            extracted_report: ``QualityReport.model_dump()`` of the extraction.
            resolution: Serialized resolution (all links + finding).
            report_number: Extracted report number.
            material_id: Resolved (possibly overridden) material id text.
            subject_type: Primary subject type or ``None``.
            subject_iri: Primary subject IRI or ``None``.
            product_resolved: Whether the primary product exists in active DPP.
            finding: Resolution summary note.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    UPDATE "DPP_KG_QUALITY_JOB"
                    SET "STATUS" = ?,
                        "EXTRACTED_REPORT_JSON" = ?,
                        "RESOLUTION_JSON" = ?,
                        "REPORT_NUMBER" = ?,
                        "MATERIAL_ID" = ?,
                        "SUBJECT_TYPE" = ?,
                        "SUBJECT_IRI" = ?,
                        "PRODUCT_RESOLVED" = ?,
                        "FINDING" = ?
                    WHERE "JOB_ID" = ?
                    """,
                    (
                        QUALITY_AWAITING_REVIEW,
                        json.dumps(extracted_report, default=str),
                        json.dumps(resolution, default=str),
                        report_number,
                        material_id,
                        subject_type,
                        subject_iri,
                        1 if product_resolved else 0,
                        finding,
                        job_id,
                    ),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def update_quality_draft_resolution(
        self,
        job_id: str,
        *,
        resolution: dict[str, Any],
        report_number: str | None,
        material_id: str | None,
        subject_type: str | None,
        subject_iri: str | None,
        product_resolved: bool,
        finding: str | None,
        extracted_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Apply a reviewer override to a draft, guarded to AWAITING_REVIEW.

        Re-resolution is performed by the caller; this persists the new
        resolution (and optionally the amended extracted report, when the
        material id was changed) only while the job is still awaiting review.

        Args:
            job_id: Quality-report job identifier.
            resolution: Recomputed serialized resolution.
            report_number: Possibly-overridden report number.
            material_id: Possibly-overridden material id text.
            subject_type: New primary subject type or ``None``.
            subject_iri: New primary subject IRI or ``None``.
            product_resolved: Whether the new primary exists in active DPP.
            finding: New resolution summary note.
            extracted_report: Amended report dump when the material id changed.

        Returns:
            The updated job row.

        Raises:
            KeyError: If the job does not exist.
            ValueError: If the job is not in AWAITING_REVIEW.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "STATUS" FROM "DPP_KG_QUALITY_JOB"
                    WHERE "JOB_ID" = ?
                    FOR UPDATE
                    """,
                    (job_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    raise KeyError(job_id)
                if str(row[0]) != QUALITY_AWAITING_REVIEW:
                    raise ValueError(
                        f"Job {job_id} is not awaiting review (status {row[0]})"
                    )
                if extracted_report is not None:
                    cursor.execute(
                        """
                        UPDATE "DPP_KG_QUALITY_JOB"
                        SET "EXTRACTED_REPORT_JSON" = ?,
                            "RESOLUTION_JSON" = ?,
                            "REPORT_NUMBER" = ?,
                            "MATERIAL_ID" = ?,
                            "SUBJECT_TYPE" = ?,
                            "SUBJECT_IRI" = ?,
                            "PRODUCT_RESOLVED" = ?,
                            "FINDING" = ?
                        WHERE "JOB_ID" = ?
                        """,
                        (
                            json.dumps(extracted_report, default=str),
                            json.dumps(resolution, default=str),
                            report_number,
                            material_id,
                            subject_type,
                            subject_iri,
                            1 if product_resolved else 0,
                            finding,
                            job_id,
                        ),
                    )
                else:
                    cursor.execute(
                        """
                        UPDATE "DPP_KG_QUALITY_JOB"
                        SET "RESOLUTION_JSON" = ?,
                            "REPORT_NUMBER" = ?,
                            "MATERIAL_ID" = ?,
                            "SUBJECT_TYPE" = ?,
                            "SUBJECT_IRI" = ?,
                            "PRODUCT_RESOLVED" = ?,
                            "FINDING" = ?
                        WHERE "JOB_ID" = ?
                        """,
                        (
                            json.dumps(resolution, default=str),
                            report_number,
                            material_id,
                            subject_type,
                            subject_iri,
                            1 if product_resolved else 0,
                            finding,
                            job_id,
                        ),
                    )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()
        return self.get_quality_job(job_id)

    def begin_quality_commit(self, job_id: str) -> bool:
        """Atomically move an awaiting-review job into COMMITTING.

        Args:
            job_id: Quality-report job identifier.

        Returns:
            True if this call transitioned AWAITING_REVIEW -> COMMITTING.

        Raises:
            KeyError: If the job does not exist.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "STATUS" FROM "DPP_KG_QUALITY_JOB"
                    WHERE "JOB_ID" = ?
                    FOR UPDATE
                    """,
                    (job_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    raise KeyError(job_id)
                claimed = str(row[0]) == QUALITY_AWAITING_REVIEW
                if claimed:
                    cursor.execute(
                        """
                        UPDATE "DPP_KG_QUALITY_JOB"
                        SET "STATUS" = ?
                        WHERE "JOB_ID" = ?
                        """,
                        (QUALITY_COMMITTING, job_id),
                    )
                connection.commit()
                return claimed
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def subjects_with_article_prefix(self, prefix8: str) -> list[tuple[str, str]]:
        """Return 13-digit DPP models sharing an eight-digit article prefix.

        Args:
            prefix8: Validated eight-digit base article identifier.

        Returns:
            Deduplicated ``(product-model, subject_id)`` pairs. Eight-digit
            quality-report identifiers never fan out to size variants.

        Raises:
            ValueError: If ``prefix8`` is not exactly eight digits.
        """

        if len(prefix8) != 8 or not prefix8.isdigit():
            raise ValueError("Article prefix must contain exactly eight digits")
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT DISTINCT "SUBJECT_ID"
                    FROM "DPP_KG_DPP_VERSION_FIELD"
                    WHERE "SUBJECT_ID" LIKE ?
                      AND LENGTH("SUBJECT_ID") = 13
                    ORDER BY "SUBJECT_ID"
                    """,
                    (f"{prefix8}%",),
                )
                return [
                    ("product-model", str(row[0]))
                    for row in cursor.fetchall()
                    if len(str(row[0])) == 13
                ]
            finally:
                cursor.close()

    def update_quality_job_progress(
        self, job_id: str, current: int, total: int
    ) -> None:
        """Persist bounded progress counters for UI polling."""

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    UPDATE "DPP_KG_QUALITY_JOB"
                    SET "PROGRESS_CURRENT" = ?, "PROGRESS_TOTAL" = ?
                    WHERE "JOB_ID" = ?
                    """,
                    (int(current), int(total), job_id),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def complete_quality_job(
        self,
        job_id: str,
        status: ImportStatus | str,
        *,
        graph_iris: tuple[str, str, str] | None = None,
        observation_count: int = 0,
        error_message: str | None = None,
        activate: bool = False,
    ) -> None:
        """Move one quality job to a terminal state.

        Args:
            job_id: Quality-report job identifier.
            status: Terminal status (``SUCCEEDED`` or ``FAILED``).
            graph_iris: ``(ontology, data, provenance)`` IRIs when succeeded.
            observation_count: Number of QualityObservation nodes loaded.
            error_message: Failure detail (truncated by the caller).
            activate: When True and succeeded, set this job's active flag.

        Raises:
            ValueError: If ``status`` is not a terminal state.
        """

        status_value = status.value if isinstance(status, ImportStatus) else str(status)
        if status_value not in _TERMINAL_STATUSES:
            raise ValueError(f"Not a terminal quality-job status: {status_value!r}")
        ontology_iri, data_iri, provenance_iri = graph_iris or (None, None, None)
        succeeded = status_value == ImportStatus.SUCCEEDED.value
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                completion_columns = (
                    '"ERROR_MESSAGE" = ?,\n'
                    '                        "PROGRESS_CURRENT" = "PROGRESS_TOTAL"'
                    if succeeded
                    else '"ERROR_MESSAGE" = ?'
                )
                cursor.execute(
                    f"""
                    UPDATE "DPP_KG_QUALITY_JOB"
                    SET "STATUS" = ?,
                        "FINISHED_AT" = CURRENT_UTCTIMESTAMP,
                        "ONTOLOGY_GRAPH_IRI" = ?,
                        "DATA_GRAPH_IRI" = ?,
                        "PROVENANCE_GRAPH_IRI" = ?,
                        "OBSERVATION_COUNT" = ?,
                        "IS_ACTIVE_RELEASE" = ?,
                        {completion_columns}
                    WHERE "JOB_ID" = ?
                    """,
                    (
                        status_value,
                        ontology_iri,
                        data_iri,
                        provenance_iri,
                        int(observation_count),
                        1 if (activate and succeeded) else 0,
                        error_message,
                        job_id,
                    ),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def supersede_active_quality_reports(
        self,
        report_number: str,
        keep_job_id: str,
    ) -> list[str]:
        """Deactivate prior active versions of a report and return their graphs.

        Args:
            report_number: Extracted report number defining the logical report.
            keep_job_id: New job that must not be deactivated.

        Returns:
            Prior data and provenance graph IRIs to drop. The shared ontology IRI
            is intentionally excluded.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                parameters = (report_number, keep_job_id)
                cursor.execute(
                    """
                    SELECT "DATA_GRAPH_IRI", "PROVENANCE_GRAPH_IRI"
                    FROM "DPP_KG_QUALITY_JOB"
                    WHERE "REPORT_NUMBER" = ? AND "JOB_ID" <> ?
                      AND "STATUS" = 'SUCCEEDED' AND "IS_ACTIVE_RELEASE" = 1
                    FOR UPDATE
                    """,
                    parameters,
                )
                rows = cursor.fetchall()
                graph_iris = list(
                    dict.fromkeys(
                        str(value)
                        for row in rows
                        for value in row
                        if value is not None
                    )
                )
                if rows:
                    cursor.execute(
                        """
                        UPDATE "DPP_KG_QUALITY_JOB"
                        SET "IS_ACTIVE_RELEASE" = 0
                        WHERE "REPORT_NUMBER" = ? AND "JOB_ID" <> ?
                          AND "STATUS" = 'SUCCEEDED' AND "IS_ACTIVE_RELEASE" = 1
                        """,
                        parameters,
                    )
                connection.commit()
                return graph_iris
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def record_quality_review(self, job_id: str, reviewed_by: str) -> None:
        """Attribute the confirm/reject decision of a draft to a reviewer.

        Args:
            job_id: Quality-report job identifier.
            reviewed_by: User id of the reviewer (XSUAA logon name, or the
                fixed ``local-developer`` / ``public`` identity).

        Raises:
            KeyError: If the job does not exist.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    UPDATE "DPP_KG_QUALITY_JOB"
                    SET "REVIEWED_BY" = ?, "REVIEWED_AT" = CURRENT_UTCTIMESTAMP
                    WHERE "JOB_ID" = ?
                    """,
                    (reviewed_by, job_id),
                )
                if cursor.rowcount == 0:
                    raise KeyError(job_id)
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def get_quality_job(self, job_id: str) -> dict[str, Any]:
        """Return one quality job as a lower-cased-column dict.

        Args:
            job_id: Quality-report job identifier.

        Returns:
            Job row with boolean-coerced ``product_resolved``/``is_active_release``.

        Raises:
            KeyError: If the job does not exist.
        """

        columns = ", ".join(f'"{name}"' for name in _JOB_COLUMNS)
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f"""
                    SELECT {columns} FROM "DPP_KG_QUALITY_JOB"
                    WHERE "JOB_ID" = ?
                    """,
                    (job_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    raise KeyError(job_id)
                return self._row_to_job(row)
            finally:
                cursor.close()

    def count_pending_quality_jobs(self, window_seconds: int = 3600) -> int:
        """Count quality jobs still waiting for or running their extraction.

        Only jobs created within ``window_seconds`` count, so a job left in
        ``RUNNING`` by a crashed worker cannot block new uploads forever (the
        API start requeues those anyway).

        Args:
            window_seconds: Age limit of the counted jobs.

        Returns:
            Number of ``QUEUED`` or ``RUNNING`` jobs in the window.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT COUNT(*) FROM "DPP_KG_QUALITY_JOB"
                    WHERE "STATUS" IN ('QUEUED', 'RUNNING')
                      AND "CREATED_AT" > ADD_SECONDS(CURRENT_UTCTIMESTAMP, ?)
                    """,
                    (-window_seconds,),
                )
                row = cursor.fetchone()
                return int(row[0]) if row else 0
            finally:
                cursor.close()

    def active_quality_graphs(self) -> list[tuple[str, str, str]]:
        """Return ``(ontology, data, provenance)`` IRIs of every live report.

        Returns:
            Graph-IRI triples for jobs that succeeded and are flagged active.
            Rows with any null graph IRI are skipped defensively.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "ONTOLOGY_GRAPH_IRI", "DATA_GRAPH_IRI",
                           "PROVENANCE_GRAPH_IRI"
                    FROM "DPP_KG_QUALITY_JOB"
                    WHERE "IS_ACTIVE_RELEASE" = 1 AND "STATUS" = 'SUCCEEDED'
                    ORDER BY "FINISHED_AT" DESC, "JOB_ID" DESC
                    """
                )
                triples: list[tuple[str, str, str]] = []
                for row in cursor.fetchall():
                    if all(value is not None for value in row):
                        triples.append((str(row[0]), str(row[1]), str(row[2])))
                return triples
            finally:
                cursor.close()

    def list_active_quality_reports(self, as_of: Any = None) -> list[dict[str, Any]]:
        """Return every live committed report with its confirmed JSON.

        Feeds the synthetic ``quality_report`` DPP evidence view, which derives
        field values from the reviewer-confirmed report and its product links.

        Args:
            as_of: Optional historical cutoff; only reports committed at or
                before it are returned.

        Returns:
            ``[{"job_id", "report_number", "finished_at", "extracted_report",
            "resolution"}]`` for succeeded, active jobs whose report JSON is
            present, newest commit first.
        """

        query = """
            SELECT "JOB_ID", "REPORT_NUMBER", "FINISHED_AT",
                   "EXTRACTED_REPORT_JSON", "RESOLUTION_JSON"
            FROM "DPP_KG_QUALITY_JOB"
            WHERE "IS_ACTIVE_RELEASE" = 1 AND "STATUS" = 'SUCCEEDED'
              AND "EXTRACTED_REPORT_JSON" IS NOT NULL
        """
        params: tuple[Any, ...] = ()
        if as_of is not None:
            query += ' AND "FINISHED_AT" <= ?'
            params = (as_of,)
        query += ' ORDER BY "FINISHED_AT" DESC, "JOB_ID" DESC'
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(query, params)
                return [
                    {
                        "job_id": str(row[0]),
                        "report_number": _opt_str(row[1]),
                        "finished_at": row[2],
                        "extracted_report": _opt_json(row[3]),
                        "resolution": _opt_json(row[4]),
                    }
                    for row in cursor.fetchall()
                ]
            finally:
                cursor.close()

    def active_quality_signature(self) -> tuple[int, str]:
        """Return a cheap fingerprint of the live report set for cache checks.

        Returns:
            ``(active_job_count, latest_finished_at_iso)``. It changes whenever
            a report is committed or superseded.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT COUNT(*), MAX("FINISHED_AT")
                    FROM "DPP_KG_QUALITY_JOB"
                    WHERE "IS_ACTIVE_RELEASE" = 1 AND "STATUS" = 'SUCCEEDED'
                    """
                )
                count, latest = cursor.fetchone()
                return int(count or 0), str(latest or "")
            finally:
                cursor.close()

    def requeue_interrupted_quality_jobs(self) -> list[str]:
        """Recover quality jobs left mid-flight by a restart.

        Handling depends on the interrupted state:

        * ``RUNNING``/``QUEUED`` — extraction had not produced a durable draft
          and the staged PDF bytes are gone after a restart; these are returned
          so the caller can fail them with a re-upload message.
        * ``COMMITTING`` — the extracted report and resolution are persisted and
          graph loading is idempotent (``INSERT DATA`` set-union), so these are
          reset to ``AWAITING_REVIEW`` for the user to re-confirm; they are NOT
          returned (nothing to fail).
        * ``AWAITING_REVIEW`` — durably waiting for a human decision; left
          untouched so a restart never discards a pending review.

        Returns:
            Job ids that must be failed by the caller (the unrecoverable
            RUNNING/QUEUED jobs).
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "JOB_ID" FROM "DPP_KG_QUALITY_JOB"
                    WHERE "STATUS" IN ('RUNNING', 'QUEUED')
                    FOR UPDATE
                    """
                )
                job_ids = [str(row[0]) for row in cursor.fetchall()]
                if job_ids:
                    cursor.execute(
                        """
                        UPDATE "DPP_KG_QUALITY_JOB"
                        SET "STATUS" = 'QUEUED', "STARTED_AT" = NULL
                        WHERE "STATUS" = 'RUNNING'
                        """
                    )
                # A commit interrupted mid-load can be safely retried by the
                # user; return it to the review gate rather than failing it.
                cursor.execute(
                    """
                    UPDATE "DPP_KG_QUALITY_JOB"
                    SET "STATUS" = ?
                    WHERE "STATUS" = ?
                    """,
                    (QUALITY_AWAITING_REVIEW, QUALITY_COMMITTING),
                )
                connection.commit()
                return job_ids
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    @staticmethod
    def _row_to_job(row: Any) -> dict[str, Any]:
        """Map a job row (in ``_JOB_COLUMNS`` order) to a typed dict."""

        values = dict(zip(_JOB_COLUMNS, row, strict=True))
        return {
            "job_id": str(values["JOB_ID"]),
            "status": str(values["STATUS"]),
            "pdf_filename": str(values["PDF_FILENAME"]),
            "pdf_sha256": str(values["PDF_SHA256"]),
            "mime_type": _opt_str(values["MIME_TYPE"]),
            "report_number": _opt_str(values["REPORT_NUMBER"]),
            "material_id": _opt_str(values["MATERIAL_ID"]),
            "subject_type": _opt_str(values["SUBJECT_TYPE"]),
            "subject_iri": _opt_str(values["SUBJECT_IRI"]),
            "product_resolved": bool(values["PRODUCT_RESOLVED"]),
            "ontology_graph_iri": _opt_str(values["ONTOLOGY_GRAPH_IRI"]),
            "data_graph_iri": _opt_str(values["DATA_GRAPH_IRI"]),
            "provenance_graph_iri": _opt_str(values["PROVENANCE_GRAPH_IRI"]),
            "observation_count": int(values["OBSERVATION_COUNT"] or 0),
            "is_active_release": bool(values["IS_ACTIVE_RELEASE"]),
            "progress_current": int(values["PROGRESS_CURRENT"] or 0),
            "progress_total": int(values["PROGRESS_TOTAL"] or 0),
            "finding": _opt_str(values["FINDING"]),
            "error_message": _opt_str(values["ERROR_MESSAGE"]),
            "extracted_report": _opt_json(values["EXTRACTED_REPORT_JSON"]),
            "resolution": _opt_json(values["RESOLUTION_JSON"]),
            "created_at": values["CREATED_AT"],
            "started_at": values["STARTED_AT"],
            "finished_at": values["FINISHED_AT"],
            "requested_by": _opt_str(values["REQUESTED_BY"]),
            "reviewed_by": _opt_str(values["REVIEWED_BY"]),
            "reviewed_at": values["REVIEWED_AT"],
        }


def _opt_str(value: Any) -> str | None:
    """Return ``str(value)`` or ``None`` for a nullable column."""

    return None if value is None else str(value)


def _opt_json(value: Any) -> Any:
    """Decode a nullable NCLOB JSON column, tolerating bad/absent data."""

    if value is None:
        return None
    try:
        return json.loads(str(value))
    except (TypeError, ValueError):
        return None
