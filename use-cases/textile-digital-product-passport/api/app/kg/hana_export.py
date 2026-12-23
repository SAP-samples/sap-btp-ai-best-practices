"""HANA persistence for asynchronous batch DPP-export jobs.

``ExportJobRepository`` owns the ``DPP_KG_EXPORT_JOB`` table and is the
export-side analog of :class:`app.kg.hana_quality.QualityRepository`. A batch
export packages one or more product DPP documents into a single downloadable
zip; the job row tracks the selection, progress, per-product success/error
counts, and the path of the staged zip once it is built.

Flow: ``QUEUED`` -> ``RUNNING`` -> ``SUCCEEDED`` / ``FAILED``. There is no
review gate and no active-release concept (an export is a read-only artifact).
The zip itself is staged on local disk (see :mod:`app.kg.export.service`); the
job row only stores its path, so an export interrupted by a restart is failed
rather than resumed (its temporary bytes are gone).
"""

from __future__ import annotations

import json
from typing import Any

from app.kg.domain import ImportStatus
from app.kg.hana_imports import ImportRepository

# Terminal states a batch-export job may complete into.
_TERMINAL_STATUSES = {ImportStatus.SUCCEEDED.value, ImportStatus.FAILED.value}

# Column order used by the single-row read, kept in one place.
_JOB_COLUMNS = (
    "JOB_ID",
    "STATUS",
    "VIEW_KIND",
    "ENVELOPE",
    "INCLUDE_MISSING",
    "MODEL_IDS_JSON",
    "PROGRESS_CURRENT",
    "PROGRESS_TOTAL",
    "PRODUCT_COUNT",
    "ERROR_COUNT",
    "ZIP_PATH",
    "ZIP_FILENAME",
    "ERROR_MESSAGE",
    "CREATED_AT",
    "STARTED_AT",
    "FINISHED_AT",
    "REQUESTED_BY",
)


class ExportJobRepository(ImportRepository):
    """Persist and query asynchronous batch DPP-export jobs."""

    def create_export_job(
        self,
        job_id: str,
        *,
        view: str,
        envelope: bool,
        include_missing: bool,
        model_ids: list[str] | None,
        requested_by: str | None = None,
    ) -> dict[str, Any]:
        """Insert one queued batch-export job.

        Args:
            job_id: Preallocated job identifier.
            view: Evidence view exported for every product.
            envelope: Whether each DPP carries its governance envelope.
            include_missing: Whether non-AVAILABLE fields are included.
            model_ids: Explicit product-model ids to export, or ``None`` to
                export the whole database (resolved at run time).
            requested_by: User id that requested the job (XSUAA logon name,
                ``local-developer``, ``public`` or ``cli``); used for the
                owner check on reads and for audit attribution.

        Returns:
            The persisted queued job row.
        """

        model_ids_json = json.dumps(model_ids) if model_ids is not None else None
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    INSERT INTO "DPP_KG_EXPORT_JOB"
                      ("JOB_ID", "STATUS", "VIEW_KIND", "ENVELOPE",
                       "INCLUDE_MISSING", "MODEL_IDS_JSON", "REQUESTED_BY")
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        ImportStatus.QUEUED.value,
                        view,
                        1 if envelope else 0,
                        1 if include_missing else 0,
                        model_ids_json,
                        requested_by,
                    ),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()
        return self.get_export_job(job_id)

    def start_export_job(self, job_id: str, *, total: int) -> bool:
        """Atomically move a queued export job to RUNNING and set its total.

        Args:
            job_id: Batch-export job identifier.
            total: Number of products to export (the progress denominator).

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
                    SELECT "STATUS" FROM "DPP_KG_EXPORT_JOB"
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
                        UPDATE "DPP_KG_EXPORT_JOB"
                        SET "STATUS" = 'RUNNING',
                            "STARTED_AT" = CURRENT_UTCTIMESTAMP,
                            "PROGRESS_CURRENT" = 0,
                            "PROGRESS_TOTAL" = ?
                        WHERE "JOB_ID" = ?
                        """,
                        (int(total), job_id),
                    )
                connection.commit()
                return claimed
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def update_export_progress(self, job_id: str, current: int, total: int) -> None:
        """Persist bounded progress counters for UI polling."""

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    UPDATE "DPP_KG_EXPORT_JOB"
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

    def complete_export_job(
        self,
        job_id: str,
        status: ImportStatus | str,
        *,
        zip_path: str | None = None,
        zip_filename: str | None = None,
        product_count: int = 0,
        error_count: int = 0,
        error_message: str | None = None,
    ) -> None:
        """Move one export job to a terminal state.

        Args:
            job_id: Batch-export job identifier.
            status: Terminal status (``SUCCEEDED`` or ``FAILED``).
            zip_path: Absolute path of the staged zip on success.
            zip_filename: Suggested download filename on success.
            product_count: Number of DPP documents written to the zip.
            error_count: Number of products that failed to export.
            error_message: Failure detail (truncated by the caller).

        Raises:
            ValueError: If ``status`` is not a terminal state.
        """

        status_value = status.value if isinstance(status, ImportStatus) else str(status)
        if status_value not in _TERMINAL_STATUSES:
            raise ValueError(f"Not a terminal export-job status: {status_value!r}")
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    UPDATE "DPP_KG_EXPORT_JOB"
                    SET "STATUS" = ?,
                        "FINISHED_AT" = CURRENT_UTCTIMESTAMP,
                        "ZIP_PATH" = ?,
                        "ZIP_FILENAME" = ?,
                        "PRODUCT_COUNT" = ?,
                        "ERROR_COUNT" = ?,
                        "ERROR_MESSAGE" = ?
                    WHERE "JOB_ID" = ?
                    """,
                    (
                        status_value,
                        zip_path,
                        zip_filename,
                        int(product_count),
                        int(error_count),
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

    def count_active_export_jobs(self, window_seconds: int = 3600) -> int:
        """Count batch exports that are queued or running.

        Only jobs created within ``window_seconds`` count, so a job left
        ``RUNNING`` by a crashed worker cannot block exports forever.

        Args:
            window_seconds: Age limit of the counted jobs.

        Returns:
            Number of ``QUEUED`` or ``RUNNING`` export jobs in the window.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT COUNT(*) FROM "DPP_KG_EXPORT_JOB"
                    WHERE "STATUS" IN ('QUEUED', 'RUNNING')
                      AND "CREATED_AT" > ADD_SECONDS(CURRENT_UTCTIMESTAMP, ?)
                    """,
                    (-window_seconds,),
                )
                row = cursor.fetchone()
                return int(row[0]) if row else 0
            finally:
                cursor.close()

    def get_export_job(self, job_id: str) -> dict[str, Any]:
        """Return one batch-export job as a lower-cased-column dict.

        Args:
            job_id: Batch-export job identifier.

        Returns:
            Job row with decoded model-id selection and typed counters.

        Raises:
            KeyError: If the job does not exist.
        """

        columns = ", ".join(f'"{name}"' for name in _JOB_COLUMNS)
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f"""
                    SELECT {columns} FROM "DPP_KG_EXPORT_JOB"
                    WHERE "JOB_ID" = ?
                    """,
                    (job_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    raise KeyError(job_id)
                return self._row_to_export_job(row)
            finally:
                cursor.close()

    def requeue_interrupted_export_jobs(self) -> list[str]:
        """Return export jobs left mid-flight by a restart so they can be failed.

        A running or queued export has no durable artifact yet (the zip is staged
        on local disk and lost on restart), so the caller fails these rather than
        resuming them.

        Returns:
            Job ids in a non-terminal state.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    SELECT "JOB_ID" FROM "DPP_KG_EXPORT_JOB"
                    WHERE "STATUS" IN ('RUNNING', 'QUEUED')
                    """
                )
                return [str(row[0]) for row in cursor.fetchall()]
            finally:
                cursor.close()

    @staticmethod
    def _row_to_export_job(row: Any) -> dict[str, Any]:
        """Map an export-job row (in ``_JOB_COLUMNS`` order) to a typed dict.

        Named distinctly from ``QualityRepository._row_to_job``: both live on the
        composed ``HanaRepository`` and a shared name would be shadowed by the
        first class in the MRO, mapping export rows with quality columns.
        """

        values = dict(zip(_JOB_COLUMNS, row, strict=True))
        model_ids_raw = values["MODEL_IDS_JSON"]
        model_ids: list[str] | None = None
        if model_ids_raw is not None:
            try:
                model_ids = list(json.loads(str(model_ids_raw)))
            except (TypeError, ValueError):
                model_ids = None
        return {
            "job_id": str(values["JOB_ID"]),
            "requested_by": (
                None if values["REQUESTED_BY"] is None else str(values["REQUESTED_BY"])
            ),
            "status": str(values["STATUS"]),
            "view": str(values["VIEW_KIND"]),
            "envelope": bool(values["ENVELOPE"]),
            "include_missing": bool(values["INCLUDE_MISSING"]),
            "model_ids": model_ids,
            "progress_current": int(values["PROGRESS_CURRENT"] or 0),
            "progress_total": int(values["PROGRESS_TOTAL"] or 0),
            "product_count": int(values["PRODUCT_COUNT"] or 0),
            "error_count": int(values["ERROR_COUNT"] or 0),
            "zip_path": None if values["ZIP_PATH"] is None else str(values["ZIP_PATH"]),
            "zip_filename": (
                None if values["ZIP_FILENAME"] is None else str(values["ZIP_FILENAME"])
            ),
            "error_message": (
                None if values["ERROR_MESSAGE"] is None else str(values["ERROR_MESSAGE"])
            ),
            "created_at": values["CREATED_AT"],
            "started_at": values["STARTED_AT"],
            "finished_at": values["FINISHED_AT"],
        }
