"""Orchestration for batch DPP export into a downloadable zip archive.

``ExportBackend`` coordinates one batch-export job: it resolves the product
selection (an explicit model-id list or the whole database), calls the existing
DPP export projection once per product, and streams each document into a single
zip staged on local disk. Progress is written to the job row for UI polling and
the terminal state records the zip path plus per-product success/error counts.

It reuses :meth:`app.kg.read_service.KnowledgeGraphReadService.export_dpp` for
every product, so a batch export and a single-product export always produce
byte-identical per-product JSON.
"""

from __future__ import annotations

import json
import logging
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from app.config import Settings
from app.kg.domain import ImportStatus, new_id
from app.kg.hana import HanaRepository

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int], None]

# Application-owned staging directory for generated zip archives. Sibling of the
# upload staging dirs in app.kg.uploads.
EXPORT_STAGING_BASE = Path(tempfile.gettempdir()) / "dpp-kg-export"


class ExportBackend:
    """Coordinate multi-product DPP export into one zip archive."""

    def __init__(
        self,
        settings: Settings,
        repository: HanaRepository,
        reads: Any,
    ) -> None:
        """Initialize the backend with HANA access and the DPP read service.

        Args:
            settings: Server-owned application settings.
            repository: Bootstrapped HANA repository (export-job persistence).
            reads: ``KnowledgeGraphReadService`` used to build each DPP document.
        """

        self.settings = settings
        self.repository = repository
        self.reads = reads

    def create_export_job(
        self,
        *,
        view: str,
        envelope: bool,
        include_missing: bool,
        model_ids: list[str] | None,
    ) -> dict[str, Any]:
        """Create one queued batch-export job.

        Args:
            view: Evidence view applied to every exported product.
            envelope: Whether each DPP carries its governance envelope.
            include_missing: Whether non-AVAILABLE fields are included.
            model_ids: Explicit product-model ids, or ``None`` for the whole
                database (resolved when the job runs).

        Returns:
            The persisted queued job row.
        """

        return self.repository.create_export_job(
            new_id(),
            view=view,
            envelope=envelope,
            include_missing=include_missing,
            model_ids=model_ids,
        )

    def get_export_job(self, job_id: str) -> dict[str, Any]:
        """Return one durable batch-export job for polling."""

        return self.repository.get_export_job(job_id)

    def run_export_zip(self, job_id: str) -> None:
        """Build the zip archive for one queued export job to a terminal state.

        Flow: claim (QUEUED -> RUNNING) -> resolve the model-id list -> export
        each product's DPP JSON into a staged zip, counting successes/errors ->
        write a manifest -> mark SUCCEEDED with the zip path. Per-product failures
        are recorded in the manifest and never abort the batch; only a failure to
        start or to write the archive itself fails the whole job.

        Args:
            job_id: Queued batch-export job identifier.
        """

        try:
            job = self.repository.get_export_job(job_id)
            model_ids = job.get("model_ids")
            if model_ids is None:
                # Whole-database export: authoritative published-product list.
                model_ids = self.repository.list_model_ids()
            total = len(model_ids)

            if not self.repository.start_export_job(job_id, total=total):
                # Another worker already claimed it, or it is no longer queued.
                return
            if total == 0:
                self.repository.complete_export_job(
                    job_id,
                    ImportStatus.FAILED,
                    error_message="No products matched the export selection",
                )
                return

            view = str(job.get("view") or "current")
            envelope = bool(job.get("envelope"))
            include_missing = bool(job.get("include_missing"))

            EXPORT_STAGING_BASE.mkdir(parents=True, exist_ok=True)
            zip_path = EXPORT_STAGING_BASE / f"dpp-export-{job_id}.zip"

            exported: list[str] = []
            failed: list[dict[str, str]] = []
            # Throttle progress writes to ~50 updates regardless of batch size.
            step = max(1, total // 50)
            # Bounded parallelism: assembling each product's DPP is HANA-bound
            # (~5 sequential queries per product), so we fan the assembly out
            # across a worker pool while the (non-thread-safe) zip writes stay
            # on this thread. ponytail: pool sized by EXPORT_BATCH_WORKERS;
            # raise the env var if HANA connection headroom allows.
            workers = max(1, self.settings.export_batch_workers)

            with zipfile.ZipFile(
                zip_path, "w", compression=zipfile.ZIP_DEFLATED
            ) as archive:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {
                        pool.submit(
                            self._assemble_product,
                            model_id,
                            view,
                            envelope,
                            include_missing,
                        ): model_id
                        for model_id in model_ids
                    }
                    for index, future in enumerate(
                        as_completed(futures), start=1
                    ):
                        model_id = futures[future]
                        payload, error = future.result()
                        if error is None:
                            archive.writestr(f"dpp-{model_id}.json", payload)
                            exported.append(model_id)
                        else:
                            logger.warning(
                                "Batch export %s skipped product %s: %s",
                                job_id,
                                model_id,
                                type(error).__name__,
                            )
                            failed.append(
                                {"model_id": model_id, "error": str(error)[:500]}
                            )
                        if index % step == 0 or index == total:
                            self.repository.update_export_progress(
                                job_id, index, total
                            )

                manifest = {
                    "view": view,
                    "envelope": envelope,
                    "include_missing": include_missing,
                    "requested": total,
                    "exported": len(exported),
                    "failed": failed,
                }
                archive.writestr(
                    "manifest.json",
                    json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
                )

            zip_filename = f"dpp-export-{len(exported)}-products.zip"
            self.repository.complete_export_job(
                job_id,
                ImportStatus.SUCCEEDED,
                zip_path=str(zip_path),
                zip_filename=zip_filename,
                product_count=len(exported),
                error_count=len(failed),
            )
        except Exception as error:
            self._fail_export_job(job_id, error)
            raise

    def _assemble_product(
        self,
        model_id: str,
        view: str,
        envelope: bool,
        include_missing: bool,
    ) -> tuple[str | None, Exception | None]:
        """Assemble one product's DPP JSON string in a worker thread.

        Serialization is done here (not on the writer thread) so the pool
        absorbs the CPU cost; the returned string is pretty-printed to match
        ``manifest.json``. Any failure is captured and returned rather than
        raised, so one bad product never aborts the batch.

        Args:
            model_id: Product-model identifier to export.
            view: Evidence view applied to the product.
            envelope: Whether the DPP carries its governance envelope.
            include_missing: Whether non-AVAILABLE fields are included.

        Returns:
            ``(json_text, None)`` on success, or ``(None, error)`` on failure.
        """

        try:
            result = self.reads.export_dpp(
                model_id=model_id,
                view=view,
                envelope=envelope,
                include_missing=include_missing,
            )
            payload = json.dumps(
                result.data, ensure_ascii=False, indent=2, default=str
            )
            return payload, None
        except Exception as error:  # noqa: BLE001 - recorded per product
            return None, error

    def _fail_export_job(self, job_id: str, error: Exception) -> None:
        """Mark a job FAILED, tolerating a persistence failure."""

        logger.exception("Batch export job %s failed", job_id)
        try:
            self.repository.complete_export_job(
                job_id,
                ImportStatus.FAILED,
                error_message=str(error)[:4000],
            )
        except Exception:
            logger.exception("Could not persist failure for export job %s", job_id)
