"""Orchestration for quality-report ingestion into the knowledge graph.

``QualityBackend`` is the quality-side analog of
:class:`app.kg.service.KnowledgeGraphBackend`. It coordinates one PDF through
extraction, product-identity resolution, RDF projection, and the loading of the
per-report quality graphs, then activates the report so QA can query it.

It is intentionally decoupled from the DPP import pipeline: no process-wide lock
(the HANA claim is the concurrency guard), its own job table, and its own graphs.
The only shared surfaces are the read-only product-existence lookups used during
identity resolution and the DPP ``resource_iri`` used to mint the shared product
and source-snapshot IRIs.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from app.config import Settings, get_settings
from app.kg.domain import ImportStatus, new_id
from app.kg.hana import HanaRepository
from app.kg.job_errors import public_error_message
from app.kg.quality.extraction import (
    QualityExtractionService,
    QualityExtractionSettings,
)
from app.kg.quality.identity import (
    ProductLink,
    ResolvedProducts,
    resolve_product_subject,
)
from app.kg.quality.projection import build_quality_payload
from app.kg.quality.schema import QualityReport
from app.kg.quality.rdf import (
    build_quality_instance_graph,
    build_quality_ontology_graph,
    quality_graph_iris,
)
from app.kg.rdf import build_instance_graph
from app.kg.uploads import cleanup_staged_quality_upload

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]
_TOTAL_STAGES = 6

# Pending extractions allowed per QUALITY_REPORT_BATCH_SIZE slot before new
# uploads get 429 (finding #44: bounded queue, memory and LLM fan-out).
PENDING_JOBS_PER_SLOT = 4


class QualityQueueFullError(RuntimeError):
    """Too many quality reports are already waiting for extraction."""

# Process-wide cap on how many PDF extractions run at once. Each HTTP upload
# schedules its own synchronous background task (run in Starlette's threadpool);
# this semaphore blocks the surplus threads before they claim a job, so queued
# reports stay unclaimed (PENDING) until an extraction slot frees. A blocking
# threading primitive is used deliberately because the background task is sync.
# ponytail: single-process cap; a multi-worker deploy would need a shared
# limiter, but the per-job HANA claim already prevents double-processing.
_EXTRACT_SEMAPHORE = threading.Semaphore(
    max(1, get_settings().quality_report_batch_size)
)


class QualityBackend:
    """Coordinate PDF extraction and quality-graph attachment for one report."""

    def __init__(
        self,
        settings: Settings,
        repository: HanaRepository,
        llm_client: Any | None = None,
        on_committed: Callable[[], None] | None = None,
    ) -> None:
        """Initialize the backend with HANA access and an optional LLM client.

        Args:
            settings: Server-owned application settings.
            repository: Bootstrapped HANA repository.
            llm_client: Lifespan-managed native Gen AI Hub async client.
            on_committed: Optional hook run after a report becomes active,
                e.g. to invalidate cached portfolio readiness that now draws
                on the quality-report evidence view.
        """

        self.settings = settings
        self.repository = repository
        self.llm_client = llm_client
        self._on_committed = on_committed
        self._extraction = (
            QualityExtractionService(
                llm_client,
                QualityExtractionSettings(model=settings.document_processing_model),
            )
            if llm_client is not None
            else None
        )
        try:
            self._async_loop = asyncio.get_running_loop()
        except RuntimeError:
            self._async_loop = None

    def max_pending_jobs(self) -> int:
        """Return how many extractions may wait or run at the same time."""

        return PENDING_JOBS_PER_SLOT * self.settings.quality_report_batch_size

    def check_queue_capacity(self) -> None:
        """Refuse a new upload while the extraction queue is full.

        Raises:
            QualityQueueFullError: ``max_pending_jobs()`` jobs are already
                queued or running.
        """

        pending = self.repository.count_pending_quality_jobs()
        if pending >= self.max_pending_jobs():
            raise QualityQueueFullError(
                f"{pending} quality reports are already being extracted; "
                "upload more when some have finished."
            )

    def create_quality_job(
        self,
        *,
        pdf_filename: str,
        pdf_sha256: str,
        mime_type: str | None = None,
        job_id: str | None = None,
        requested_by: str | None = None,
    ) -> dict[str, Any]:
        """Create one queued quality-report job.

        Args:
            pdf_filename: Original PDF filename.
            pdf_sha256: SHA-256 of the uploaded PDF bytes.
            mime_type: Document MIME type, if known.
            job_id: Preallocated job id (shared with upload staging); a new UUID
                is generated when omitted.
            requested_by: User id that requested the job (XSUAA logon name,
                ``local-developer``, ``public`` or ``cli``); used for the
                owner check on reads and for audit attribution.

        Returns:
            The persisted queued job row.
        """

        return self.repository.create_quality_job(
            job_id or new_id(),
            pdf_filename=pdf_filename,
            pdf_sha256=pdf_sha256,
            mime_type=mime_type,
            requested_by=requested_by,
        )

    def get_quality_job(self, job_id: str) -> dict[str, Any]:
        """Return one durable quality-report job for polling."""

        return self.repository.get_quality_job(job_id)

    def run_quality_job(
        self,
        job_id: str,
        *,
        staged_pdf_path: Path,
        progress: ProgressCallback | None = None,
        owns_staged_file: bool = True,
    ) -> None:
        """Run one queued quality job straight through to a terminal state.

        One-shot flow (no review gate): claim -> extract -> validate readiness ->
        resolve products -> build and load graphs -> supersede an older report
        version -> activate. Retained for the CLI and any caller that wants
        automatic ingestion without human confirmation; the HTTP path uses the
        two-step :meth:`run_extract_to_draft` + :meth:`run_commit` instead.

        Args:
            job_id: Queued quality-report job identifier.
            staged_pdf_path: Path to the staged PDF the background task reads.
            progress: Optional progress callback (current, total, label).
            owns_staged_file: When True, remove the staged upload on every exit.
        """

        callback = progress or (lambda _current, _total, _label: None)
        try:
            extracted = self._extract_and_resolve(
                job_id, staged_pdf_path, callback, persist="resolution"
            )
            if extracted is None:
                return
            report, resolved, report_number = extracted
            self._project_and_activate(
                job_id,
                report=report,
                resolved=resolved,
                report_number=report_number,
                filename=Path(staged_pdf_path).name,
                callback=callback,
            )
        except Exception as error:
            self._fail_quality_job(job_id, error)
            raise
        finally:
            if owns_staged_file:
                self._cleanup_staging(job_id)

    def run_extract_to_draft(
        self,
        job_id: str,
        *,
        staged_pdf_path: Path,
        progress: ProgressCallback | None = None,
        owns_staged_file: bool = True,
    ) -> None:
        """Extract a report to a durable draft awaiting human review.

        Flow: claim -> extract -> validate readiness -> resolve products ->
        persist the extracted report + resolution and set ``AWAITING_REVIEW``.
        No RDF graphs are built or loaded; nothing is written to the knowledge
        graph until :meth:`run_commit`. The staged PDF is cleaned afterward —
        commit rebuilds everything from the persisted report and needs no bytes.

        Args:
            job_id: Queued quality-report job identifier.
            staged_pdf_path: Path to the staged PDF the background task reads.
            progress: Optional progress callback (current, total, label).
            owns_staged_file: When True, remove the staged upload on every exit.
        """

        callback = progress or (lambda _current, _total, _label: None)
        try:
            # Acquire before claiming so surplus batch uploads wait here while
            # still PENDING (the frontend renders that as "Queued").
            with _EXTRACT_SEMAPHORE:
                extracted = self._extract_and_resolve(
                    job_id, staged_pdf_path, callback, persist="draft"
                )
            if extracted is None:
                return
            callback(2, _TOTAL_STAGES, "Awaiting review")
        except Exception as error:
            self._fail_quality_job(job_id, error)
            raise
        finally:
            if owns_staged_file:
                self._cleanup_staging(job_id)

    def run_commit(
        self,
        job_id: str,
        *,
        progress: ProgressCallback | None = None,
    ) -> None:
        """Commit a reviewed draft into the knowledge graph.

        Flow: transition ``AWAITING_REVIEW`` -> ``COMMITTING`` -> rehydrate the
        persisted (possibly overridden) report + resolution -> build and load
        the three graphs -> supersede an older report version -> activate. The
        report node ids are deterministic, so re-committing is idempotent.

        Args:
            job_id: Quality-report job identifier in the ``AWAITING_REVIEW`` state.
            progress: Optional progress callback (current, total, label).
        """

        callback = progress or (lambda _current, _total, _label: None)
        try:
            if not self.repository.begin_quality_commit(job_id):
                return
            job = self.repository.get_quality_job(job_id)
            report_dump = job.get("extracted_report")
            resolution_dump = job.get("resolution")
            if not report_dump or resolution_dump is None:
                raise ValueError(
                    "Quality draft is missing its extracted report or resolution"
                )
            report = QualityReport.model_validate(report_dump)
            resolved = _resolution_from_dump(resolution_dump)
            report_number = str(report.report_metadata.report_number).strip()
            self._project_and_activate(
                job_id,
                report=report,
                resolved=resolved,
                report_number=report_number,
                filename=str(job.get("pdf_filename") or f"{job_id}.pdf"),
                callback=callback,
            )
        except Exception as error:
            self._fail_quality_job(job_id, error)
            raise

    def override_quality_draft(
        self,
        job_id: str,
        *,
        report_number: str | None = None,
        material_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Apply a reviewer override to a draft and re-resolve products.

        Only permitted while the job is ``AWAITING_REVIEW``. When
        ``material_ids`` is supplied the extracted report's material id is
        rewritten (joined by comma) and product resolution is recomputed; when
        only ``report_number`` is supplied resolution is left unchanged.

        Args:
            job_id: Quality-report job identifier.
            report_number: Corrected report number, if any.
            material_ids: Corrected material id tokens, if any.

        Returns:
            The updated job row.

        Raises:
            KeyError: If the job does not exist.
            ValueError: If the job is not awaiting review.
        """

        job = self.repository.get_quality_job(job_id)
        report_dump = job.get("extracted_report")
        if not report_dump:
            raise ValueError("Quality draft has no extracted report to override")
        report = QualityReport.model_validate(report_dump)
        amended: dict[str, Any] | None = None
        new_report_number = (
            report_number.strip()
            if report_number and report_number.strip()
            else str(report.report_metadata.report_number or "").strip()
        )
        if material_ids is not None:
            joined = ", ".join(token.strip() for token in material_ids if token.strip())
            report.product_identification.material_id = joined or None
            amended = report.model_dump()
        if report_number and report_number.strip():
            report.report_metadata.report_number = new_report_number
            amended = report.model_dump()

        resolved = resolve_product_subject(
            self.repository, report.product_identification.material_id
        )
        primary = resolved.primary
        raw_material_id = report.product_identification.material_id
        updated = self.repository.update_quality_draft_resolution(
            job_id,
            resolution=_resolution_to_dump(resolved),
            report_number=new_report_number or None,
            material_id=(raw_material_id[:40] if raw_material_id else None),
            subject_type=(
                primary.subject_kind.replace("-", "_") if primary else None
            ),
            subject_iri=primary.subject_iri if primary else None,
            product_resolved=(primary.exists_in_active_dpp if primary else False),
            finding=resolved.finding,
            extracted_report=amended,
        )
        self._attribute_usage(job_id, primary)
        return updated

    def _extract_and_resolve(
        self,
        job_id: str,
        staged_pdf_path: Path,
        callback: ProgressCallback,
        *,
        persist: str,
    ) -> tuple[Any, Any, str] | None:
        """Claim, extract, validate, and resolve one job's report.

        Shared prefix of the one-shot and draft flows. Persists the outcome
        either as a live resolution (``persist="resolution"``, one-shot) or as a
        durable draft awaiting review (``persist="draft"``).

        Args:
            job_id: Quality-report job identifier.
            staged_pdf_path: Path to the staged PDF.
            callback: Progress callback.
            persist: ``"resolution"`` or ``"draft"``.

        Returns:
            ``(report, resolved, report_number)`` on success, or ``None`` when
            the job could not be claimed, the LLM is unconfigured, or extraction
            produced nothing usable (the job is already terminal in those cases).
        """

        if self._extraction is None:
            self.repository.complete_quality_job(
                job_id,
                ImportStatus.FAILED,
                error_message="SAP Gen AI Hub is not configured",
            )
            return None
        if not self.repository.claim_quality_job(job_id):
            return None

        pdf_path = Path(staged_pdf_path)
        if not pdf_path.is_file():
            raise FileNotFoundError(
                "Quality report PDF is unavailable (likely after a restart); "
                "re-upload the report"
            )
        pdf_bytes = pdf_path.read_bytes()

        callback(0, _TOTAL_STAGES, "Extracting quality report")
        report = self._run_coroutine(
            self._extraction.extract(
                pdf_bytes=pdf_bytes,
                filename=pdf_path.name,
                correlation_id=job_id,
            )
        )
        self.repository.update_quality_job_progress(job_id, 1, _TOTAL_STAGES)
        if not _is_report_ingestable(report):
            self.repository.complete_quality_job(
                job_id,
                ImportStatus.FAILED,
                error_message="extraction produced no usable report data",
            )
            return None
        report_number = str(report.report_metadata.report_number).strip()

        callback(1, _TOTAL_STAGES, "Resolving product subject")
        resolved = resolve_product_subject(
            self.repository, report.product_identification.material_id
        )
        primary = resolved.primary
        raw_material_id = report.product_identification.material_id
        subject_type = primary.subject_kind.replace("-", "_") if primary else None
        subject_iri = primary.subject_iri if primary else None
        product_resolved = primary.exists_in_active_dpp if primary else False
        if persist == "draft":
            self.repository.save_quality_draft(
                job_id,
                extracted_report=report.model_dump(),
                resolution=_resolution_to_dump(resolved),
                report_number=report_number,
                material_id=(raw_material_id[:40] if raw_material_id else None),
                subject_type=subject_type,
                subject_iri=subject_iri,
                product_resolved=product_resolved,
                finding=resolved.finding,
            )
        else:
            self.repository.update_quality_job_resolution(
                job_id,
                report_number=report_number,
                material_id=(raw_material_id[:40] if raw_material_id else None),
                subject_type=subject_type,
                subject_iri=subject_iri,
                product_resolved=product_resolved,
                finding=resolved.finding,
                extracted_report=report.model_dump(),
                resolution=_resolution_to_dump(resolved),
            )
        self._attribute_usage(job_id, primary)
        return report, resolved, report_number

    def _attribute_usage(self, job_id: str, primary: ProductLink | None) -> None:
        """Best-effort attribute extraction tokens to the resolved product.

        Args:
            job_id: Quality job id reused as the persisted usage-event id.
            primary: Stable first resolved product, or ``None`` when unresolved.
        """

        try:
            self.repository.set_usage_subject(
                job_id,
                subject_type=(
                    primary.subject_kind.removeprefix("product-")
                    if primary
                    else None
                ),
                subject_id=primary.subject_id if primary else None,
            )
        except Exception:
            # Token observability must never turn a valid report into a failed job.
            logger.exception("Could not attribute usage for quality job %s", job_id)

    def _project_and_activate(
        self,
        job_id: str,
        *,
        report: Any,
        resolved: Any,
        report_number: str,
        filename: str,
        callback: ProgressCallback,
    ) -> None:
        """Project a report to RDF, load its graphs, supersede, and activate.

        Shared tail of the one-shot and commit flows. Idempotent: node ids are
        deterministic, so a repeated load is a set-union with no duplicates.

        Args:
            job_id: Quality-report job identifier.
            report: Parsed :class:`QualityReport`.
            resolved: Product resolution for the report.
            report_number: Extracted (or overridden) report number.
            filename: Source PDF filename for provenance (bytes not required).
            callback: Progress callback.
        """

        callback(2, _TOTAL_STAGES, "Projecting quality graph")
        snapshot_id = self._snapshot_id(job_id, report)
        payload = build_quality_payload(
            report, resolved, job_id, source_snapshot_id=snapshot_id
        )
        observation_count = len(payload.get("quality_observations", []))
        self.repository.update_quality_job_progress(job_id, 2, _TOTAL_STAGES)

        callback(3, _TOTAL_STAGES, "Building RDF graphs")
        ontology_iri, data_iri, provenance_iri = quality_graph_iris(
            self.settings.kg_base_iri, job_id
        )
        ontology_graph = build_quality_ontology_graph()
        data_graph = build_quality_instance_graph(payload)
        provenance_graph = self._provenance_graph(snapshot_id, filename, report)

        self.repository.load_graph(
            ontology_graph,
            ontology_iri,
            replace=False,
            progress=lambda current, total: callback(
                3, _TOTAL_STAGES, f"Loading ontology graph {current}/{total}"
            ),
        )
        self.repository.update_quality_job_progress(job_id, 4, _TOTAL_STAGES)
        callback(4, _TOTAL_STAGES, "Loading data graph")
        self.repository.load_graph(
            data_graph,
            data_iri,
            replace=False,
            progress=lambda current, total: callback(
                4, _TOTAL_STAGES, f"Loading data graph {current}/{total}"
            ),
        )
        self.repository.update_quality_job_progress(job_id, 5, _TOTAL_STAGES)
        callback(5, _TOTAL_STAGES, "Loading provenance graph")
        self.repository.load_graph(
            provenance_graph,
            provenance_iri,
            replace=False,
            progress=lambda current, total: callback(
                5, _TOTAL_STAGES, f"Loading provenance graph {current}/{total}"
            ),
        )

        prior_graphs = self.repository.supersede_active_quality_reports(
            report_number,
            job_id,
        )
        for graph_iri in prior_graphs:
            self.repository.drop_graph(graph_iri, ignore_missing=True)
        self.repository.complete_quality_job(
            job_id,
            ImportStatus.SUCCEEDED,
            graph_iris=(ontology_iri, data_iri, provenance_iri),
            observation_count=observation_count,
            activate=True,
        )
        if self._on_committed is not None:
            try:
                self._on_committed()
            except Exception:
                # A stale cache must never fail an already-active report.
                logger.exception("on_committed hook failed for quality job %s", job_id)
        callback(_TOTAL_STAGES, _TOTAL_STAGES, "Quality report active")

    def _fail_quality_job(self, job_id: str, error: Exception) -> None:
        """Mark a job FAILED, tolerating a persistence failure."""

        logger.exception("Quality job %s failed", job_id)
        try:
            self.repository.complete_quality_job(
                job_id,
                ImportStatus.FAILED,
                error_message=public_error_message(error, "Quality report extraction"),
            )
        except Exception:
            logger.exception("Could not persist failure for quality job %s", job_id)

    @staticmethod
    def _cleanup_staging(job_id: str) -> None:
        """Remove a job's staged upload, tolerating cleanup failure."""

        try:
            cleanup_staged_quality_upload(job_id)
        except Exception:
            logger.exception("Could not clean quality staging for job %s", job_id)

    def _run_coroutine(self, awaitable: Any) -> Any:
        """Run an extraction coroutine on the owning loop or a local CLI loop.

        Args:
            awaitable: Coroutine returned by the asynchronous extraction client.

        Returns:
            The coroutine result.
        """

        if self._async_loop is not None and self._async_loop.is_running():
            return asyncio.run_coroutine_threadsafe(
                awaitable, self._async_loop
            ).result()
        return asyncio.run(awaitable)

    @staticmethod
    def _snapshot_id(job_id: str, report: Any) -> str:
        """Return a stable source-snapshot id for the report PDF."""

        from app.kg.governance import digest

        report_number = report.report_metadata.report_number or job_id
        return digest(["quality-source-snapshot", job_id, report_number])[:24]

    def _provenance_graph(
        self, snapshot_id: str, filename: str, report: Any
    ) -> Any:
        """Build a minimal provenance graph for the report PDF.

        Reuses the DPP ``source-snapshot`` node kind and its existing ontology
        terms so the PDF is represented as a first-class provenance source that
        the QualityReport links to via ``dpp:reportSource``.

        Args:
            snapshot_id: Stable snapshot identifier.
            filename: Original PDF filename (stored as the source URI).
            report: Parsed quality report (for the observed/report date).

        Returns:
            An RDFLib graph containing one source-snapshot node.
        """

        captured_at = _iso_timestamp_or_none(report.report_metadata.report_date)
        return build_instance_graph(
            {
                "source_snapshots": [
                    {
                        "id": snapshot_id,
                        "source_system": "quality_report",
                        "source_uri": filename,
                        "captured_at": captured_at,
                    }
                ]
            }
        )


def _resolution_to_dump(resolved: ResolvedProducts) -> dict[str, Any]:
    """Serialize a ``ResolvedProducts`` to a JSON-safe dict for the draft row."""

    return {
        "material_ids": list(resolved.material_ids),
        "links": [
            {
                "subject_kind": link.subject_kind,
                "subject_id": link.subject_id,
                "subject_iri": link.subject_iri,
                "exists_in_active_dpp": link.exists_in_active_dpp,
            }
            for link in resolved.links
        ],
        "finding": resolved.finding,
    }


def _resolution_from_dump(dump: dict[str, Any]) -> ResolvedProducts:
    """Rehydrate a ``ResolvedProducts`` from its persisted draft dict."""

    return ResolvedProducts(
        material_ids=list(dump.get("material_ids", [])),
        links=[
            ProductLink(
                subject_kind=link["subject_kind"],
                subject_id=link["subject_id"],
                subject_iri=link["subject_iri"],
                exists_in_active_dpp=bool(link.get("exists_in_active_dpp")),
            )
            for link in dump.get("links", [])
        ],
        finding=dump.get("finding"),
    )


def _is_report_ingestable(report: Any) -> bool:
    """Return whether extraction produced an identified report with useful data.

    Args:
        report: Parsed :class:`QualityReport` extraction.

    Returns:
        True for a non-empty report number plus at least one component,
        observation, fibre result, or overall verdict.
    """

    report_number = report.report_metadata.report_number
    if not report_number or not str(report_number).strip():
        return False
    if (
        report.components
        or report.chemical_tests
        or report.colour_fastness
        or report.physical_tests
    ):
        return True
    if any(report.fibre_composition.model_dump(exclude_none=True).values()):
        return True
    verdicts = report.overall_assessment.model_dump(
        exclude_none=True,
        exclude={"tests_not_performed", "reason_for_non_performance"},
    )
    return any(verdicts.values())


def _iso_timestamp_or_none(value: Any) -> str | None:
    """Return a valid ISO-8601 timestamp string, otherwise ``None``.

    Args:
        value: Extracted report date or timestamp.

    Returns:
        Stripped ISO-8601 text accepted by the strict RDF timestamp mapper, or
        ``None`` when the report printed another date format.
    """

    if value is None:
        return None
    normalized = str(value).strip()
    if not normalized:
        return None
    try:
        datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    except ValueError:
        return None
    return normalized
