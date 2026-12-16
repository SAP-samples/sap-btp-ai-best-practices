"""Authenticated HTTP routes for DPP ingestion, governance, and reads."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from starlette.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, Response

from ..kg.adapters import ExportBundleAdapter
from ..kg.domain import ImportStatus, new_id
from ..kg.hana import ImportConflictError
from ..kg.uploads import (
    UploadTooLargeError,
    UploadValidationError,
    cleanup_staged_quality_upload,
    cleanup_staged_upload,
    stage_export_bundle,
    stage_quality_pdf,
)
from ..models.kg import (
    DppFieldsResponse,
    DppResponse,
    EvidenceView,
    FieldHistoryResponse,
    DppExportResponse,
    ExportBatchJobResponse,
    ExportBatchRequest,
    FieldAuthorityEditRequest,
    FieldAuthorityListResponse,
    FieldAuthorityUpdateResponse,
    FieldCriticalityEditRequest,
    FieldNotApplicableEditRequest,
    ImportResponse,
    PortfolioReadinessResponse,
    ReadinessView,
    ProductListResponse,
    ProductResolutionResponse,
    QualityDraftResponse,
    QualityObservationPageResponse,
    QualityOverrideRequest,
    QualityReportOverviewResponse,
    QualityReportsResponse,
    QualityJobResponse,
    ReadinessComparisonResponse,
    ReadinessResponse,
    RelatedResponse,
    UsageGroupListResponse,
    UsageSummaryResponse,
    UsageTimeseriesResponse,
)
from ..security import get_api_key

router = APIRouter(
    prefix="/api/v1",
    tags=["knowledge-graph"],
    dependencies=[Depends(get_api_key)],
)


def _backend(request: Request) -> Any:
    """Return the lifespan-managed backend service for the current request."""

    backend = getattr(request.app.state, "backend", None)
    if backend is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Knowledge-graph backend is not ready",
        )
    return backend


def _quality_backend(request: Request) -> Any:
    """Return the lifespan-managed quality-report backend for the request."""

    backend = getattr(request.app.state, "quality_backend", None)
    if backend is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Quality-report backend is not ready",
        )
    return backend


def _export_backend(request: Request) -> Any:
    """Return the lifespan-managed batch-export backend for the request."""

    backend = getattr(request.app.state, "export_backend", None)
    if backend is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Batch-export backend is not ready",
        )
    return backend


def _repository(request: Request) -> Any:
    """Return the lifespan-managed HANA repository for usage reads."""

    repository = getattr(request.app.state, "repository", None)
    if repository is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Repository is not ready",
        )
    return repository


def _not_found(resource: str, identifier: str) -> HTTPException:
    """Build a consistent not-found response without exposing backend details."""

    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"{resource} '{identifier}' was not found",
    )


@router.post(
    "/imports",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=ImportResponse,
)
async def create_import(
    request: Request,
    background_tasks: BackgroundTasks,
    contract_file: list[UploadFile] = File(...),
    preferred_files: list[UploadFile] = File(...),
    alternative_files: list[UploadFile] = File(...),
) -> ImportResponse:
    """Stage a multipart export bundle and queue its background import."""

    backend = _backend(request)
    import_id = new_id()
    if len(contract_file) != 1:
        for upload in [*contract_file, *preferred_files, *alternative_files]:
            await upload.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Exactly one contract_file must be uploaded",
        )
    try:
        staged = await stage_export_bundle(
            import_id,
            contract_file[0],
            preferred_files,
            alternative_files,
            max_bytes=backend.settings.upload_max_bytes,
        )
        await run_in_threadpool(ExportBundleAdapter(staged.source_root).probe)
    except UploadTooLargeError as error:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(error),
        ) from error
    except UploadValidationError as error:
        cleanup_staged_upload(import_id)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    except Exception as error:
        cleanup_staged_upload(import_id)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid export bundle: {type(error).__name__}",
        ) from error
    try:
        job = await run_in_threadpool(
            backend.create_import,
            source_root=staged.source_root,
            input_kind="multipart",
            adapter="multipart_exports",
            import_id=import_id,
            manifest=staged.manifest,
        )
    except ImportConflictError as error:
        cleanup_staged_upload(import_id)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
    except Exception:
        cleanup_staged_upload(import_id)
        raise
    background_tasks.add_task(backend.run_import, job["import_id"])
    return ImportResponse.model_validate(job)


@router.get("/imports/{import_id}", response_model=ImportResponse)
async def get_import(request: Request, import_id: str) -> ImportResponse:
    """Return durable progress and bounded diagnostics for one import."""

    try:
        job = await run_in_threadpool(_backend(request).get_import, import_id)
    except KeyError as error:
        raise _not_found("Import", import_id) from error
    return ImportResponse.model_validate(job)


@router.get("/products/resolve", response_model=ProductResolutionResponse)
async def resolve_product_identifier(
    request: Request,
    identifier: str = Query(min_length=1, max_length=16),
) -> ProductResolutionResponse:
    """Resolve an article, model, or variant identifier to DPP subjects."""

    try:
        result = await run_in_threadpool(
            _backend(request).reads.resolve_product,
            identifier,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    return ProductResolutionResponse.model_validate(result.data)


@router.get("/products", response_model=ProductListResponse)
async def list_products(
    request: Request,
    view: ReadinessView = Query(default="authoritative"),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=50),
    search: str | None = Query(default=None, max_length=200),
    refresh: bool = Query(default=False),
) -> ProductListResponse:
    """Return one searched page of published product models.

    Served from a cached snapshot (24h TTL); pass ``refresh=true`` to rebuild.
    """

    try:
        result = await run_in_threadpool(
            _backend(request).reads.list_products,
            view=view,
            offset=offset,
            limit=limit,
            search=search,
            refresh=refresh,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    return ProductListResponse.model_validate(result.data)


@router.get("/portfolio/readiness", response_model=PortfolioReadinessResponse)
async def get_portfolio_readiness(
    request: Request,
    view: ReadinessView = Query(default="authoritative"),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=50),
    search: str | None = Query(default=None, max_length=200),
    refresh: bool = Query(default=False),
) -> PortfolioReadinessResponse:
    """Return portfolio aggregates and one searched product-summary page.

    Served from a cached snapshot (24h TTL); pass ``refresh=true`` to rebuild.
    """

    try:
        result = await run_in_threadpool(
            _backend(request).reads.portfolio_readiness,
            view=view,
            offset=offset,
            limit=limit,
            search=search,
            refresh=refresh,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    return PortfolioReadinessResponse.model_validate(result.data)


@router.get("/dpp/{model_id}/readiness", response_model=ReadinessResponse)
async def get_dpp_readiness(
    request: Request,
    model_id: str,
    view: ReadinessView = Query(default="authoritative"),
    variant_id: str | None = Query(default=None),
) -> ReadinessResponse:
    """Return the readiness breakdown for one product model or variant."""

    try:
        result = await run_in_threadpool(
            _backend(request).reads.product_readiness,
            model_id=model_id,
            view=view,
            variant_id=variant_id,
        )
    except KeyError as error:
        raise _not_found("DPP", model_id) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    return ReadinessResponse.model_validate(result.data)


@router.get(
    "/dpp/{model_id}/readiness-comparison",
    response_model=ReadinessComparisonResponse,
)
async def get_dpp_readiness_comparison(
    request: Request,
    model_id: str,
    variant_id: str | None = Query(default=None),
) -> ReadinessComparisonResponse:
    """Return authoritative readiness beside all three stored evidence views."""

    try:
        result = await run_in_threadpool(
            _backend(request).reads.product_readiness_comparison,
            model_id=model_id,
            variant_id=variant_id,
        )
    except KeyError as error:
        raise _not_found("DPP", model_id) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    return ReadinessComparisonResponse.model_validate(result.data)


@router.get("/settings/field-authority", response_model=FieldAuthorityListResponse)
async def get_field_authority(request: Request) -> FieldAuthorityListResponse:
    """Return the editable per-field authoritative-source policy.

    One row per field with its name, criticality, current source (SAP/LABEL/QUALITY),
    source comment, and the stored view that source reads from.
    """

    result = await run_in_threadpool(
        _backend(request).reads.field_authority_overview,
    )
    return FieldAuthorityListResponse.model_validate(result.data)


@router.put("/settings/field-authority", response_model=FieldAuthorityUpdateResponse)
async def put_field_authority(
    request: Request,
    body: FieldAuthorityEditRequest,
) -> FieldAuthorityUpdateResponse:
    """Persist authoritative-source edits for one or more fields.

    Accepts ``{"edits": {"F072": "LABEL", ...}}``; each source must be SAP,
    LABEL or QUALITY. Invalidates cached portfolio snapshots so the authoritative view
    reflects the change on the next read.
    """

    try:
        result = await run_in_threadpool(
            _backend(request).reads.set_field_authority,
            body.edits,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    return FieldAuthorityUpdateResponse.model_validate(result.data)


@router.put("/settings/field-criticality", response_model=FieldAuthorityUpdateResponse)
async def put_field_criticality(
    request: Request,
    body: FieldCriticalityEditRequest,
) -> FieldAuthorityUpdateResponse:
    """Persist criticality edits for one or more fields.

    Accepts ``{"edits": {"F009": "VARIANT"}}``; each level must be NONE, MODEL,
    or VARIANT. Invalidates the cached readiness policy and portfolio snapshots
    so cockpit and material readiness reflect the change on the next read.
    """

    try:
        result = await run_in_threadpool(
            _backend(request).reads.set_field_criticality,
            body.edits,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    return FieldAuthorityUpdateResponse.model_validate(result.data)


@router.put(
    "/settings/field-not-applicable", response_model=FieldAuthorityUpdateResponse
)
async def put_field_not_applicable(
    request: Request,
    body: FieldNotApplicableEditRequest,
) -> FieldAuthorityUpdateResponse:
    """Persist "empty value is not applicable" edits for one or more fields.

    Accepts ``{"edits": {"F005": true}}``. A flagged field with no value is
    reported as ``NOT_APPLICABLE`` instead of ``MISSING`` and never counts as a
    gap. Invalidates the cached readiness policy and portfolio snapshots.
    """

    try:
        result = await run_in_threadpool(
            _backend(request).reads.set_field_not_applicable,
            body.edits,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    return FieldAuthorityUpdateResponse.model_validate(result.data)


@router.get("/dpp/{model_id}", response_model=DppResponse)
async def get_dpp(
    request: Request,
    model_id: str,
    view: EvidenceView = Query(default="current"),
    variant_id: str | None = Query(default=None),
    as_of: datetime | None = Query(default=None),
) -> DppResponse:
    """Return a temporal DPP projection for a model and optional variant."""

    try:
        result = await run_in_threadpool(
            _backend(request).get_dpp,
            model_id=model_id,
            view=view,
            variant_id=variant_id,
            as_of=as_of,
        )
    except KeyError as error:
        raise _not_found("DPP", model_id) from error
    return DppResponse.model_validate(result)


@router.get("/dpp/{model_id}/fields", response_model=DppFieldsResponse)
async def get_selected_dpp_fields(
    request: Request,
    model_id: str,
    field_id: list[str] = Query(min_length=1),
    view: EvidenceView = Query(default="current"),
    variant_id: str | None = Query(default=None),
) -> DppFieldsResponse:
    """Return only the explicitly selected DPP fields for one product."""

    try:
        result = await run_in_threadpool(
            _backend(request).reads.selected_dpp_fields,
            model_id=model_id,
            fields=field_id,
            view=view,
            variant_id=variant_id,
        )
    except KeyError as error:
        raise _not_found("DPP", model_id) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    return DppFieldsResponse.model_validate(result.data)


@router.get("/dpp/{model_id}/export", response_model=DppExportResponse)
async def export_dpp(
    request: Request,
    model_id: str,
    view: ReadinessView = Query(default="authoritative"),
    variant_id: str | None = Query(default=None),
    as_of: datetime | None = Query(default=None),
    envelope: bool = Query(default=False),
    include_missing: bool = Query(default=False),
    download: bool = Query(default=False),
) -> Any:
    """Export a product's full DPP as a section-grouped JSON object.

    ``envelope=false`` returns a clean spec object (normalized field name -> value);
    ``envelope=true`` wraps each field with governance/provenance. Set
    ``download=true`` to receive the same payload as a file attachment.
    """

    try:
        result = await run_in_threadpool(
            _backend(request).reads.export_dpp,
            model_id=model_id,
            view=view,
            variant_id=variant_id,
            as_of=as_of,
            envelope=envelope,
            include_missing=include_missing,
        )
    except KeyError as error:
        raise _not_found("DPP", model_id) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    if download:
        suffix = "-envelope" if envelope else ""
        variant_part = f"-{variant_id}" if variant_id else ""
        filename = f"dpp-{model_id}{variant_part}{suffix}.json"
        # Pretty-print the downloaded attachment (JSONResponse emits compact
        # JSON); the browser saves the body verbatim, so indent here.
        return Response(
            content=json.dumps(
                jsonable_encoder(result.data), ensure_ascii=False, indent=2
            ),
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"'
            },
        )
    return DppExportResponse.model_validate(result.data)


@router.post(
    "/dpp/export-batch",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=ExportBatchJobResponse,
)
async def create_batch_export(
    request: Request,
    background_tasks: BackgroundTasks,
    body: ExportBatchRequest,
) -> ExportBatchJobResponse:
    """Queue a background job that zips many product DPPs for download.

    Provide ``model_ids`` for an explicit selection or ``all_products=true`` to
    export every published product model. The job runs asynchronously; poll
    ``GET /dpp/export-batch/{job_id}`` and download the archive from
    ``GET /dpp/export-batch/{job_id}/download`` once it reports ``SUCCEEDED``.
    """

    selected = [code.strip() for code in (body.model_ids or []) if code.strip()]
    if not body.all_products and not selected:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide model_ids or set all_products=true",
        )
    # An explicit selection wins; whole-database export passes None to the job.
    model_ids = None if body.all_products else selected
    ebackend = _export_backend(request)
    job = await run_in_threadpool(
        ebackend.create_export_job,
        view=body.view,
        envelope=body.envelope,
        include_missing=body.include_missing,
        model_ids=model_ids,
    )
    background_tasks.add_task(ebackend.run_export_zip, job["job_id"])
    return ExportBatchJobResponse.model_validate(job)


@router.get(
    "/dpp/export-batch/{job_id}", response_model=ExportBatchJobResponse
)
async def get_batch_export(request: Request, job_id: str) -> ExportBatchJobResponse:
    """Return durable status and progress for one batch-export job."""

    try:
        job = await run_in_threadpool(
            _export_backend(request).get_export_job, job_id
        )
    except KeyError as error:
        raise _not_found("Batch export job", job_id) from error
    return ExportBatchJobResponse.model_validate(job)


@router.get("/dpp/export-batch/{job_id}/download")
async def download_batch_export(request: Request, job_id: str) -> FileResponse:
    """Stream the generated zip archive for a completed batch-export job."""

    try:
        job = await run_in_threadpool(
            _export_backend(request).get_export_job, job_id
        )
    except KeyError as error:
        raise _not_found("Batch export job", job_id) from error
    if job.get("status") != ImportStatus.SUCCEEDED.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Export job is not ready for download (status {job.get('status')})",
        )
    zip_path = job.get("zip_path")
    if not zip_path or not Path(zip_path).is_file():
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Export archive is no longer available; re-run the export",
        )
    filename = job.get("zip_filename") or f"dpp-export-{job_id}.zip"
    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=filename,
    )


@router.get(
    "/dpp/{model_id}/fields/{field_id}/history",
    response_model=FieldHistoryResponse,
)
async def get_field_history(
    request: Request,
    model_id: str,
    field_id: str,
    view: EvidenceView = Query(default="current"),
) -> FieldHistoryResponse:
    """Return chronological revisions and assertions for one DPP field."""

    try:
        result = await run_in_threadpool(
            _backend(request).get_field_history,
            model_id=model_id,
            field_id=field_id,
            view=view,
        )
    except KeyError as error:
        raise _not_found("Field history", f"{model_id}/{field_id}") from error
    return FieldHistoryResponse.model_validate(result)


@router.get("/dpp/{model_id}/related", response_model=RelatedResponse)
async def get_related(
    request: Request,
    model_id: str,
    dimension: list[str] | None = Query(default=None),
) -> RelatedResponse:
    """Return products related through the fixed approved graph dimensions."""

    try:
        kwargs: dict[str, Any] = {"model_id": model_id}
        if dimension is not None:
            kwargs["dimensions"] = dimension
        result = await run_in_threadpool(
            _backend(request).get_related,
            **kwargs,
        )
    except KeyError as error:
        raise _not_found("DPP", model_id) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    return RelatedResponse.model_validate(result)


@router.get("/dpp/{model_id}/quality-reports", response_model=QualityReportsResponse)
async def get_product_quality_reports(
    request: Request,
    model_id: str,
) -> QualityReportsResponse:
    """Return active quality-report overviews linked to one product model."""

    try:
        result = await run_in_threadpool(
            _backend(request).reads.quality_reports_for_model,
            model_id=model_id,
        )
    except (KeyError, LookupError) as error:
        raise _not_found("DPP quality reports", model_id) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    return QualityReportsResponse.model_validate(result.data)


@router.post(
    "/quality-reports",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=QualityJobResponse,
)
async def create_quality_report(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> QualityJobResponse:
    """Stage a quality-report PDF and queue background extraction to a draft.

    The job runs extraction and product resolution, then stops at
    ``AWAITING_REVIEW`` for the user to confirm or override the detected report
    number and material codes. Nothing is written to the knowledge graph until
    ``POST /quality-reports/{job_id}/confirm``.
    """

    qbackend = _quality_backend(request)
    job_id = new_id()
    try:
        staged = await stage_quality_pdf(
            job_id,
            file,
            max_bytes=qbackend.settings.upload_max_bytes,
        )
    except UploadTooLargeError as error:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(error),
        ) from error
    except UploadValidationError as error:
        cleanup_staged_quality_upload(job_id)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    except Exception as error:
        cleanup_staged_quality_upload(job_id)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid quality report upload: {type(error).__name__}",
        ) from error
    try:
        job = await run_in_threadpool(
            qbackend.create_quality_job,
            pdf_filename=staged.filename,
            pdf_sha256=staged.sha256,
            mime_type=staged.mime_type,
            job_id=job_id,
        )
    except Exception:
        cleanup_staged_quality_upload(job_id)
        raise
    background_tasks.add_task(
        qbackend.run_extract_to_draft,
        job["job_id"],
        staged_pdf_path=staged.pdf_path,
    )
    return QualityJobResponse.model_validate(job)


@router.get(
    "/quality-reports/by-number/{report_number}",
    response_model=QualityReportOverviewResponse,
)
async def get_quality_report_by_number(
    request: Request,
    report_number: str,
) -> QualityReportOverviewResponse:
    """Return one active report overview and distinct coverage counts."""

    try:
        result = await run_in_threadpool(
            _backend(request).reads.quality_report,
            report_number=report_number,
        )
    except KeyError as error:
        raise _not_found("Quality report", report_number) from error
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    return QualityReportOverviewResponse.model_validate(result.data)


@router.get(
    "/quality-reports/by-number/{report_number}/observations",
    response_model=QualityObservationPageResponse,
)
async def get_quality_report_observations(
    request: Request,
    report_number: str,
    kind: Literal["chemical", "colour_fastness", "physical"] | None = Query(
        default=None
    ),
    family: str | None = Query(default=None, max_length=120),
    test_type: str | None = Query(default=None, max_length=120),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
) -> QualityObservationPageResponse:
    """Return a stable, filtered, report-grain quality observation page."""

    try:
        result = await run_in_threadpool(
            _backend(request).reads.quality_observations,
            report_number=report_number,
            kind=kind,
            family=family,
            test_type=test_type,
            offset=offset,
            limit=limit,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    return QualityObservationPageResponse.model_validate(result.data)


@router.get("/quality-reports/{job_id}", response_model=QualityJobResponse)
async def get_quality_report(request: Request, job_id: str) -> QualityJobResponse:
    """Return durable status and result for one quality-report ingestion job."""

    try:
        job = await run_in_threadpool(
            _quality_backend(request).get_quality_job, job_id
        )
    except KeyError as error:
        raise _not_found("Quality report job", job_id) from error
    return QualityJobResponse.model_validate(job)


def _draft_view(job: dict[str, Any]) -> dict[str, Any]:
    """Shape a quality job row into the review-draft response payload."""

    resolution = job.get("resolution") or {}
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "report_number": job.get("report_number"),
        "material_ids": resolution.get("material_ids", []),
        "resolved": [
            {
                "subject_type": link.get("subject_kind"),
                "identifier": link.get("subject_id"),
                "subject_iri": link.get("subject_iri"),
                "exists_in_active_dpp": link.get("exists_in_active_dpp", False),
            }
            for link in resolution.get("links", [])
        ],
        "product_resolved": job.get("product_resolved", False),
        "finding": job.get("finding"),
    }


@router.get(
    "/quality-reports/{job_id}/draft", response_model=QualityDraftResponse
)
async def get_quality_draft(
    request: Request, job_id: str
) -> QualityDraftResponse:
    """Return the extracted draft (detected codes + resolved products)."""

    try:
        job = await run_in_threadpool(
            _quality_backend(request).get_quality_job, job_id
        )
    except KeyError as error:
        raise _not_found("Quality report job", job_id) from error
    return QualityDraftResponse.model_validate(_draft_view(job))


@router.patch(
    "/quality-reports/{job_id}", response_model=QualityDraftResponse
)
async def override_quality_draft(
    request: Request,
    job_id: str,
    payload: QualityOverrideRequest,
) -> QualityDraftResponse:
    """Apply reviewer corrections to a draft and re-resolve products.

    Only permitted while the job is awaiting review (409 otherwise).
    """

    try:
        job = await run_in_threadpool(
            _quality_backend(request).override_quality_draft,
            job_id,
            report_number=payload.report_number,
            material_ids=payload.material_ids,
        )
    except KeyError as error:
        raise _not_found("Quality report job", job_id) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
    return QualityDraftResponse.model_validate(_draft_view(job))


@router.post(
    "/quality-reports/{job_id}/confirm",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=QualityJobResponse,
)
async def confirm_quality_report(
    request: Request,
    background_tasks: BackgroundTasks,
    job_id: str,
) -> QualityJobResponse:
    """Confirm a reviewed draft and queue its commit into the knowledge graph."""

    qbackend = _quality_backend(request)
    try:
        job = await run_in_threadpool(qbackend.get_quality_job, job_id)
    except KeyError as error:
        raise _not_found("Quality report job", job_id) from error
    if job["status"] != "AWAITING_REVIEW":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job {job_id} is not awaiting review (status {job['status']})",
        )
    background_tasks.add_task(qbackend.run_commit, job_id)
    return QualityJobResponse.model_validate(job)


@router.post(
    "/quality-reports/{job_id}/reject", response_model=QualityJobResponse
)
async def reject_quality_report(
    request: Request, job_id: str
) -> QualityJobResponse:
    """Reject a reviewed draft, discarding it without touching the graph."""

    qbackend = _quality_backend(request)
    try:
        job = await run_in_threadpool(qbackend.get_quality_job, job_id)
    except KeyError as error:
        raise _not_found("Quality report job", job_id) from error
    if job["status"] != "AWAITING_REVIEW":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job {job_id} is not awaiting review (status {job['status']})",
        )
    await run_in_threadpool(
        qbackend.repository.complete_quality_job,
        job_id,
        ImportStatus.FAILED,
        error_message="Draft rejected by reviewer",
    )
    return QualityJobResponse.model_validate(
        await run_in_threadpool(qbackend.get_quality_job, job_id)
    )


@router.get("/usage/summary", response_model=UsageSummaryResponse)
async def get_usage_summary(
    request: Request,
    date_from: datetime | None = Query(default=None, alias="from"),
    date_to: datetime | None = Query(default=None, alias="to"),
    subject_id: str | None = Query(default=None, max_length=40),
    operation: str | None = Query(default=None, max_length=80),
) -> UsageSummaryResponse:
    """Return summed token totals and call stats over an optional filter."""

    result = await run_in_threadpool(
        _repository(request).aggregate_usage,
        date_from=date_from,
        date_to=date_to,
        subject_id=subject_id,
        operation=operation,
    )
    return UsageSummaryResponse.model_validate(result)


@router.delete("/usage", status_code=status.HTTP_204_NO_CONTENT)
async def reset_usage(request: Request) -> Response:
    """Permanently clear the HANA-backed token-usage dashboard history."""

    await run_in_threadpool(_repository(request).clear_usage)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/usage/by-operation", response_model=UsageGroupListResponse)
async def get_usage_by_operation(
    request: Request,
    date_from: datetime | None = Query(default=None, alias="from"),
    date_to: datetime | None = Query(default=None, alias="to"),
    limit: int = Query(default=50, ge=1, le=200),
) -> UsageGroupListResponse:
    """Return four-category token totals grouped by operation."""

    groups = await run_in_threadpool(
        _repository(request).usage_by,
        "OPERATION",
        date_from=date_from,
        date_to=date_to,
        limit=limit,
    )
    return UsageGroupListResponse.model_validate(
        {"dimension": "operation", "groups": groups}
    )


@router.get("/usage/by-product", response_model=UsageGroupListResponse)
async def get_usage_by_product(
    request: Request,
    date_from: datetime | None = Query(default=None, alias="from"),
    date_to: datetime | None = Query(default=None, alias="to"),
    limit: int = Query(default=50, ge=1, le=200),
) -> UsageGroupListResponse:
    """Return four-category token totals grouped by product and model."""

    groups = await run_in_threadpool(
        _repository(request).usage_by_product,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
    )
    return UsageGroupListResponse.model_validate(
        {"dimension": "subject_id", "groups": groups}
    )


@router.get("/usage/timeseries", response_model=UsageTimeseriesResponse)
async def get_usage_timeseries(
    request: Request,
    date_from: datetime | None = Query(default=None, alias="from"),
    date_to: datetime | None = Query(default=None, alias="to"),
    subject_id: str | None = Query(default=None, max_length=40),
    operation: str | None = Query(default=None, max_length=80),
) -> UsageTimeseriesResponse:
    """Return daily four-category token totals grouped by model."""

    points = await run_in_threadpool(
        _repository(request).usage_timeseries,
        date_from=date_from,
        date_to=date_to,
        subject_id=subject_id,
        operation=operation,
    )
    return UsageTimeseriesResponse.model_validate(
        {"bucket": "day", "points": points}
    )
