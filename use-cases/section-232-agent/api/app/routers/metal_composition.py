"""FastAPI router for metal composition prediction."""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Any, List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi import Path as PathParam
from fastapi.responses import Response

from ..models.metal_composition import (
    ClassificationJobStatusResponse,
    ClassificationJobSubmissionResponse,
    ClassificationResetResponse,
    ClassificationStatsResponse,
    DocumentAssignmentRequest,
    HTSCatalogSourceDeleteResponse,
    HTSCatalogSourceListResponse,
    HTSCatalogSourceUploadResponse,
    ItemClassifyBatchRequest,
    ItemPredictBatchRequest,
    ItemPredictRequest,
    MetalCompositionAppSettings,
    MetalCompositionAppSettingsUpdateRequest,
    MetalCompositionItemDetail,
    MetalCompositionItemListResponse,
    Section232CancelDraftBatchResponse,
    Section232ClassificationResponse,
    Section232DraftBatchProcessResponse,
    Section232DraftRuleDeleteResponse,
    Section232DraftRuleListResponse,
    Section232DraftRuleBulkReviewRequest,
    Section232DraftRuleBulkReviewResponse,
    Section232DraftRuleReviewRequest,
    Section232DraftRuleReviewResponse,
    Section232DirectClassificationRequest,
    Section232EligibleCodeDetailListResponse,
    Section232EligibleCodeListResponse,
    Section232PublishDraftBatchResponse,
    Section232PublishedRuleDeleteResponse,
    Section232ResetResponse,
    Section232RulesetSummaryResponse,
    Section232ReviewWorkspaceResponse,
    Section232SourceListResponse,
)
from ..rate_limit import limit_llm_calls, limit_uploads
from ..security import AuthenticatedUser, require_user
from ..services.metal_composition import (
    MetalCompositionService,
    get_metal_composition_service,
)
from ..services.metal_composition.documents import DocumentValidationError
from ..services.metal_composition.limits import get_resource_limits
from .upload_guards import (
    read_bounded_form,
    read_pdf_uploads,
    read_upload_limited,
    reject_oversized_request,
    uploaded_files,
    validate_pdf_content,
)
from ..services.metal_composition.service import (
    ClassificationAlreadyRunningError,
    ExportReportUnavailableError,
    MissingDocumentsConfirmationRequiredError,
)


logger = logging.getLogger(__name__)

# Every route requires a signed-in user ($XSAPPNAME.User); see app/security.py.
router = APIRouter(dependencies=[Depends(require_user)])

# Input limits for identifiers and free-text filters (finding #66). Path
# parameters accept only identifier characters, so a value cannot carry extra
# path segments or query parameters. Text filters are bounded in length and
# may not contain control characters.
ITEM_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9:._-]{0,127}$"
JOB_ID_PATTERN = r"^[A-Za-z0-9-]{1,64}$"
TEXT_FILTER_PATTERN = r"^[^\x00-\x1f\x7f]*$"
TEXT_FILTER_MAX_LENGTH = 200


def _text_filter(description: str = "") -> Any:
    """Return a ``Query`` for an optional, bounded free-text filter."""
    return Query(None, max_length=TEXT_FILTER_MAX_LENGTH, pattern=TEXT_FILTER_PATTERN, description=description)


ItemIdParam = Annotated[str, PathParam(pattern=ITEM_ID_PATTERN)]
JobIdParam = Annotated[str, PathParam(pattern=JOB_ID_PATTERN)]



def _form_bool(value: object, *, default: bool = False) -> bool:
    """Return a boolean parsed from a multipart form value.

    Inputs:
        value: Raw value from ``request.form()``.
        default: Fallback returned when the field is omitted or blank.

    Expected output:
        ``True`` for common truthy strings and ``False`` for common falsey
        strings or missing values.
    """

    if value is None:
        return default
    text = str(value).strip().lower()
    if not text:
        return default
    return text in {"1", "true", "yes", "on"}


@router.post("/section-232/classify", response_model=Section232ClassificationResponse)
def classify_section_232(
    payload: Section232DirectClassificationRequest,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> Section232ClassificationResponse:
    return service.classify_section_232(payload)


@router.get("/app-settings", response_model=MetalCompositionAppSettings)
def get_app_settings(
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> MetalCompositionAppSettings:
    return service.get_app_settings()


@router.put("/app-settings", response_model=MetalCompositionAppSettings)
def update_app_settings(
    payload: MetalCompositionAppSettingsUpdateRequest,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> MetalCompositionAppSettings:
    return service.update_app_settings(
        use_material_master_metal_composition=payload.use_material_master_metal_composition,
    )


@router.get("/section-232/ruleset-summary", response_model=Section232RulesetSummaryResponse)
def get_section_232_ruleset_summary(
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> Section232RulesetSummaryResponse:
    return service.get_section_232_ruleset_summary()


@router.get("/section-232/review", response_model=Section232ReviewWorkspaceResponse)
def get_section_232_review_workspace(
    batch_id: Optional[str] = _text_filter(),
    version: Optional[str] = _text_filter(),
    hts_query: Optional[str] = _text_filter(),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> Section232ReviewWorkspaceResponse:
    normalized_batch_id = (batch_id or "").strip() or None
    normalized_version = (version or "").strip() or None
    if bool(normalized_batch_id) == bool(normalized_version):
        raise HTTPException(status_code=422, detail="Provide exactly one of batch_id or version.")
    try:
        return service.get_section_232_review_workspace(
            batch_id=normalized_batch_id,
            version=normalized_version,
            hts_query=hts_query,
            limit=limit,
            offset=offset,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=exc.args[0] if exc.args else "Review workspace not found") from exc


@router.get("/section-232/sources", response_model=Section232SourceListResponse)
def list_section_232_sources(
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> Section232SourceListResponse:
    return service.list_section_232_sources()


@router.post(
    "/section-232/draft-batches/process",
    response_model=Section232DraftBatchProcessResponse,
    status_code=201,
    dependencies=[Depends(limit_llm_calls)],
)
async def process_section_232_draft_batch(
    request: Request,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> Section232DraftBatchProcessResponse:
    """Upload Section 232 source PDFs and interpret them into a draft batch.

    Files are read with bounded size and validated (page count, page size)
    before any parsing or LLM call; the blocking processing runs in a worker
    thread so the event loop stays responsive.
    """
    form, uploads = await _read_section_232_uploads(request)
    try:
        return await asyncio.to_thread(
            service.process_section_232_draft_batch,
            uploads=uploads,
            include_token_usage=_form_bool(form.get("include_token_usage")),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def _read_section_232_uploads(request: Request):
    """Read the Section 232 PDFs of a request within the configured limits."""
    limits = get_resource_limits()
    return await read_pdf_uploads(
        request,
        max_files=limits.section232_max_upload_files,
        max_file_bytes=limits.section232_max_upload_bytes,
        max_total_bytes=limits.section232_max_upload_total_bytes,
        limits=limits,
    )


@router.get(
    "/section-232/draft-batches/{batch_id}/rules",
    response_model=Section232DraftRuleListResponse,
)
def list_section_232_draft_rules(
    batch_id: str,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> Section232DraftRuleListResponse:
    try:
        return service.list_section_232_draft_rules(
            batch_id=batch_id,
            limit=limit,
            offset=offset,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete(
    "/section-232/draft-batches/{batch_id}",
    response_model=Section232CancelDraftBatchResponse,
)
def cancel_section_232_draft_batch(
    batch_id: str,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> Section232CancelDraftBatchResponse:
    try:
        return service.cancel_section_232_draft_batch(batch_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.patch(
    "/section-232/draft-batches/{batch_id}/rules",
    response_model=Section232DraftRuleBulkReviewResponse,
)
def review_section_232_draft_rules(
    batch_id: str,
    payload: Section232DraftRuleBulkReviewRequest,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> Section232DraftRuleBulkReviewResponse:
    max_ids = get_resource_limits().section232_max_bulk_review_ids
    if len(payload.candidate_ids or []) > max_ids or len(payload.excluded_candidate_ids or []) > max_ids:
        raise HTTPException(status_code=422, detail=f"At most {max_ids} candidate ids can be sent at once.")
    try:
        return service.review_section_232_draft_rules(
            batch_id=batch_id,
            candidate_ids=payload.candidate_ids,
            selection_mode=payload.selection_mode,
            excluded_candidate_ids=payload.excluded_candidate_ids,
            decision=payload.decision,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.patch(
    "/section-232/draft-batches/{batch_id}/rules/{candidate_id}",
    response_model=Section232DraftRuleReviewResponse,
)
def review_section_232_draft_rule(
    batch_id: str,
    candidate_id: str,
    payload: Section232DraftRuleReviewRequest,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> Section232DraftRuleReviewResponse:
    try:
        return service.review_section_232_draft_rule(
            batch_id=batch_id,
            candidate_id=candidate_id,
            decision=payload.decision,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.delete(
    "/section-232/draft-batches/{batch_id}/hts-codes/{hts_code}",
    response_model=Section232DraftRuleDeleteResponse,
)
def delete_section_232_draft_hts_code(
    batch_id: str,
    hts_code: str,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> Section232DraftRuleDeleteResponse:
    try:
        return service.delete_section_232_draft_hts_code(
            batch_id=batch_id,
            hts_code=hts_code,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post(
    "/section-232/draft-batches/{batch_id}/publish",
    response_model=Section232PublishDraftBatchResponse,
)
def publish_section_232_draft_batch(
    batch_id: str,
    service: MetalCompositionService = Depends(get_metal_composition_service),
    user: AuthenticatedUser = Depends(require_user),
) -> Section232PublishDraftBatchResponse:
    """Publish the accepted rules of a draft batch as a new ruleset version.

    The publisher recorded in ``PUBLISHED_BY`` is the validated caller, never
    a value supplied in the request.
    """
    try:
        return service.publish_section_232_draft_batch(
            batch_id=batch_id,
            published_by=user.user_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post(
    "/section-232/published/hts-codes/{hts_code}/delete",
    response_model=Section232PublishedRuleDeleteResponse,
)
def delete_section_232_published_hts_code(
    hts_code: str,
    service: MetalCompositionService = Depends(get_metal_composition_service),
    user: AuthenticatedUser = Depends(require_user),
) -> Section232PublishedRuleDeleteResponse:
    """Delete the published rules of one HTS code by publishing a new version.

    ``DELETED_BY`` / ``PUBLISHED_BY`` record the validated caller, never a
    value supplied in the request.
    """
    try:
        return service.delete_section_232_published_hts_code(
            hts_code=hts_code,
            published_by=user.user_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post(
    "/section-232/sources",
    response_model=Section232DraftBatchProcessResponse,
    status_code=201,
    dependencies=[Depends(limit_llm_calls)],
)
async def upload_section_232_sources(
    request: Request,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> Section232DraftBatchProcessResponse:
    """Alias of ``POST /section-232/draft-batches/process`` (same limits and processing)."""
    form, uploads = await _read_section_232_uploads(request)
    try:
        return await asyncio.to_thread(
            service.process_section_232_draft_batch,
            uploads=uploads,
            include_token_usage=_form_bool(form.get("include_token_usage")),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/section-232/eligible-hts-codes", response_model=Section232EligibleCodeListResponse)
def list_section_232_eligible_hts_codes(
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> Section232EligibleCodeListResponse:
    return service.list_section_232_eligible_hts_codes()


@router.get(
    "/section-232/eligible-hts-codes/details",
    response_model=Section232EligibleCodeDetailListResponse,
)
def list_section_232_eligible_hts_code_details(
    query: Optional[str] = _text_filter(),
    limit: int = Query(100, ge=1, le=250),
    offset: int = Query(0, ge=0),
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> Section232EligibleCodeDetailListResponse:
    return service.list_section_232_eligible_hts_code_details(
        query=query,
        limit=limit,
        offset=offset,
    )


@router.post("/section-232/reset", response_model=Section232ResetResponse)
def reset_section_232_data(
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> Section232ResetResponse:
    return service.reset_section_232_data()


@router.get("/classifications/stats", response_model=ClassificationStatsResponse)
def get_classification_stats(
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> ClassificationStatsResponse:
    return service.get_classification_stats()


@router.post("/classifications/reset", response_model=ClassificationResetResponse)
def reset_classifications(
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> ClassificationResetResponse:
    return service.reset_classifications()


@router.get("/hts-catalog/sources", response_model=HTSCatalogSourceListResponse)
def list_hts_catalog_sources(
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> HTSCatalogSourceListResponse:
    return service.list_hts_catalog_sources()


@router.post(
    "/hts-catalog/sources",
    response_model=HTSCatalogSourceUploadResponse,
    status_code=201,
    dependencies=[Depends(limit_uploads)],
)
async def upload_hts_catalog_sources(
    request: Request,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> HTSCatalogSourceUploadResponse:
    """Upload HTS chapter CSVs (and the optional code map) and recompile the catalog.

    File count, per-file size and total size are bounded; the catalog
    compilation runs in a worker thread.
    """
    limits = get_resource_limits()
    reject_oversized_request(request, limits.hts_catalog_max_upload_total_bytes + 1024 * 1024)
    form = await read_bounded_form(request, max_files=limits.hts_catalog_max_upload_files)
    upload_files = uploaded_files(form)
    if not upload_files:
        raise HTTPException(status_code=422, detail="At least one CSV file is required.")

    uploads: List[tuple[str, bytes]] = []
    total = 0
    for upload_file in upload_files:
        if not (upload_file.filename or "").lower().endswith(".csv"):
            raise HTTPException(status_code=422, detail="Uploaded HTS catalog files must all be CSVs.")
        content = await read_upload_limited(upload_file, limits.hts_catalog_max_upload_bytes, label="CSV file")
        total += len(content)
        if total > limits.hts_catalog_max_upload_total_bytes:
            raise HTTPException(status_code=413, detail="The uploaded CSV files are too large in total.")
        uploads.append((upload_file.filename or "chapter.csv", content))

    try:
        return await asyncio.to_thread(service.upload_hts_catalog_sources, uploads=uploads)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/hts-catalog/sources/{filename}", response_model=HTSCatalogSourceDeleteResponse)
def delete_hts_catalog_source(
    filename: str,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> HTSCatalogSourceDeleteResponse:
    try:
        return service.delete_hts_catalog_source(filename=filename)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/items", response_model=MetalCompositionItemListResponse)
def list_metal_composition_items(
    priority: Optional[str] = _text_filter(),
    business_segment: Optional[str] = _text_filter(),
    product_code: Optional[str] = _text_filter(),
    product_code_exact: bool = Query(
        False,
        description="Match the normalized product code exactly instead of using substring search.",
    ),
    pn_revised_standardized: Optional[str] = _text_filter(),
    new_part_description: Optional[str] = _text_filter(),
    part_description: Optional[str] = _text_filter(),
    has_documents: Optional[bool] = Query(None),
    is_classified: Optional[bool] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> MetalCompositionItemListResponse:
    return service.list_items(
        priority=priority,
        business_segment=business_segment,
        product_code=product_code,
        product_code_exact=product_code_exact,
        pn_revised_standardized=pn_revised_standardized,
        new_part_description=new_part_description,
        part_description=part_description,
        has_documents=has_documents,
        is_classified=is_classified,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/items/predict",
    response_model=ClassificationJobSubmissionResponse,
    status_code=202,
    dependencies=[Depends(limit_llm_calls)],
)
def predict_item(
    payload: ItemPredictRequest,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> ClassificationJobSubmissionResponse:
    try:
        return service.submit_predict_item_job(
            payload.item_id,
            document_mode=payload.document_mode,
            include_token_usage=payload.include_token_usage,
        )
    except MissingDocumentsConfirmationRequiredError as exc:
        raise HTTPException(status_code=409, detail=exc.detail.model_dump()) from exc
    except ClassificationAlreadyRunningError as exc:
        raise HTTPException(status_code=409, detail=exc.detail.model_dump()) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/items/predict-batch",
    response_model=ClassificationJobSubmissionResponse,
    status_code=202,
    dependencies=[Depends(limit_llm_calls)],
)
def predict_item_batch(
    payload: ItemPredictBatchRequest,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> ClassificationJobSubmissionResponse:
    if len(payload.item_ids) > service.settings.batch_max_items:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Batch size {len(payload.item_ids)} exceeds maximum of "
                f"{service.settings.batch_max_items}."
            ),
        )
    try:
        return service.submit_predict_items_job(
            payload.item_ids,
            document_mode=payload.document_mode,
            include_token_usage=payload.include_token_usage,
        )
    except MissingDocumentsConfirmationRequiredError as exc:
        raise HTTPException(status_code=409, detail=exc.detail.model_dump()) from exc
    except ClassificationAlreadyRunningError as exc:
        raise HTTPException(status_code=409, detail=exc.detail.model_dump()) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/items/classify-batch",
    response_model=ClassificationJobSubmissionResponse,
    status_code=202,
    dependencies=[Depends(limit_llm_calls)],
)
def classify_item_batch(
    payload: ItemClassifyBatchRequest,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> ClassificationJobSubmissionResponse:
    if len(payload.item_ids) > service.settings.batch_max_items:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Batch size {len(payload.item_ids)} exceeds maximum of "
                f"{service.settings.batch_max_items}."
            ),
        )
    try:
        return service.submit_classify_items_job(
            payload.item_ids,
            confirm_missing_documents=payload.confirm_missing_documents,
        )
    except MissingDocumentsConfirmationRequiredError as exc:
        raise HTTPException(status_code=409, detail=exc.detail.model_dump()) from exc
    except ClassificationAlreadyRunningError as exc:
        raise HTTPException(status_code=409, detail=exc.detail.model_dump()) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/classification-jobs/{job_id}", response_model=ClassificationJobStatusResponse)
def get_classification_job_status(
    job_id: JobIdParam,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> ClassificationJobStatusResponse:
    try:
        return service.get_classification_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/items/{item_id}", response_model=MetalCompositionItemDetail)
def get_item_detail(
    item_id: ItemIdParam,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> MetalCompositionItemDetail:
    try:
        return service.get_item_detail(item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/items/{item_id}/export-report")
def export_item_report(
    item_id: ItemIdParam,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> Response:
    try:
        filename, pdf_bytes = service.export_classification_report(item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ExportReportUnavailableError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.put(
    "/items/{item_id}/documents",
    response_model=MetalCompositionItemDetail,
    dependencies=[Depends(limit_uploads)],
)
def replace_item_documents(
    item_id: ItemIdParam,
    payload: DocumentAssignmentRequest,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> MetalCompositionItemDetail:
    try:
        return service.replace_item_documents(item_id, document_paths=payload.document_paths)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DocumentValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/items/{item_id}/documents/upload",
    response_model=MetalCompositionItemDetail,
    dependencies=[Depends(limit_uploads)],
)
async def upload_item_document(
    item_id: ItemIdParam,
    file: UploadFile = File(...),
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> MetalCompositionItemDetail:
    """Upload one PDF for an item (bounded size, validated pages) and assign it."""
    limits = get_resource_limits()
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Uploaded file must be a PDF.")
    content = await read_upload_limited(file, limits.max_upload_pdf_bytes, label="PDF")
    validate_pdf_content(content, limits)
    try:
        return await asyncio.to_thread(
            service.upload_item_document,
            item_id,
            filename=file.filename or "uploaded.pdf",
            content=content,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DocumentValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/items/{item_id}/classify",
    response_model=ClassificationJobSubmissionResponse,
    status_code=202,
    dependencies=[Depends(limit_llm_calls)],
)
def classify_single_item(
    item_id: ItemIdParam,
    service: MetalCompositionService = Depends(get_metal_composition_service),
) -> ClassificationJobSubmissionResponse:
    try:
        return service.submit_classify_item_job(item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except MissingDocumentsConfirmationRequiredError as exc:
        raise HTTPException(status_code=409, detail=exc.detail.model_dump()) from exc
    except ClassificationAlreadyRunningError as exc:
        raise HTTPException(status_code=409, detail=exc.detail.model_dump()) from exc
    except DocumentValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
