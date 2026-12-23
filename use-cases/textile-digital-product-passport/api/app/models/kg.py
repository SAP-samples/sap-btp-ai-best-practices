"""Pydantic contracts for the versioned DPP knowledge-graph API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing_extensions import Annotated

EvidenceView = Literal["printed_label", "current", "differences"]
# Views selectable on readiness/export/portfolio endpoints. Extends the three
# stored evidence views with the synthetic "authoritative" combined view (each
# field taken from its authoritative source). Raw DPP projection and history
# endpoints stay on EvidenceView because they read a single stored view.
ReadinessView = Literal["printed_label", "current", "differences", "authoritative"]
# Keys of the product readiness-comparison response: every readiness view plus
# the synthetic "quality_report" view derived from committed lab quality
# reports. Response-only; never accepted as a query parameter.
ComparisonView = Literal[
    "printed_label", "current", "differences", "authoritative", "quality_report"
]
ImportState = Literal[
    "QUEUED", "RUNNING", "SUCCEEDED", "NO_CHANGE", "REJECTED", "FAILED"
]
QualityJobState = Literal[
    "QUEUED", "RUNNING", "AWAITING_REVIEW", "COMMITTING", "SUCCEEDED", "FAILED"
]
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ApiModel(BaseModel):
    """Base API model that preserves additive backend response fields."""

    model_config = ConfigDict(extra="allow")


class ValidationFindingResponse(ApiModel):
    """Bounded import validation diagnostic returned to polling clients."""

    severity: str
    code: str
    message: str
    snapshot_id: str | None = None
    record_id: str | None = None
    created_at: datetime | None = None


class ImportResponse(ApiModel):
    """Durable import job state returned by trigger and polling endpoints."""

    import_id: str
    adapter: str
    status: ImportState
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    progress_current: int = 0
    progress_total: int = 0
    source_count: int = 0
    record_count: int = 0
    assertion_count: int = 0
    is_active_release: bool = False
    contract_hash: str | None = None
    dataset_hash: str | None = None
    ontology_graph_iri: str | None = None
    data_graph_iri: str | None = None
    provenance_graph_iri: str | None = None
    error_message: str | None = None
    validation_findings: list[ValidationFindingResponse] = Field(default_factory=list)


class QualityJobResponse(ApiModel):
    """Durable quality-report ingestion job state for trigger and polling."""

    job_id: str
    status: QualityJobState
    pdf_filename: str
    pdf_sha256: str
    mime_type: str | None = None
    report_number: str | None = None
    material_id: str | None = None
    subject_type: str | None = None
    subject_iri: str | None = None
    product_resolved: bool = False
    ontology_graph_iri: str | None = None
    data_graph_iri: str | None = None
    provenance_graph_iri: str | None = None
    observation_count: int = 0
    is_active_release: bool = False
    progress_current: int = 0
    progress_total: int = 0
    finding: str | None = None
    error_message: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


ExportJobState = Literal["QUEUED", "RUNNING", "SUCCEEDED", "FAILED"]


# Largest explicit batch-export selection (finding #40); larger exports use
# all_products=true.
MAX_EXPORT_SELECTION = 5000


class ExportBatchRequest(ApiModel):
    """Batch DPP-export request: an explicit selection or the whole database."""

    model_ids: (
        list[Annotated[str, StringConstraints(max_length=32)]] | None
    ) = Field(default=None, max_length=MAX_EXPORT_SELECTION)
    all_products: bool = False
    view: ReadinessView = "authoritative"
    envelope: bool = False
    include_missing: bool = False


class ExportBatchJobResponse(ApiModel):
    """Durable batch-export job state for trigger and polling."""

    job_id: str
    status: ExportJobState
    view: str | None = None
    envelope: bool = False
    include_missing: bool = False
    progress_current: int = 0
    progress_total: int = 0
    product_count: int = 0
    error_count: int = 0
    zip_filename: str | None = None
    error_message: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class QualityResolvedLink(ApiModel):
    """One product subject a quality report's material id resolved to."""

    subject_type: str | None = None
    identifier: str | None = None
    subject_iri: str | None = None
    exists_in_active_dpp: bool = False


class QualityDraftResponse(ApiModel):
    """Extracted draft awaiting review, with detected codes and resolution."""

    job_id: str
    status: QualityJobState
    report_number: str | None = None
    material_ids: list[str] = Field(default_factory=list)
    resolved: list[QualityResolvedLink] = Field(default_factory=list)
    product_resolved: bool = False
    finding: str | None = None
    # Contradictory verdicts found in the extracted data (finding #9).
    review_warnings: list[str] = Field(default_factory=list)


class QualityOverrideRequest(BaseModel):
    """Reviewer corrections applied to a draft before commit."""

    report_number: str | None = Field(default=None, max_length=200)
    material_ids: list[str] | None = Field(default=None)


class ProvenanceResponse(ApiModel):
    """Source evidence attached to a selected field value."""

    source_snapshot_id: str | None = None
    source_record_id: str | None = None
    source_kind: str | None = None
    locator: str | None = None
    observed_at: datetime | None = None
    recorded_at: datetime | None = None


class FieldValueResponse(ApiModel):
    """One contract field and its selected, governance-aware value."""

    field_id: str
    name: str
    value: Any = None
    candidate_value: Any = None
    details: Any = None
    raw_value: Any = None
    unit: str | None = None
    field_revision: int | None = None
    governance_status: str = "CANDIDATE"
    value_status: str = "MISSING"
    observed_at: datetime | None = None
    recorded_at: datetime | None = None
    published_at: datetime | None = None
    provenance: list[ProvenanceResponse] = Field(default_factory=list)


class DppResponse(ApiModel):
    """Versioned DPP projection containing all field definitions."""

    model_id: str
    variant_id: str | None = None
    view: EvidenceView
    as_of: datetime | None = None
    dpp_uuid: str | None = None
    version: str | None = None
    contract_hash: str
    issued_at: datetime | None = None
    updated_at: datetime | None = None
    fields: list[FieldValueResponse]


class DppFieldsResponse(DppResponse):
    """Bounded DPP projection containing only explicitly selected fields."""

    requested_fields: list[str] = Field(default_factory=list)
    resolved_field_ids: list[str] = Field(default_factory=list)
    unresolved_fields: list[str] = Field(default_factory=list)


class ProductResolutionMatch(ApiModel):
    """One active or dangling product subject resolved from an identifier."""

    subject_type: Literal["model", "variant"]
    identifier: str
    exists_in_active_dpp: bool
    size: str | None = None
    ean: str | None = None


class ProductResolutionResponse(ApiModel):
    """Resolution of an article, model, or variant identifier."""

    identifier: str
    identifier_type: Literal["article", "model", "variant"]
    matches: list[ProductResolutionMatch] = Field(default_factory=list)
    finding: str | None = None


class AssertionResponse(ApiModel):
    """Immutable assertion evidence contained in a field revision."""

    assertion_id: str
    normalized_value: Any = None
    raw_value: Any = None
    observed_at: datetime | None = None
    recorded_at: datetime | None = None
    effective_from: datetime | None = None
    effective_to: datetime | None = None
    source_snapshot_id: str | None = None
    match_method: str | None = None
    confidence: float | None = None
    inferred: bool = False
    governance_status: str
    derivations: list[dict[str, Any]] = Field(default_factory=list)


class FieldRevisionResponse(ApiModel):
    """One immutable field revision and its source assertions."""

    revision_id: str
    revision_number: int
    governance_status: str
    created_at: datetime
    supersedes_revision_id: str | None = None
    assertions: list[AssertionResponse]


class FieldHistoryResponse(ApiModel):
    """Chronological revision history for one DPP field."""

    model_id: str
    field_id: str
    view: EvidenceView
    revisions: list[FieldRevisionResponse]
    unrevisioned_assertions: list[AssertionResponse] = Field(default_factory=list)


class RelatedProductResponse(ApiModel):
    """One deterministically related product and its shared dimensions."""

    model_id: str
    score: int | float | None = None
    shared_dimensions: list[str] = Field(default_factory=list)
    evidence: list[dict[str, Any]] = Field(default_factory=list)


class RelatedResponse(ApiModel):
    """Current related models with key coverage and retrieval completeness."""

    model_id: str
    dimensions: list[str] = Field(default_factory=list)
    related: list[RelatedProductResponse] = Field(default_factory=list)
    view: Literal["current"] = "current"
    total_models: int | None = None
    coverage: dict[str, dict[str, int]] = Field(default_factory=dict)
    complete: bool = True
    warnings: list[str] = Field(default_factory=list)


class ReadinessSummary(ApiModel):
    """Critical-checklist status and visible non-critical gaps."""

    is_ready: bool = False
    critical_present: int = 0
    critical_total: int = 0
    critical_gaps: int = 0
    non_critical_gaps: int = 0
    # Count of (size variant × variant-critical field) misses for this model.
    # Never affects model is_ready; surfaced as a separate portfolio signal.
    variant_critical_gaps: int = 0


class ReadinessFieldResponse(ApiModel):
    """One visible DPP field with governed and candidate evidence."""

    field_id: str | None = None
    name: str | None = None
    value: Any = None
    candidate_value: Any = None
    details: Any = None
    unit: str | None = None
    value_status: str | None = None
    governance_status: str | None = None
    critical: bool = False
    blocking: bool = False
    available_at_variants: list[dict[str, str | None]] = Field(default_factory=list)


class ProductIdentityResponse(ApiModel):
    """Human-readable product identity for the detail header."""

    name: Any = None
    brand: Any = None
    division: Any = None
    supplier: Any = None
    category: Any = None


class ReadinessSectionResponse(ApiModel):
    """Critical-checklist and visible-gap rollup for one DPP section."""

    section: str
    critical_present: int = 0
    critical_total: int = 0
    critical_gaps: int = 0
    non_critical_gaps: int = 0
    fields: list[ReadinessFieldResponse] = Field(default_factory=list)


class ReadinessResponse(ApiModel):
    """Full checklist breakdown for one product model or variant."""

    model_id: str
    variant_id: str | None = None
    view: ReadinessView
    config_version: int
    identity: ProductIdentityResponse = Field(default_factory=ProductIdentityResponse)
    overall: ReadinessSummary
    by_status: dict[str, int] = Field(default_factory=dict)
    sections: list[ReadinessSectionResponse] = Field(default_factory=list)


ComparisonStatus = Literal[
    "MATCH",
    "CONFLICT",
    "CURRENT_ONLY",
    "PRINTED_ONLY",
    "QUALITY_ONLY",
    "CANDIDATE",
    "REJECTED",
    "MISSING",
    "NOT_APPLICABLE",
]


class ReadinessComparisonFieldResponse(ApiModel):
    """One required field aligned across every evidence view."""

    field_id: str
    name: str | None = None
    unit: str | None = None
    evidence: dict[ComparisonView, ReadinessFieldResponse] = Field(
        default_factory=dict
    )
    comparison_status: ComparisonStatus
    # The field's configured authoritative source (SAP|LABEL|QUALITY), the source that
    # actually supplied a value once fallback is applied, and the matrix source
    # comment. Powers the authoritative-source badge on the product detail.
    authoritative_source: str | None = None
    resolved_source: str | None = None
    source_comment: str | None = None
    # The published value taken from the authoritative source (with fallback to
    # the other source when the primary is empty). Powers the "Authoritative"
    # column on the product detail field table.
    authoritative: ReadinessFieldResponse | None = None


class ReadinessComparisonSectionResponse(ApiModel):
    """One section with four readiness summaries and aligned fields."""

    section: str
    readiness: dict[ComparisonView, ReadinessSummary] = Field(default_factory=dict)
    fields: list[ReadinessComparisonFieldResponse] = Field(default_factory=list)


class ReadinessComparisonResponse(ApiModel):
    """Joined authoritative, S/4, label-supplier, and Differences checklist response."""

    model_id: str
    variant_id: str | None = None
    config_version: int
    identity: ProductIdentityResponse = Field(default_factory=ProductIdentityResponse)
    overall: dict[ComparisonView, ReadinessSummary] = Field(default_factory=dict)
    sections: list[ReadinessComparisonSectionResponse] = Field(default_factory=list)


class ProductSummaryResponse(ApiModel):
    """One product model row for the portfolio dashboard."""

    model_id: str
    version: str | None = None
    issued_at: datetime | None = None
    updated_at: datetime | None = None
    name: Any = None
    supplier: Any = None
    category: Any = None
    readiness: ReadinessSummary


class ProductListResponse(ApiModel):
    """One searched product page with its total matching-model count."""

    products: list[ProductSummaryResponse] = Field(default_factory=list)
    total: int = 0
    view: ReadinessView
    config_version: int
    built_at: datetime | None = None


class PortfolioSectionResponse(ApiModel):
    """Portfolio-wide checklist rollup for one DPP section."""

    section: str
    critical_present: int = 0
    critical_total: int = 0
    critical_gaps: int = 0
    non_critical_gaps: int = 0


class PortfolioReadinessResponse(ApiModel):
    """Portfolio checklist aggregates plus rendered product rows."""

    products_total: int = 0
    matched_total: int = 0
    products: list[ProductSummaryResponse] = Field(default_factory=list)
    ready_products: int = 0
    blocked_products: int = 0
    critical_gaps: int = 0
    non_critical_gaps: int = 0
    variant_critical_gaps: int = 0
    by_section: list[PortfolioSectionResponse] = Field(default_factory=list)
    view: ReadinessView
    config_version: int
    built_at: datetime | None = None


class FieldAuthorityEntry(ApiModel):
    """One field's authoritative-source policy row for the settings page."""

    field_id: str
    name: str | None = None
    source: str
    comment: str | None = None
    critical: bool = False
    criticality: str | None = None
    empty_not_applicable: bool = False
    authoritative_view: str | None = None


class FieldAuthorityListResponse(ApiModel):
    """Every field's authoritative-source policy plus the selectable sources."""

    fields: list[FieldAuthorityEntry] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


class FieldAuthorityEditRequest(BaseModel):
    """Reviewer edits to the authoritative source of one or more fields."""

    edits: dict[str, str] = Field(default_factory=dict, max_length=96)


class FieldCriticalityEditRequest(BaseModel):
    """Reviewer edits to the criticality level of one or more fields."""

    edits: dict[str, str] = Field(default_factory=dict, max_length=96)


class FieldNotApplicableEditRequest(BaseModel):
    """Reviewer edits to whether an empty field value is "not applicable".

    ``True`` reports an empty value as ``NOT_APPLICABLE`` (not a gap);
    ``False`` restores the default ``MISSING`` gap behaviour.
    """

    edits: dict[str, bool] = Field(default_factory=dict, max_length=96)


class FieldAuthorityUpdateResponse(ApiModel):
    """Count of fields whose authoritative source was written."""

    updated: int = 0


class UsageSummaryResponse(ApiModel):
    """Summed token totals and call stats over a usage filter."""

    event_count: int = 0
    avg_latency_ms: int | None = None
    input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    input_total_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    total_tokens: int = 0


class UsageGroupResponse(ApiModel):
    """Token totals for one operation or one product/model combination."""

    group: str | None = None
    model: str | None = None
    event_count: int = 0
    input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    total_tokens: int = 0
    input_total_tokens: int = 0
    output_tokens: int = 0


class UsageGroupListResponse(ApiModel):
    """A list of usage groups for a group-by dimension."""

    dimension: str
    groups: list[UsageGroupResponse] = Field(default_factory=list)


class UsageTimeseriesPoint(ApiModel):
    """Token totals for one model on one day in the usage trend."""

    day: str
    model: str | None = None
    event_count: int = 0
    input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    total_tokens: int = 0
    input_total_tokens: int = 0
    output_tokens: int = 0


class UsageTimeseriesResponse(ApiModel):
    """Daily token totals for the usage trend chart."""

    bucket: str = "day"
    points: list[UsageTimeseriesPoint] = Field(default_factory=list)


class DppExportResponse(ApiModel):
    """Full DPP export document, section-grouped.

    The ``sections`` map is dynamic (section label -> {normalized_name -> value},
    or -> {normalized_name -> governed record} when ``envelope`` is set), so this
    model only pins the stable header fields and relies on ``extra="allow"`` for
    the rest.
    """

    model_id: str
    variant_id: str | None = None
    dpp_uuid: str | None = None
    version: str | None = None
    issued_at: datetime | None = None
    sections: dict[str, dict[str, Any]] = Field(default_factory=dict)


class QualityCoverageResponse(ApiModel):
    """Distinct observation count for one kind and test-family combination."""

    kind: str | None = None
    family: str | None = None
    count: int = 0


class QualityReportOverviewResponse(ApiModel):
    """One active report's metadata, verdicts, samples, and coverage counts."""

    report_number: str
    report_date: str | None = None
    order_date: str | None = None
    testing_start_date: str | None = None
    testing_end_date: str | None = None
    aim_of_test: str | None = None
    verdicts: dict[str, Any] = Field(default_factory=dict)
    laboratory: dict[str, Any] = Field(default_factory=dict)
    samples: list[dict[str, Any]] = Field(default_factory=list)
    observation_total: int = 0
    coverage: list[QualityCoverageResponse] = Field(default_factory=list)


class QualityReportsResponse(ApiModel):
    """Active quality-report overviews linked to one product model."""

    model_id: str
    quality_reports: list[QualityReportOverviewResponse] = Field(default_factory=list)


class QualityObservationResponse(ApiModel):
    """One report-grain quality observation with optional method/component data."""

    observation_id: str | None = None
    kind: str | None = None
    family: str | None = None
    test_type: str | None = None
    substance: str | None = None
    adjacent_fibre: str | None = None
    attribute: str | None = None
    direction: str | None = None
    interval: str | None = None
    fibre_name: str | None = None
    raw_value: str | None = None
    qualifier: str | None = None
    reporting_limit: str | None = None
    unit: str | None = None
    verdict: str | None = None
    component_ref: str | None = None
    component_code: str | None = None
    component_description: str | None = None
    method_text: str | None = None
    method_standard_code: str | None = None


class QualityObservationPageResponse(ApiModel):
    """Deterministic observation page with independent total and completeness."""

    report_number: str
    filters: dict[str, str] = Field(default_factory=dict)
    observations: list[QualityObservationResponse] = Field(default_factory=list)
    total: int
    offset: int
    limit: int
    has_more: bool


class SubjectReference(BaseModel):
    """Typed product subject used to constrain a natural-language question."""

    type: Literal["model", "variant"]
    id: NonEmptyText
