"""Domain records shared by ingestion, HANA persistence, RDF, and APIs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import uuid4


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""

    return datetime.now(timezone.utc)


class ImportStatus(StrEnum):
    """Allowed durable states for one full knowledge-graph import."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    NO_CHANGE = "NO_CHANGE"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


class GovernanceStatus(StrEnum):
    """Governance decision attached to assertions and field revisions."""

    CANDIDATE = "CANDIDATE"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class ViewKind(StrEnum):
    """Supported evidence-selection views."""

    PRINTED_LABEL = "printed_label"
    CURRENT = "current"
    DIFFERENCES = "differences"


class FindingSeverity(StrEnum):
    """Severity assigned to deterministic import validation findings."""

    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass(frozen=True)
class FieldContract:
    """One field definition from one immutable workbook contract revision.

    Attributes:
        field_id: Stable workbook identifier such as ``F023``.
        contract_hash: SHA-256 of the normalized DPP_Data_Model sheet.
        name: Reader-facing field name.
        definition: Workbook definition.
        field_type: Workbook datatype.
        cardinality: Workbook cardinality.
        granularity: Workbook granularity.
        unit: Unit of measure when defined.
        obligation: Regulatory obligation marker.
        poc_disposition: POC inclusion decision.
        access_rights: Workbook access classification.
        source_system: Workbook source-system description.
        source_field: Workbook table/field mapping.
        calculation: Workbook transformation rule.
        raw_contract: Complete normalized workbook row.
    """

    field_id: str
    contract_hash: str
    name: str
    definition: str | None
    field_type: str | None
    cardinality: str | None
    granularity: str | None
    unit: str | None
    obligation: str | None
    poc_disposition: str
    access_rights: str | None
    source_system: str | None
    source_field: str | None
    calculation: str | None
    raw_contract: dict[str, Any]


@dataclass(frozen=True)
class SourceSnapshot:
    """One observed export-file event registered for an import.

    Attributes:
        snapshot_id: Application-generated immutable identifier.
        import_id: Owning import job.
        adapter: Adapter version/name that decoded the source.
        source_kind: Logical table, CDS view, workbook, or label-supplier source.
        locator: Server-controlled source locator relative to source root.
        content_hash: SHA-256 of the source bytes.
        schema_fingerprint: Stable hash of source column layout.
        observed_at: Timestamp encoded by/exported with the source.
        metadata: Transport and extraction context.
    """

    snapshot_id: str
    import_id: str
    adapter: str
    source_kind: str
    locator: str
    content_hash: str
    schema_fingerprint: str
    observed_at: datetime | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceRecord:
    """Raw and normalized representation of one source row."""

    record_id: str
    snapshot_id: str
    locator: str
    natural_key: str | None
    raw_payload: dict[str, Any]
    normalized_payload: dict[str, Any]
    status: str = "VALID"


@dataclass(frozen=True)
class FieldAssertion:
    """Immutable, provenance-bearing observation of one DPP field value."""

    assertion_id: str
    import_id: str
    subject_id: str
    field_id: str
    view: ViewKind
    normalized_value: Any
    raw_value: Any
    value_hash: str
    source_snapshot_id: str | None
    source_record_id: str | None
    observed_at: datetime | None
    recorded_at: datetime
    unit: str | None = None
    granularity: str | None = None
    effective_from: datetime | None = None
    effective_to: datetime | None = None
    rule_version: str = "v1"
    match_method: str = "direct"
    confidence: float = 1.0
    inferred: bool = False
    governance: GovernanceStatus = GovernanceStatus.APPROVED
    derivation_inputs: tuple[str, ...] = ()


@dataclass(frozen=True)
class FieldRevision:
    """Immutable selected value set for one subject, field, and evidence view."""

    revision_id: str
    subject_id: str
    field_id: str
    view: ViewKind
    revision_number: int
    value_set_hash: str
    governance: GovernanceStatus
    assertion_ids: tuple[str, ...]
    created_at: datetime
    supersedes_revision_id: str | None = None


@dataclass(frozen=True)
class ValidationFinding:
    """Deterministic validation result retained for governance and diagnostics."""

    finding_id: str
    import_id: str
    severity: FindingSeverity
    code: str
    message: str
    snapshot_id: str | None = None
    record_id: str | None = None

    @classmethod
    def create(
        cls,
        import_id: str,
        severity: FindingSeverity,
        code: str,
        message: str,
        *,
        snapshot_id: str | None = None,
        record_id: str | None = None,
    ) -> "ValidationFinding":
        """Create a finding with an application-generated UUID.

        Args:
            import_id: Owning import job.
            severity: Finding severity.
            code: Stable machine-readable finding code.
            message: Reader-facing diagnostic.
            snapshot_id: Optional affected source snapshot.
            record_id: Optional affected source row.

        Returns:
            New validation finding.
        """

        return cls(
            finding_id=str(uuid4()),
            import_id=import_id,
            severity=severity,
            code=code,
            message=message,
            snapshot_id=snapshot_id,
            record_id=record_id,
        )


@dataclass
class ImportPayload:
    """Fully decoded and mapped content staged by one import job."""

    import_id: str
    contract_hash: str
    dataset_hash: str
    field_contracts: list[FieldContract] = field(default_factory=list)
    snapshots: list[SourceSnapshot] = field(default_factory=list)
    records: list[SourceRecord] = field(default_factory=list)
    assertions: list[FieldAssertion] = field(default_factory=list)
    revisions: list[FieldRevision] = field(default_factory=list)
    findings: list[ValidationFinding] = field(default_factory=list)


def new_id() -> str:
    """Return a portable application-generated UUID string."""

    return str(uuid4())
