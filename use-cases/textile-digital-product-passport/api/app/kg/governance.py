"""Pure temporal governance and DPP publication helpers."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

from app.kg.domain import (
    FieldAssertion,
    FieldContract,
    GovernanceStatus,
    ViewKind,
    new_id,
)
from app.kg.client_profile import load_client_profile
from app.kg.field_values import split_field_value

RevisionKey = tuple[str, str, str]


def publication_model_facts() -> tuple[tuple[str, str], ...]:
    """Constant facts published on every product model and evidence view.

    Returns:
        ``(field_id, value)`` pairs: F006 granularity and the F019 economic operator
        taken from the client profile (``app.kg.client_profile``).
    """

    return (
        ("F006", "Model"),
        ("F019", load_client_profile().economic_operator),
    )



@dataclass
class Publication:
    """Hold one not-yet-persisted immutable DPP version."""

    version_id: str
    dpp_uuid: str
    model_id: str
    version: str
    contract_hash: str
    projection_hash: str
    issued_at: datetime
    updated_at: datetime
    revisions: list[tuple[str, str, str, str]]


def digest(value: Any) -> str:
    """Return a deterministic SHA-256 digest for JSON-compatible data."""

    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def timestamp(value: datetime | None) -> float:
    """Return a comparable UTC timestamp with a deterministic minimum."""

    if value is None:
        return float("-inf")
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.timestamp()


def patch_version(version: str) -> str:
    """Increment a semantic-version patch component.

    Args:
        version: Existing ``major.minor.patch`` value.

    Returns:
        Version with its patch component incremented.
    """

    parts = version.split(".")
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        raise ValueError(f"Stored DPP version is not semantic: {version!r}")
    return f"{parts[0]}.{parts[1]}.{int(parts[2]) + 1}"


def source_family(
    assertion: FieldAssertion,
    snapshots: Mapping[str, Any],
) -> str:
    """Return the precedence family for one assertion."""

    if assertion.source_snapshot_id is None:
        return "generated"
    snapshot = snapshots[assertion.source_snapshot_id]
    return "label_supplier" if snapshot.source_kind == "LABEL_SUPPLIER" else "s4"


def is_many(contract: FieldContract, field_id: str) -> bool:
    """Return whether projection selection keeps multiple distinct values."""

    cardinality = (contract.cardinality or "").lower()
    return "n" in cardinality


def select_assertions(
    assertions: Sequence[FieldAssertion],
    contract: FieldContract,
    snapshots: Mapping[str, Any],
) -> list[FieldAssertion]:
    """Select canonical values while retaining same-value provenance.

    Selection uses governance, source family, optional validity, observation
    time, and value agreement. Ambiguous same-time scalar values remain
    unselected instead of choosing an arbitrary assertion. The ``differences``
    view keeps one current value set per transport family.
    """

    approved = [
        item
        for item in assertions
        if item.governance is GovernanceStatus.APPROVED
        and (item.effective_from is None or item.effective_from <= item.recorded_at)
        and (item.effective_to is None or item.effective_to > item.recorded_at)
    ]
    if not approved:
        return []

    by_family: dict[str, list[FieldAssertion]] = defaultdict(list)
    for assertion in approved:
        by_family[source_family(assertion, snapshots)].append(assertion)

    view = assertions[0].view
    precedence = {
        ViewKind.PRINTED_LABEL: {"generated": 3, "label_supplier": 2, "s4": 1},
        ViewKind.CURRENT: {"generated": 3, "s4": 2, "label_supplier": 1},
    }
    families = (
        sorted(by_family)
        if view is ViewKind.DIFFERENCES
        else [
            max(
                by_family,
                key=lambda family: (precedence[view][family], family),
            )
        ]
    )
    selected_hashes: set[str] = set()
    many = is_many(contract, assertions[0].field_id)
    for family in families:
        family_assertions = by_family[family]
        latest_time = max(
            (
                timestamp(item.observed_at)
                if item.observed_at is not None
                else timestamp(item.recorded_at)
            )
            for item in family_assertions
        )
        latest = [
            item
            for item in family_assertions
            if (
                timestamp(item.observed_at)
                if item.observed_at is not None
                else timestamp(item.recorded_at)
            )
            == latest_time
        ]
        if many or _is_transport_split_pcf(latest):
            selected_hashes.update(item.value_hash for item in latest)
        else:
            latest_hashes = {item.value_hash for item in latest}
            if len(latest_hashes) == 1:
                selected_hashes.update(latest_hashes)

    return sorted(
        (item for item in approved if item.value_hash in selected_hashes),
        key=lambda item: (
            item.value_hash,
            timestamp(item.observed_at),
            item.assertion_id,
        ),
    )


def _is_transport_split_pcf(assertions: Sequence[FieldAssertion]) -> bool:
    """Return whether same-snapshot PCF rows differ by value and transport.

    F038 is contract-scalar but its approved source evidence is purchase-order
    grain. When otherwise conflicting rows report different transport modes,
    preserving every PO record is more truthful than suppressing them all.

    Args:
        assertions: Latest approved assertions from one source family.

    Returns:
        ``True`` only for F038 rows with distinct public PCF values and at
        least two nonblank transport modes.
    """

    if not assertions or assertions[0].field_id != "F038":
        return False
    public_values: set[str] = set()
    transport_modes: set[str] = set()
    for assertion in assertions:
        value, details = split_field_value(
            assertion.field_id, assertion.normalized_value
        )
        if value is not None:
            public_values.add(digest(value))
        if isinstance(details, Mapping) and details.get("transport_mode"):
            transport_modes.add(str(details["transport_mode"]).casefold())
    return len(public_values) > 1 and len(transport_modes) > 1


def model_ids(assertions: Iterable[FieldAssertion]) -> list[str]:
    """Return product models explicitly established by approved F010 facts."""

    return sorted(
        {
            item.subject_id
            for item in assertions
            if item.field_id == "F010"
            and item.governance is GovernanceStatus.APPROVED
        }
    )


# Product identifier shapes: 13-character models, 16-character variants whose
# first 13 characters are the model id (digits, occasionally with a letter).
MODEL_ID_LENGTH = 13
VARIANT_ID_LENGTH = 16


def belongs_to_model(subject_id: str, model_id: str) -> bool:
    """Return whether a model or variant subject belongs to a product model.

    The subject is the model itself, or a 16-character variant of a
    13-character model (the variant's first 13 characters). A prefix of any
    other length is not a membership, so ids such as a 14-digit code are never
    merged into a model (finding #46).

    Args:
        subject_id: Model or variant identifier of a fact.
        model_id: Product model identifier.

    Returns:
        True for the model itself or one of its variants.
    """

    if subject_id == model_id:
        return True
    return (
        len(model_id) == MODEL_ID_LENGTH
        and len(subject_id) == VARIANT_ID_LENGTH
        and model_id.isalnum()
        and subject_id.isalnum()
        and subject_id.startswith(model_id)
    )


def publication_assertions(
    import_id: str,
    publication: Publication,
    contracts: Mapping[str, FieldContract],
    *,
    recorded_at: datetime,
) -> list[FieldAssertion]:
    """Create governed assertions for service-generated DPP metadata."""

    values = {
        "F001": publication.dpp_uuid,
        "F002": publication.version,
        "F003": publication.issued_at.isoformat(),
        "F004": publication.updated_at.isoformat(),
    }
    assertions = [
        FieldAssertion(
            assertion_id=new_id(),
            import_id=import_id,
            subject_id=publication.model_id,
            field_id=field_id,
            view=ViewKind.CURRENT,
            normalized_value=value,
            raw_value=value,
            value_hash=digest(value),
            source_snapshot_id=None,
            source_record_id=None,
            observed_at=publication.updated_at,
            recorded_at=recorded_at,
            unit=contracts[field_id].unit,
            granularity=contracts[field_id].granularity,
            rule_version="dpp-publication-v1",
            match_method="generated",
            confidence=1.0,
            inferred=False,
            governance=GovernanceStatus.APPROVED,
        )
        for field_id, value in values.items()
    ]
    for field_id, value in publication_model_facts():
        for view in ViewKind:
            assertions.append(
                FieldAssertion(
                    assertion_id=new_id(),
                    import_id=import_id,
                    subject_id=publication.model_id,
                    field_id=field_id,
                    view=view,
                    normalized_value=value,
                    raw_value=value,
                    value_hash=digest(value),
                    source_snapshot_id=None,
                    source_record_id=None,
                    observed_at=publication.updated_at,
                    recorded_at=recorded_at,
                    unit=contracts[field_id].unit,
                    granularity=contracts[field_id].granularity,
                    rule_version="dpp-publication-v3",
                    match_method=(
                        "generated_from_publication_subject"
                        if field_id == "F006"
                        else "generated_from_client_profile"
                    ),
                    confidence=1.0,
                    inferred=False,
                    governance=GovernanceStatus.APPROVED,
                )
            )
    return assertions


def publication_pins(
    model_id: str,
    revision_ids: Mapping[RevisionKey, str],
) -> list[tuple[str, str, str, str]]:
    """Return every model, component, and variant revision pinned by one DPP."""

    return sorted(
        (subject_id, field_id, view, revision_id)
        for (subject_id, field_id, view), revision_id in revision_ids.items()
        if belongs_to_model(subject_id, model_id)
    )
