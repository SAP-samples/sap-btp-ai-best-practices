"""Build transport-neutral DPP import payloads from approved source records."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterable

from app.kg.adapters import ExportBundleAdapter, RecordEnvelope
from app.kg.domain import (
    FieldAssertion,
    FindingSeverity,
    ImportPayload,
    SourceRecord,
    SourceSnapshot,
    ValidationFinding,
    utc_now,
)

from app.kg.mapping.contract_checks import contract_enum_findings
from app.kg.mapping.certificates import map_certificate_records
from app.kg.mapping.common import (
    MAPPING_VERSION,
    _MappedRecord,
    _as_utc,
    _contract_from_record,
    _digest,
    _is_deleted,
    _logical_source,
    _normalize_payload,
    _relative_locator,
    _source_precedence,
    _stable_id,
    _text,
    _validate_composition_totals,
)
from app.kg.mapping.composition import _map_s4_composition_joins
from app.kg.mapping.footprint import map_footprint_records
from app.kg.mapping.joins import _map_s4_joins, _map_zdpp_category_joins
from app.kg.mapping.s4 import map_s4_direct_records
from app.kg.mapping.label_supplier import map_label_supplier_records

def map_record_envelopes(
    import_id: str,
    envelopes: Iterable[RecordEnvelope],
    *,
    recorded_at: datetime | None = None,
) -> ImportPayload:
    """Map transport-neutral source records into an import payload.

    Args:
        import_id: Durable import job identifier.
        envelopes: Contract and product records from approved transports.
        recorded_at: Optional deterministic ingestion timestamp for tests.

    Returns:
        Fully normalized contracts, source events, rows, assertions, and
        validation findings ready for HANA staging.
    """

    source_records = list(envelopes)
    if not source_records:
        raise ValueError("The approved source bundle is empty")
    recorded = _as_utc(recorded_at or utc_now())
    assert recorded is not None

    contract_envelopes = [
        item for item in source_records if _logical_source(item) == "DPP_DATA_MODEL"
    ]
    contract_hashes = {item.source.content_hash for item in contract_envelopes}
    if len(contract_hashes) != 1:
        raise ValueError("Exactly one DPP_Data_Model contract revision is required")
    contract_hash = next(iter(contract_hashes))
    field_contracts = [
        _contract_from_record(item, contract_hash) for item in contract_envelopes
    ]
    expected_ids = [f"F{number:03d}" for number in range(1, 97)]
    if [item.field_id for item in field_contracts] != expected_ids:
        raise ValueError("Field contract must contain exactly F001-F096 in order")
    contracts = {item.field_id: item for item in field_contracts}

    descriptors: dict[tuple[str, str, str], SourceSnapshot] = {}
    for envelope in source_records:
        locator = _relative_locator(envelope.source)
        key = (
            locator,
            envelope.source.content_hash,
            envelope.source.schema_fingerprint,
        )
        logical_source = _logical_source(envelope)
        if key not in descriptors:
            descriptors[key] = SourceSnapshot(
                snapshot_id=_stable_id("snapshot", import_id, *key),
                import_id=import_id,
                adapter=envelope.source.source_type,
                source_kind=logical_source,
                locator=locator,
                content_hash=envelope.source.content_hash,
                schema_fingerprint=envelope.source.schema_fingerprint,
                observed_at=_as_utc(envelope.source.observed_at),
                metadata={
                    **{str(k): str(v) for k, v in envelope.source.metadata.items()},
                    "source_precedence": _source_precedence(logical_source),
                    "mapping_version": MAPPING_VERSION,
                },
            )

    ekpo_keys = {
        (
            _text(item.values.get("Purchasing Document")),
            _text(item.values.get("Item#1")),
        )
        for item in source_records
        if _logical_source(item) == "EKPO"
        and not _is_deleted(item.values.get("Deletion Indicator"))
    }
    mapped_records: list[_MappedRecord] = []
    findings: list[ValidationFinding] = []
    # Unknown governance-column values in the workbook (finding #35).
    findings.extend(contract_enum_findings(import_id, field_contracts))
    for envelope in source_records:
        locator = _relative_locator(envelope.source)
        snapshot = descriptors[
            (
                locator,
                envelope.source.content_hash,
                envelope.source.schema_fingerprint,
            )
        ]
        logical_source = _logical_source(envelope)
        record_id = _stable_id(
            "record",
            snapshot.snapshot_id,
            envelope.record_locator,
            envelope.natural_key,
        )
        status = "VALID"
        if logical_source == "LABEL_SUPPLIER":
            label_key = (
                _text(envelope.values.get("Order Number")),
                _text(envelope.values.get("Position")),
            )
            if label_key not in ekpo_keys:
                status = "UNMATCHED"
                findings.append(
                    ValidationFinding.create(
                        import_id,
                        FindingSeverity.WARNING,
                        "UNMATCHED_LABEL_SUPPLIER_PO_ITEM",
                        f"Label-supplier row {label_key!r} has no non-deleted EKPO match.",
                        snapshot_id=snapshot.snapshot_id,
                        record_id=record_id,
                    )
                )
        record = SourceRecord(
            record_id=record_id,
            snapshot_id=snapshot.snapshot_id,
            locator=envelope.record_locator,
            natural_key=(
                json.dumps(
                    list(envelope.natural_key),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                if envelope.natural_key
                else None
            ),
            raw_payload=dict(envelope.values),
            normalized_payload=_normalize_payload(envelope.values),
            status=status,
        )
        mapped_records.append(
            _MappedRecord(
                envelope=envelope,
                logical_source=logical_source,
                snapshot=snapshot,
                record=record,
            )
        )

    # ponytail: the POC materializes one import in memory; switch to staged
    # record batches only when source volume exceeds the single-instance budget.
    assertions = map_label_supplier_records(
        import_id, mapped_records, contracts, recorded, findings
    )
    assertions.extend(
        map_s4_direct_records(
            import_id, mapped_records, contracts, recorded, findings
        )
    )
    assertions.extend(
        map_footprint_records(
            import_id, mapped_records, contracts, recorded, findings
        )
    )
    assertions.extend(
        map_certificate_records(
            import_id, mapped_records, contracts, recorded, findings
        )
    )
    assertions.extend(
        _map_zdpp_category_joins(
            import_id,
            mapped_records,
            contracts,
            recorded,
            findings,
        )
    )
    assertions.extend(
        _map_s4_composition_joins(
            import_id,
            mapped_records,
            contracts,
            recorded,
            findings,
            assertions,
        )
    )
    assertions.extend(
        _map_s4_joins(import_id, mapped_records, contracts, recorded, findings)
    )
    unique_assertions: dict[str, FieldAssertion] = {}
    for assertion in assertions:
        existing = unique_assertions.setdefault(assertion.assertion_id, assertion)
        if existing != assertion:
            raise ValueError(
                "Deterministic assertion ID collision for "
                f"{assertion.assertion_id}: "
                f"{existing.field_id}/{existing.subject_id}/{existing.view.value} "
                f"conflicts with {assertion.field_id}/{assertion.subject_id}/"
                f"{assertion.view.value}"
            )
    assertions = list(unique_assertions.values())
    _validate_composition_totals(import_id, mapped_records, findings)
    dataset_hash = _digest(
        [
            {
                "locator": item.locator,
                "content_hash": item.content_hash,
                "schema_fingerprint": item.schema_fingerprint,
            }
            for item in sorted(descriptors.values(), key=lambda value: value.locator)
        ]
    )
    return ImportPayload(
        import_id=import_id,
        contract_hash=contract_hash,
        dataset_hash=dataset_hash,
        field_contracts=field_contracts,
        snapshots=sorted(descriptors.values(), key=lambda value: value.locator),
        records=[item.record for item in mapped_records],
        assertions=assertions,
        findings=findings,
    )


def build_import_payload(
    import_id: str,
    source_root: Path,
    *,
    recorded_at: datetime | None = None,
) -> ImportPayload:
    """Read one explicit approved source root and build an import payload.

    Args:
        import_id: Durable import job identifier.
        source_root: Explicitly selected or staged export-bundle directory.
        recorded_at: Optional deterministic ingestion timestamp for tests.

    Returns:
        Import payload ready for validation and HANA staging.
    """

    adapter = ExportBundleAdapter(source_root)
    return map_record_envelopes(
        import_id,
        adapter.iter_records(),
        recorded_at=recorded_at,
    )
