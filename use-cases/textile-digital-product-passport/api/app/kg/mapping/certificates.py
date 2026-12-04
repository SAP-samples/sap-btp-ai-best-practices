"""Map certification source records into governed DPP assertions."""

from __future__ import annotations

from datetime import datetime
from typing import Mapping

from app.kg.domain import (
    FieldAssertion,
    FieldContract,
    GovernanceStatus,
    ValidationFinding,
    ViewKind,
)
from app.kg.field_values import field_value

from app.kg.mapping.common import (
    _MappedRecord,
    _add_finding_once,
    _assertions_for_fact,
    _known_model_ids,
    _model_id,
    _number,
    _text,
)


def map_certificate_records(
    import_id: str,
    records: list[_MappedRecord],
    contracts: Mapping[str, FieldContract],
    recorded_at: datetime,
    findings: list[ValidationFinding],
) -> list[FieldAssertion]:
    """Map material certificates and sustainability-label evidence."""

    assertions: list[FieldAssertion] = []
    known_models = _known_model_ids(records)
    emitted_findings: set[tuple[str, str]] = set()
    certificate_validity_groups: dict[tuple[str, str], list[_MappedRecord]] = {}
    for item in records:
        if item.logical_source != "CLN_MM_CERT_MAT":
            continue
        key = (
            _model_id(item.envelope.values.get("MATERIAL")),
            _text(item.envelope.values.get("CERT_TYPE")),
        )
        if key[0] is not None and key[1] is not None:
            certificate_validity_groups.setdefault((key[0], key[1]), []).append(item)
    certificate_validity = {
        key: items[0]
        for key, items in certificate_validity_groups.items()
        if len(items) == 1
    }

    for mapped in records:
        values = mapped.envelope.values
        source = mapped.logical_source
        if source == "ZDPP_LABEL_CMAT":
            subject = _model_id(values.get("Material"))
            scheme = _text(values.get("Cert. Type"))
            sequence = _number(values.get("Sequence number"))
            if subject not in known_models:
                _add_finding_once(
                    findings,
                    emitted_findings,
                    import_id=import_id,
                    code="CERTIFICATE_RESULT_UNMATCHED_MODEL",
                    message=(
                        "ZDPP_LABEL_CMAT rows without an imported model match are "
                        "retained as raw certificate evidence; no pseudo-products were created."
                    ),
                    snapshot_id=mapped.snapshot.snapshot_id,
                )
                continue
            validity = certificate_validity.get((subject, scheme))
            validity_values = validity.envelope.values if validity else {}
            certificate = {
                "scheme": scheme,
                "sequence": sequence,
                "name": _text(values.get("Zertificate Name")),
                "text": _text(values.get("Zertificate Text")),
            }
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=mapped,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id="F061",
                    base_view=ViewKind.CURRENT,
                    value=field_value(None, certificate),
                    raw_value={
                        **certificate,
                        "validity_source_record_id": (
                            validity.record.record_id if validity else None
                        ),
                    },
                    effective_from=(
                        validity_values.get("VALID_FROM")
                        if isinstance(validity_values.get("VALID_FROM"), datetime)
                        else None
                    ),
                    effective_to=(
                        validity_values.get("VALID_TO")
                        if isinstance(validity_values.get("VALID_TO"), datetime)
                        else None
                    ),
                    governance=GovernanceStatus.CANDIDATE,
                    match_method=(
                        "direct_certificate_with_unique_cln_validity"
                        if validity
                        else "direct_certificate"
                    ),
                )
            )
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=mapped,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id="F088",
                    base_view=ViewKind.CURRENT,
                    value=field_value(
                        certificate["name"] or scheme,
                        {
                            "label": certificate["name"],
                            "scheme": scheme,
                            "sequence": sequence,
                        },
                    ),
                    raw_value=certificate,
                    governance=GovernanceStatus.CANDIDATE,
                    match_method="candidate_sustainability_label",
                )
            )
            continue

        if source == "CLN_MM_CERT_MAT":
            subject = _model_id(values.get("MATERIAL"))
            certificate = _text(values.get("CERT_TYPE"))
            excluded = certificate == "BCI"
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=mapped,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id="F061",
                    base_view=ViewKind.CURRENT,
                    value=(
                        field_value(None, {"scheme": certificate})
                        if certificate
                        else None
                    ),
                    raw_value=certificate,
                    effective_from=(
                        values.get("VALID_FROM")
                        if isinstance(values.get("VALID_FROM"), datetime)
                        else None
                    ),
                    effective_to=(
                        values.get("VALID_TO")
                        if isinstance(values.get("VALID_TO"), datetime)
                        else None
                    ),
                    governance=(
                        GovernanceStatus.REJECTED
                        if excluded
                        else GovernanceStatus.CANDIDATE
                    ),
                    match_method=(
                        "rejected:client_label_exclusion"
                        if excluded
                        else "candidate_pending_client_rules"
                    ),
                )
            )
            if certificate:
                _add_finding_once(
                    findings,
                    emitted_findings,
                    import_id=import_id,
                    code=(
                        "CERTIFICATION_EXCLUDED_FROM_DPP"
                        if excluded
                        else "CERTIFICATION_RULE_UNRESOLVED"
                    ),
                    message=(
                        "BCI is retained as rejected evidence under the client's label/DPP exclusion rule."
                        if excluded
                        else "Material certificates remain candidates until the client's inclusion/exclusion rules are supplied."
                    ),
                    snapshot_id=mapped.snapshot.snapshot_id,
                )
    return assertions
