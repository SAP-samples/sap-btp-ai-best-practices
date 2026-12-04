"""Map label-supplier records into DPP assertions."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any, Mapping

from app.kg.domain import (
    FieldAssertion,
    FieldContract,
    FindingSeverity,
    GovernanceStatus,
    ValidationFinding,
    ViewKind,
)
from app.kg.field_values import field_value

from app.kg.mapping.common import (
    CARE_COLUMNS,
    MAPPING_VERSION,
    _MappedRecord,
    _add_finding_once,
    _assertions_for_fact,
    _brand_identity,
    _care_indexes,
    _certificate_material_claims,
    _decoded_care,
    _fact_views,
    _fibre_description_index,
    _fibre_origin_evidence,
    _fibre_qualifier,
    _is_deleted,
    _model_id,
    _number,
    _public_fibre_name,
    _text,
    _label_supplier_composition,
    _wash_temperature,
)


def map_label_supplier_records(
    import_id: str,
    records: list[_MappedRecord],
    contracts: Mapping[str, FieldContract],
    recorded_at: datetime,
    findings: list[ValidationFinding],
) -> list[FieldAssertion]:
    """Map direct label-supplier observations into immutable assertions."""

    assertions: list[FieldAssertion] = []
    internal_to_standard, english_labels = _care_indexes(records)
    fibre_descriptions = _fibre_description_index(records)
    certificate_fibre_descriptions = {
        code: value
        for code, value in fibre_descriptions.items()
        if value[1].logical_source == "WRF_FIBER_CODEST"
    }
    emitted_findings: set[tuple[str, str]] = set()
    lfa1_by_supplier = {
        _text(item.envelope.values.get("Supplier")): item
        for item in records
        if item.logical_source == "LFA1"
        and _text(item.envelope.values.get("Supplier"))
    }
    variant_by_ean = {
        _text(item.envelope.values.get("EAN/UPC")): _text(
            item.envelope.values.get("Material#1")
        )
        for item in records
        if item.logical_source == "EKPO"
        and not _is_deleted(item.envelope.values.get("Deletion Indicator"))
        and _text(item.envelope.values.get("EAN/UPC"))
        and _text(item.envelope.values.get("Material#1"))
    }

    for mapped in records:
        if mapped.logical_source != "LABEL_SUPPLIER":
            continue
        values = mapped.envelope.values
        source = mapped.logical_source
        subject = _model_id(values.get("Product number"))
        barcode = _text(values.get("Barcode EAN"))
        variant_subject = variant_by_ean.get(barcode)
        model_facts = (
            ("F010", values.get("Product number")),
            ("F011", values.get("Batch number")),
            ("F014", values.get("Material description")),
            ("F015", values.get("Product group")),
            ("F053", values.get("Country of origin")),
            ("F055", values.get("Factory (Name)")),
            ("F057", values.get("Country of origin")),
            ("F095", values.get("Order Number")),
        )
        for field_id, value in model_facts:
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=mapped,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id=field_id,
                    base_view=ViewKind.PRINTED_LABEL,
                    value=value,
                    raw_value=value,
                )
            )
        supplier_code = _text(values.get("Supplier"))
        supplier_assertions: list[FieldAssertion] = []
        if _text(values.get("Factory (Name)")) is None:
            supplier_name = _text(values.get("Supplier Name"))
            social_standard = _text(values.get("Social Compliance Standard"))
            supplier_is_factory = supplier_name is not None and social_standard is not None
            supplier_assertions = _assertions_for_fact(
                import_id=import_id,
                mapped=mapped,
                contracts=contracts,
                recorded_at=recorded_at,
                subject_id=subject,
                field_id="F055",
                base_view=ViewKind.PRINTED_LABEL,
                value=supplier_name,
                raw_value={
                    "supplier": supplier_code,
                    "supplier_name": supplier_name,
                    "social_compliance_standard": social_standard,
                },
                match_method=(
                    "confirmed:LabelSupplier.SupplierName:social-compliance-factory"
                    if supplier_is_factory
                    else "candidate:LabelSupplier.SupplierName:trader-unknown"
                ),
                confidence=1.0 if supplier_is_factory else 0.6,
                inferred=True,
                governance=(
                    GovernanceStatus.APPROVED
                    if supplier_is_factory
                    else GovernanceStatus.CANDIDATE
                ),
            )
            assertions.extend(supplier_assertions)
            if supplier_name is not None and not supplier_is_factory:
                _add_finding_once(
                    findings,
                    emitted_findings,
                    import_id=import_id,
                    code="SUPPLIER_IS_NOT_CONFIRMED_FACTORY",
                    message=(
                        "The label file's supplier name is retained as an F055 candidate "
                        "because both factory and factory-specific social-compliance "
                        "evidence are blank."
                    ),
                    snapshot_id=mapped.snapshot.snapshot_id,
                )
        supplier_master = lfa1_by_supplier.get(supplier_code)
        if _text(values.get("Country of origin")) is None and supplier_master is not None:
            country = supplier_master.envelope.values.get(
                "Country/Region Key#1"
            )
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=supplier_master,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id="F057",
                    base_view=ViewKind.PRINTED_LABEL,
                    value=country,
                    raw_value=country,
                    rule_version=f"{MAPPING_VERSION}:supplier-country-v1",
                    match_method="candidate:LabelSupplier.Supplier>LFA1:fallback",
                    confidence=0.5,
                    inferred=True,
                    governance=GovernanceStatus.CANDIDATE,
                    derivation_by_view={
                        item.view: item.assertion_id
                        for item in supplier_assertions
                    },
                )
            )
        item_subject = variant_subject or subject
        for field_id, value in (
            ("F007", barcode),
            ("F009", barcode),
            ("F071", values.get("Size")),
        ):
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=mapped,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=item_subject,
                    field_id=field_id,
                    base_view=ViewKind.PRINTED_LABEL,
                    value=value,
                    raw_value=value,
                    match_method=(
                        "join:LabelSupplier.BarcodeEAN=EKPO.EAN/UPC"
                        if variant_subject
                        else "direct_unmatched_variant"
                    ),
                )
            )
        brand = _text(values.get("Brand"))
        if brand is not None:
            identity = _brand_identity(brand)
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=mapped,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id="F013",
                    base_view=ViewKind.PRINTED_LABEL,
                    value=(
                        field_value(identity[0], identity[1])
                        if identity
                        else field_value(None, {"code": brand})
                    ),
                    raw_value=brand,
                    match_method="direct_brand_code",
                    governance=(
                        GovernanceStatus.APPROVED
                        if identity
                        else GovernanceStatus.CANDIDATE
                    ),
                )
            )
            if identity is None:
                _add_finding_once(
                    findings,
                    emitted_findings,
                    import_id=import_id,
                    code="BRAND_DISPLAY_NAME_UNRESOLVED",
                    message="Unknown brand/division code is retained as candidate evidence.",
                    snapshot_id=mapped.snapshot.snapshot_id,
                    severity=FindingSeverity.INFO,
                )

        composition = _label_supplier_composition(values)
        component_inputs: dict[ViewKind, list[str]] = {
            view: [] for view in _fact_views(ViewKind.PRINTED_LABEL)
        }
        for fibre, share, raw_fibre, raw_share in composition:
            description_record = fibre_descriptions.get(fibre["fibre_code"])
            description = description_record[0] if description_record else None
            fibre_details = {
                **fibre,
                "source_fibre_description": description,
            }
            fibre_assertions = _assertions_for_fact(
                import_id=import_id,
                mapped=mapped,
                contracts=contracts,
                recorded_at=recorded_at,
                subject_id=subject,
                field_id="F023",
                base_view=ViewKind.PRINTED_LABEL,
                value=field_value(
                    _public_fibre_name(fibre["fibre_code"], description),
                    fibre_details,
                ),
                raw_value=raw_fibre,
            )
            assertions.extend(fibre_assertions)
            for assertion in fibre_assertions:
                component_inputs[assertion.view].append(assertion.assertion_id)

            if description_record is not None:
                description, description_source = description_record
                origin = _fibre_origin_evidence(fibre, description)
                if origin is not None:
                    assertions.extend(
                        _assertions_for_fact(
                            import_id=import_id,
                            mapped=description_source,
                            contracts=contracts,
                            recorded_at=recorded_at,
                            subject_id=subject,
                            field_id="F025",
                            base_view=ViewKind.PRINTED_LABEL,
                            value=field_value(None, origin),
                            raw_value={
                                "fibre_code": raw_fibre,
                                "description": description,
                            },
                            rule_version=f"{MAPPING_VERSION}:fibre-origin-v1",
                            match_method="join:LabelSupplierFibreCode>WRF_FIBER_CODEST",
                            confidence=0.7,
                            inferred=True,
                            governance=GovernanceStatus.CANDIDATE,
                            derivation_by_view={
                                item.view: item.assertion_id
                                for item in fibre_assertions
                            },
                        )
                    )
                    _add_finding_once(
                        findings,
                        emitted_findings,
                        import_id=import_id,
                        code="FIBRE_ORIGIN_PARTIAL",
                        message=(
                            "Fibre labels retain explicit recycled/organic "
                            "evidence as candidates; virgin and pre/post-consumer "
                            "categories remain unresolved."
                        ),
                        snapshot_id=mapped.snapshot.snapshot_id,
                    )

            if share is not None:
                share_assertions = _assertions_for_fact(
                    import_id=import_id,
                    mapped=mapped,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id="F024",
                    base_view=ViewKind.PRINTED_LABEL,
                    value=field_value(share["percentage"], share),
                    raw_value=raw_share,
                    unit="%",
                )
                assertions.extend(share_assertions)

        recycled_by_component: dict[tuple[int, str | None], list[dict[str, Any]]] = {}
        for fibre, share, _, _ in composition:
            description_record = fibre_descriptions.get(fibre["fibre_code"])
            if (
                share is None
                or description_record is None
                or _fibre_qualifier(description_record[0]) != "recycled"
            ):
                continue
            key = (fibre["component_position"], fibre["component_code"])
            recycled_by_component.setdefault(key, []).append(
                {
                    "fibre_code": fibre["fibre_code"],
                    "fibre_description": description_record[0],
                    "percentage": share["percentage"],
                }
            )
        for (position, component), recycled_fibres in recycled_by_component.items():
            percentage = sum(
                Decimal(str(item["percentage"])) for item in recycled_fibres
            )
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=mapped,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id="F026",
                    base_view=ViewKind.PRINTED_LABEL,
                    value=field_value(
                        None,
                        {
                            "basis": "component_declaration",
                            "component_position": position,
                            "component_code": component,
                            "percentage": _number(percentage),
                            "recycled_fibres": recycled_fibres,
                            "source": "LABEL_SUPPLIER",
                        },
                    ),
                    raw_value={
                        "declared_recycled_percentage": values.get(
                            "Recycled percentage"
                        ),
                        "recycled_fibres": recycled_fibres,
                    },
                    unit="%",
                    rule_version=f"{MAPPING_VERSION}:label-supplier-recycled-component-v1",
                    match_method="derived_from_explicit_recycled_fibre_shares",
                    governance=GovernanceStatus.CANDIDATE,
                )
            )

        certificate_assertions_by_number: dict[int, list[FieldAssertion]] = {}
        certificate_claims: list[dict[str, Any]] = []
        for number in (1, 2):
            certificate = {
                "scheme": _text(values.get(f"Certificate {number}")),
                "description": _text(values.get(f"CertText{number}")),
            }
            if certificate["scheme"] or certificate["description"]:
                certificate_assertions = _assertions_for_fact(
                    import_id=import_id,
                    mapped=mapped,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id="F061",
                    base_view=ViewKind.PRINTED_LABEL,
                    value=field_value(None, certificate),
                    raw_value=certificate,
                    governance=GovernanceStatus.CANDIDATE,
                )
                assertions.extend(certificate_assertions)
                certificate_assertions_by_number[number] = certificate_assertions
            description = certificate["description"]
            if description is None:
                continue
            parsed_claims = _certificate_material_claims(
                description,
                certificate_fibre_descriptions,
            )
            certificate_claims.extend(
                {
                    **claim,
                    "certificate_number": number,
                    "source_column": f"CertText{number}",
                    "scheme": certificate["scheme"],
                    "text": description,
                }
                for claim in parsed_claims
            )
            if "%" in description and not parsed_claims:
                _add_finding_once(
                    findings,
                    emitted_findings,
                    import_id=import_id,
                    code="CERTIFICATE_MATERIAL_CLAIM_UNPARSED",
                    message=(
                        "A label-supplier certificate percentage could not be paired "
                        "with a material in the English fibre vocabulary."
                    ),
                    snapshot_id=mapped.snapshot.snapshot_id,
                )

        renewable_claims: dict[tuple[Any, ...], dict[str, Any]] = {}
        for claim in certificate_claims:
            if claim["qualifier"] != "organic":
                continue
            key = (
                claim["percentage"],
                claim["material_name"],
                tuple(claim["fibre_codes"]),
                claim["qualifier"],
            )
            renewable_claims.setdefault(key, claim)
        renewable_percentage = sum(
            float(claim["percentage"])
            for claim in renewable_claims.values()
        )
        if renewable_claims and renewable_percentage <= 100:
            renewable_inputs: dict[ViewKind, list[str]] = {}
            certificate_numbers = {
                int(claim["certificate_number"])
                for claim in renewable_claims.values()
            }
            for view in _fact_views(ViewKind.PRINTED_LABEL):
                renewable_inputs[view] = [
                    item.assertion_id
                    for number in certificate_numbers
                    for item in certificate_assertions_by_number.get(number, [])
                    if item.view == view
                ]
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=mapped,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id="F028",
                    base_view=ViewKind.PRINTED_LABEL,
                    value=renewable_percentage,
                    raw_value={
                        "basis": "parsed certified organic material claim",
                        "claims": list(renewable_claims.values()),
                    },
                    unit="%",
                    rule_version=f"{MAPPING_VERSION}:renewable-certtext-v1",
                    match_method=(
                        "parsed:LabelSupplier.CertTextN>WRF_FIBER_CODEST.EN"
                    ),
                    inferred=True,
                    derivation_by_view=renewable_inputs,
                )
            )
        elif renewable_percentage > 100:
            _add_finding_once(
                findings,
                emitted_findings,
                import_id=import_id,
                code="CERTIFICATE_RENEWABLE_PERCENTAGE_INVALID",
                message=(
                    "Parsed certified organic material percentages exceed 100%; "
                    "F028 was not asserted."
                ),
                snapshot_id=mapped.snapshot.snapshot_id,
            )

        social_standard = _text(values.get("Social Compliance Standard"))
        if social_standard is not None:
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=mapped,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id="F062",
                    base_view=ViewKind.PRINTED_LABEL,
                    value=field_value(
                        None,
                        {
                            "supporting_evidence": social_standard,
                            "reference_uri": None,
                        },
                    ),
                    raw_value=social_standard,
                    governance=GovernanceStatus.CANDIDATE,
                    match_method="supporting_evidence_only",
                )
            )
            _add_finding_once(
                findings,
                emitted_findings,
                import_id=import_id,
                code="CSDDD_REFERENCE_UNRESOLVED",
                message="Social-compliance text is supporting evidence, not a CSDDD URI.",
                snapshot_id=mapped.snapshot.snapshot_id,
            )

        care = _decoded_care(values, internal_to_standard, english_labels)
        care_assertions = _assertions_for_fact(
            import_id=import_id,
            mapped=mapped,
            contracts=contracts,
            recorded_at=recorded_at,
            subject_id=subject,
            field_id="F072",
            base_view=ViewKind.PRINTED_LABEL,
            value=care or None,
            raw_value={column: values.get(column) for _, column, _ in CARE_COLUMNS},
            rule_version=f"{MAPPING_VERSION}:care-decode-v1",
        )
        assertions.extend(care_assertions)
        temperature = _wash_temperature(care)
        if temperature is not None:
            inputs = {item.view: item.assertion_id for item in care_assertions}
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=mapped,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id="F073",
                    base_view=ViewKind.PRINTED_LABEL,
                    value=temperature,
                    raw_value=values.get("WASH"),
                    unit="°C",
                    rule_version=f"{MAPPING_VERSION}:wash-temperature-v1",
                    match_method="derived_from_care_label",
                    inferred=True,
                    derivation_by_view=inputs,
                )
            )
        continue
    return assertions
