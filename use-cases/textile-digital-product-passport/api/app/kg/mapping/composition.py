"""Map effective BOM components to model-scoped fibre assertions."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Mapping, Sequence

from app.kg.bom import (
    BOM_SELECTION_DATE,
    is_effective_bom_record,
    selected_boms_by_model,
)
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
    MAPPING_VERSION,
    _MappedRecord,
    _add_finding_once,
    _assertions_for_fact,
    _fact_views,
    _fibre_description_index,
    _fibre_origin_evidence,
    _model_id,
    _number,
    _public_fibre_name,
    _text,
)

def _map_s4_composition_joins(
    import_id: str,
    records: list[_MappedRecord],
    contracts: Mapping[str, FieldContract],
    recorded_at: datetime,
    findings: list[ValidationFinding],
    existing_assertions: Sequence[FieldAssertion],
) -> list[FieldAssertion]:
    """Join active product BOM components to model-scoped fibre assertions."""

    assertions: list[FieldAssertion] = []
    emitted_findings: set[tuple[str, str]] = set()
    descriptions = _fibre_description_index(records)
    component_descriptions = {
        material: description
        for item in records
        if item.logical_source == "MAKT"
        and _text(item.envelope.values.get("Language Key")) == "EN"
        and (material := _text(item.envelope.values.get("Material"))) is not None
        and (description := _text(item.envelope.values.get("Material Description")))
        is not None
    }
    mast_records = [item for item in records if item.logical_source == "MAST"]
    selected_boms = selected_boms_by_model(
        (item.envelope.values for item in mast_records),
        (
            item.envelope.values
            for item in records
            if item.logical_source == "STKO"
        ),
    )
    for model, boms in selected_boms.items():
        if len(boms) <= 1:
            continue
        evidence = next(
            item
            for item in mast_records
            if _text(item.envelope.values.get("Material")) == model
        )
        findings.append(
            ValidationFinding.create(
                import_id,
                FindingSeverity.ERROR,
                "BOM_SEGMENT_SELECTION_UNRESOLVED",
                (
                    f"Model {model} has several effective BOMs {list(boms)}; "
                    "the missing SMS/bulk stock-segment rule prevents selection."
                ),
                snapshot_id=evidence.snapshot.snapshot_id,
                record_id=evidence.record.record_id,
            )
        )
    mast = [
        item
        for item in mast_records
        if (
            len(selected_boms.get(_text(item.envelope.values.get("Material")) or "", ()))
            == 1
            and _text(item.envelope.values.get("Bill of Material"))
            == selected_boms.get(
                _text(item.envelope.values.get("Material")) or "", (None,)
            )[0]
        )
    ]
    stpo_by_bom: dict[str, list[_MappedRecord]] = {}
    for item in records:
        values = item.envelope.values
        if (
            item.logical_source != "STPO"
            or not is_effective_bom_record(values)
            or _text(values.get("Declaration Textile Composition")) is None
        ):
            continue
        bom = _text(values.get("Bill of Material"))
        if bom:
            stpo_by_bom.setdefault(bom, []).append(item)
    textile_by_material: dict[str, list[_MappedRecord]] = {}
    for item in records:
        if item.logical_source != "WRF_TEXTILE_FIBR":
            continue
        material = _text(item.envelope.values.get("Material"))
        if material:
            textile_by_material.setdefault(material, []).append(item)
    certificates_by_model: dict[str, list[FieldAssertion]] = {}
    for assertion in existing_assertions:
        if (
            assertion.field_id == "F061"
            and assertion.view in _fact_views(ViewKind.CURRENT)
            and "OCS" in json.dumps(assertion.normalized_value).upper()
        ):
            certificates_by_model.setdefault(assertion.subject_id, []).append(assertion)
    certificate_records = {
        _model_id(item.envelope.values.get("MATERIAL")): item
        for item in records
        if item.logical_source == "CLN_MM_CERT_MAT"
        and "OCS" in (_text(item.envelope.values.get("CERT_TYPE")) or "").upper()
    }

    for mast_record in mast:
        mast_values = mast_record.envelope.values
        model = _text(mast_values.get("Material"))
        bom = _text(mast_values.get("Bill of Material"))
        if model is None or bom is None:
            continue
        component_inputs: dict[ViewKind, list[str]] = {
            view: [] for view in _fact_views(ViewKind.CURRENT)
        }
        organic_shares: list[tuple[float, list[FieldAssertion]]] = []
        component_roles: set[str] = set()
        declared_records: dict[tuple[str, str, str], _MappedRecord] = {}
        for component_record in stpo_by_bom.get(bom, []):
            component_values = component_record.envelope.values
            identity = (
                _text(component_values.get("Item node#1")) or "",
                _text(component_values.get("Counter#1")) or "",
                _text(component_values.get("Item Number")) or "",
            )
            declared_records.setdefault(identity, component_record)
        component_evidence = [
            {
                "item_node": identity[0],
                "counter": identity[1],
                "item_number": identity[2],
                "component_code": (
                    component_code := _text(item.envelope.values.get("Component"))
                ),
                "component_description": component_descriptions.get(component_code),
                "declaration_flag": _text(
                    item.envelope.values.get("Declaration Textile Composition")
                ),
            }
            for identity, item in declared_records.items()
        ]

        for component_record in stpo_by_bom.get(bom, []):
            component_values = component_record.envelope.values
            role = _text(component_values.get("Declaration Textile Composition"))
            component = _text(component_values.get("Component"))
            if role is None or component is None:
                continue
            fibre_records = textile_by_material.get(component, [])
            if not fibre_records:
                _add_finding_once(
                    findings,
                    emitted_findings,
                    import_id=import_id,
                    code="TEXTILE_COMPONENT_COMPOSITION_UNMATCHED",
                    message=(
                        "A declared textile BOM component has no matching "
                        "WRF_TEXTILE_FIBR composition record."
                    ),
                    snapshot_id=component_record.snapshot.snapshot_id,
                )
                continue
            component_roles.add(role)
            for fibre_record in fibre_records:
                fibre_values = fibre_record.envelope.values
                fibre_code = _text(fibre_values.get("Textile Fiber Code"))
                if fibre_code is None:
                    continue
                fibre = {
                    "component_position": role,
                    "component_code": component,
                    "fibre_position": _number(
                        fibre_values.get("Textile Fiber Position")
                    ),
                    "fibre_code": fibre_code,
                }
                description_record = descriptions.get(fibre_code)
                description = description_record[0] if description_record else None
                fibre_details = {
                    **fibre,
                    "source_fibre_description": description,
                }
                fibre_assertions = _assertions_for_fact(
                    import_id=import_id,
                    mapped=fibre_record,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=model,
                    field_id="F023",
                    base_view=ViewKind.CURRENT,
                    value=field_value(
                        _public_fibre_name(fibre_code, description),
                        fibre_details,
                    ),
                    raw_value=fibre_values.get("Textile Fiber Code"),
                    rule_version=f"{MAPPING_VERSION}:bom-composition-v1",
                    match_method=(
                        "join:MAST>STPO.DeclarationTextileComposition>"
                        "WRF_TEXTILE_FIBR"
                    ),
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
                                subject_id=model,
                                field_id="F025",
                                base_view=ViewKind.CURRENT,
                                value=field_value(None, origin),
                                raw_value={
                                    "fibre_code": fibre_code,
                                    "description": description,
                                },
                                rule_version=f"{MAPPING_VERSION}:fibre-origin-v1",
                                match_method=(
                                    "join:MAST>STPO>WRF_TEXTILE_FIBR>"
                                    "WRF_FIBER_CODEST"
                                ),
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
                            snapshot_id=description_source.snapshot.snapshot_id,
                        )

                percentage = _number(fibre_values.get("Percentage Share"))
                if percentage is not None:
                    share_assertions = _assertions_for_fact(
                        import_id=import_id,
                        mapped=fibre_record,
                        contracts=contracts,
                        recorded_at=recorded_at,
                        subject_id=model,
                        field_id="F024",
                        base_view=ViewKind.CURRENT,
                        value=field_value(
                            percentage,
                            {**fibre, "percentage": percentage},
                        ),
                        raw_value=fibre_values.get("Percentage Share"),
                        unit="%",
                        rule_version=f"{MAPPING_VERSION}:bom-composition-v1",
                        match_method=(
                            "join:MAST>STPO.DeclarationTextileComposition>"
                            "WRF_TEXTILE_FIBR"
                        ),
                    )
                    assertions.extend(share_assertions)
                    if (
                        description_record is not None
                        and "organic" in description_record[0].lower()
                    ):
                        organic_shares.append((float(percentage), share_assertions))

        for component_record in declared_records.values():
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=component_record,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=model,
                    field_id="F029",
                    base_view=ViewKind.CURRENT,
                    value=field_value(
                        len(declared_records), {"components": component_evidence}
                    ),
                    raw_value={
                        "bom": bom,
                        "selection_date": BOM_SELECTION_DATE,
                        "components": component_evidence,
                    },
                    unit="count",
                    rule_version=f"{MAPPING_VERSION}:declared-component-count-v2",
                    match_method="count:distinct_effective_declared_STPO_items",
                    confidence=1.0,
                    inferred=True,
                    governance=GovernanceStatus.APPROVED,
                )
            )

        certificate_assertions = certificates_by_model.get(model, [])
        certificate_record = certificate_records.get(model)
        if (
            len(declared_records) == 1
            and organic_shares
            and certificate_assertions
            and certificate_record is not None
        ):
            renewable_inputs: dict[ViewKind, list[str]] = {}
            for view in _fact_views(ViewKind.CURRENT):
                renewable_inputs[view] = [
                    item.assertion_id
                    for _, share_assertions in organic_shares
                    for item in share_assertions
                    if item.view is view
                ] + [
                    item.assertion_id
                    for item in certificate_assertions
                    if item.view is view
                ]
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=certificate_record,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=model,
                    field_id="F028",
                    base_view=ViewKind.CURRENT,
                    value=sum(share for share, _ in organic_shares),
                    raw_value={
                        "basis": "single-component organic fibre share",
                        "fibre_percentages": [share for share, _ in organic_shares],
                        "certificate": certificate_record.envelope.values.get(
                            "CERT_TYPE"
                        ),
                    },
                    unit="%",
                    rule_version=f"{MAPPING_VERSION}:renewable-content-v1",
                    match_method="derived_from_organic_fibre_and_certificate",
                    confidence=0.7,
                    inferred=True,
                    governance=GovernanceStatus.CANDIDATE,
                    derivation_by_view=renewable_inputs,
                )
            )
            _add_finding_once(
                findings,
                emitted_findings,
                import_id=import_id,
                code="RENEWABLE_CONTENT_RULE_UNRESOLVED",
                message=(
                    "Certified organic fibre share is retained as an F028 "
                    "candidate until the client confirms the renewable-content rule."
                ),
                snapshot_id=certificate_record.snapshot.snapshot_id,
            )
    return assertions
